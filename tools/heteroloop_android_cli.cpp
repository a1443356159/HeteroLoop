#include "runtime/cli_config.h"
#include "runtime/engine.h"
#include "runtime/generation.h"
#include "backends/llama_cpp/agent_codec.h"
#include "platform/android/probes.h"
#include "platform/sm8850/device_factory.h"
#include "platform/cuda/device_factory.h"
#include "experiments/accuracy.h"
#ifdef HETEROLOOP_CUDA_CLI
#include "experiments/cuda_throughput.h"
#endif
#include "experiments/kv_invalidation.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
using namespace heteroloop;
namespace {
std::vector<llama_token> tokenize_text(const CliConfig & c,const std::string & text,bool special=true) {
    if(text.empty()||text.size()>1024*1024)throw std::invalid_argument("prompt must contain 1..1MiB bytes");
    auto params=llama_model_default_params();params.vocab_only=true;params.n_gpu_layers=0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(c.model.c_str(),params),llama_model_free);
    if(!model)throw std::runtime_error("vocabulary load failed");
    const auto * vocab=llama_model_get_vocab(model.get());
    const auto required=llama_tokenize(vocab,text.data(),int32_t(text.size()),nullptr,0,special,true);
    if(required>=0||-int64_t(required)>c.capacity)throw std::invalid_argument("prompt token count exceeds capacity");
    std::vector<llama_token> tokens(size_t(-required));
    const auto n=llama_tokenize(vocab,text.data(),int32_t(text.size()),tokens.data(),int32_t(tokens.size()),special,true);
    if(n<1)throw std::runtime_error("tokenization failed");
    tokens.resize(size_t(n));return tokens;
}
std::vector<llama_token> tokenize(const CliConfig & c,const std::string & path,bool special=true) {
    std::ifstream in(std::filesystem::u8path(path),std::ios::binary);
    if(!in)throw std::runtime_error("cannot read prompt file");
    return tokenize_text(c,std::string((std::istreambuf_iterator<char>(in)),{}),special);
}
ReferenceDomain domain(const CliConfig & c){return c.target==CliTarget::Cuda?ReferenceDomain::CUDA:ReferenceDomain::HEXAGON;}
std::shared_ptr<ThermalMonitor> thermal_monitor(const CliConfig & c){return c.target==CliTarget::Cuda?nullptr:std::make_shared<ThermalMonitor>();}
DeviceBackendPair create_pair(const CliConfig & c,PolicyConfig p,std::shared_ptr<PhysicalMemoryLedger> memory,TelemetryEmitter * telemetry=nullptr,std::shared_ptr<ThermalMonitor> monitor={}) {
    if(c.target==CliTarget::Cuda){CudaOptions o;o.model=c.model;o.capacity=c.capacity;o.device=c.cuda_device;o.vram_floor_bytes=uint64_t(c.cuda_vram_floor_mib)*MiB;o.policy=std::move(p);o.telemetry=telemetry;return CudaDeviceFactory(std::move(o),std::move(memory)).CreatePair();}
    Sm8850Options o;o.model=c.model;o.cl_cache=c.cl_cache;o.capacity=c.capacity;o.policy=std::move(p);o.telemetry=telemetry;o.thermal_monitor=std::move(monitor);
    return Sm8850DeviceFactory(std::move(o),std::move(memory)).CreatePair();
}
void validate_platform(const CliConfig & c,const PolicyConfig & p) {
    if(!c.token_exit_file.empty()){
        const auto exit=TokenExitPolicy::Load(c.token_exit_file);
        if(exit.signals=="latent")throw std::invalid_argument("latent guard requires a segmented backend");
        if(!p.adaptive_depth||p.fixed_output_depth||p.htp_full||(exit.min_depth==1&&!p.allow_r1_exit))throw std::invalid_argument("incompatible token exit runtime policy");
    }
    if(c.target==CliTarget::Cuda){CudaOptions o;o.model=c.model;o.capacity=c.capacity;o.device=c.cuda_device;o.vram_floor_bytes=uint64_t(c.cuda_vram_floor_mib)*MiB;o.policy=p;o.Validate();}
    else {Sm8850Options o;o.model=c.model;o.cl_cache=c.cl_cache;o.capacity=c.capacity;o.policy=p;o.Validate();}
}
std::shared_ptr<PhysicalMemoryLedger> ledger(const PolicyConfig & p) {
    const auto m=ReadSystemMemory();if(!m.mem_known)throw std::runtime_error("MemAvailable unavailable");
    return std::make_shared<PhysicalMemoryLedger>(m.mem_available,m.mem_available,uint64_t(p.mem_floor_mib)*MiB);
}
void bind_probes(const CliConfig & c,RuntimeConfig & config,HtpInflationTracker & inflation,
    ForegroundFrameProbe & foreground,TelemetryEmitter & out){
    if(!c.foreground_socket.empty()){
        std::string error;if(!foreground.Open(c.foreground_socket,error))throw std::runtime_error(error);
    }
    if(c.target!=CliTarget::Android)return;
    if(!c.htp_baseline.empty()){
        inflation.LoadClean(Json::ReadFile(c.htp_baseline),Json::ReadFile("demo_build.json"),c.capacity,config.policy.graph_cache_enabled);
    }
    config.observe_decode=[&inflation,&c,&out](const StagedResult & x,unsigned first){
        const auto now=MonotonicMs();
        const bool matched=inflation.ObserveDecode(x,first,now,c.probe_timeout_ms);
        const auto & r=x.request;
        out.Emit("htp_decode_observation",now,{{"matched",matched},{"padded_length",int((r.end+31)/32*32)},
            {"first_depth",int(first)},{"depth",int(r.r_end)},{"graph_compute_ms",x.graph_compute_ms},
            {"features",!r.export_features?"off":!r.current_round_features?"legacy":r.export_attention_probe?"current_attention":"current"}});
    };
}
ResourceSample observe_resources(const CliConfig & c,HeteroLoopRuntime & runtime,ForegroundFrameProbe & foreground,ThermalMonitor * thermal,
    ProcMemReader & proc,HtpInflationTracker & inflation,TelemetryEmitter & out) {
    const auto now=MonotonicMs();foreground.Poll(now);const auto m=c.target==CliTarget::Cuda?ReadSystemMemory():proc.Read();const auto t=thermal?thermal->Read():ThermalSample{};
    const auto sample=foreground.Sample(now,m,t,inflation);runtime.ObserveResources(sample);
    Json::Object temperatures;for(const auto & entry:t.celsius)temperatures.emplace(entry.first,entry.second);
    out.Emit("resource_sample",now,{{"probe_known",sample.probe_known},
        {"rho_htp",std::isfinite(sample.rho_htp)?Json(sample.rho_htp):Json()},
        {"thermal",int(t.level)},{"thermal_known",t.known},{"thermal_sensor_complete",t.sensor_complete},
        {"thermal_status",t.android_status},{"thermal_source",t.source},{"thermal_monotonic_ms",t.monotonic_ms},
        {"thermal_celsius",std::move(temperatures)},{"mem_available",double(m.mem_available)},
        {"pss",double(m.pss)},{"rss",double(m.rss)},{"private_dirty",double(m.private_dirty)},
        {"foreground_active",sample.foreground_active},{"foreground_timestamp_ms",sample.foreground_timestamp_ms},
        {"tail_known",sample.tail_known},{"frame_count",int(sample.frame_count)},{"qos_reason",runtime.qos_reason()},
        {"scroll_p99_ms",sample.tail_known?Json(sample.scroll_p99_ms):Json()},
        {"webgl_p99_ms",sample.tail_known?Json(sample.webgl_p99_ms):Json()},
        {"jank_threshold_ms",sample.tail_known?Json(sample.jank_threshold_ms):Json()},
        {"jank_ratio",sample.tail_known&&sample.frame_count?Json(sample.jank_ratio):Json()},
        {"scroll_p95_ms",std::isfinite(sample.scroll_p95_ms)?Json(sample.scroll_p95_ms):Json()},
        {"webgl_p95_ms",std::isfinite(sample.webgl_p95_ms)?Json(sample.webgl_p95_ms):Json()},{"qos",int(runtime.qos())}});
    return sample;
}
void run_runtime(const CliConfig & c,const Profile & profile,const std::vector<llama_token> & tokens,PolicyConfig policy,double window,TelemetryEmitter & out) {
    auto thermal=thermal_monitor(c);
    auto memory=ledger(policy);auto pair=create_pair(c,policy,memory,&out,thermal);
    RuntimeConfig config;config.capacity=c.capacity;config.words_per_layer=4096;config.policy=policy;config.telemetry=&out;
    config.consumer=c.consumer;
    if(!c.token_exit_file.empty())config.token_exit=TokenExitPolicy::Load(c.token_exit_file);
    config.physical_memory=memory;config.capture_device_snapshots=true;
    HtpInflationTracker inflation(profile);ForegroundFrameProbe foreground(c.probe_timeout_ms);ProcMemReader proc;
    bind_probes(c,config,inflation,foreground,out);
    HeteroLoopRuntime runtime(profile,std::move(pair.htp),std::move(pair.gpu),config);
    uint64_t revision=0;
    auto event=[&](AgentStage stage,AgentEventKind kind,std::string call={}){
        AgentEvent e;e.session_id="android";e.turn_id=1;e.revision=++revision;e.monotonic_us=uint64_t(MonotonicMs()*1000);e.stage=stage;e.kind=kind;e.call_id=std::move(call);
        if(kind==AgentEventKind::ToolIssued)
            e.predicted_window_us=runtime.joint_tool_window_us().value_or(window>0?uint64_t(window*1000):0);
        if(runtime.SubmitAgentEvent(e)!=EventDisposition::Accepted)throw std::runtime_error("agent event rejected");
        out.Emit("agent_event",e.monotonic_us/1000.0,{{"stage",int(stage)},{"kind",int(kind)},{"call_id",e.call_id}});
    };
    FrameCoverage coverage;
    auto observe=[&]{coverage.Observe(observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out));};
    event(AgentStage::TOOL_CALL,AgentEventKind::StartRequest);
    const auto start=MonotonicMs();int32_t next_token=0;
    for(size_t i=0;i<tokens.size();++i){
        observe();RouterInput input; // runtime supplies the last committed model observation
        auto step=runtime.AdvanceStep(tokens[i],input);
        if(step.status==StepStatus::Blocked){ReadContract read;read.end=unsigned(i);read.round=4;read.prefix_epoch=runtime.snapshot().prefix_epoch;
            const auto result=runtime.EnsureRead(read,policy.strict_escalation_ms);
            if(result.action!=BarrierAction::Pass)throw std::runtime_error("Strict catch-up blocked");
            step=runtime.AdvanceStep(tokens[i],input);
        }
        if(step.status!=StepStatus::Produced)throw std::runtime_error("device step failed: step="+std::to_string(int(step.status))+" backend="+std::to_string(int(step.result.status))+" reserved="+std::to_string(memory->reserved()));
        next_token=step.next_token;
        out.Emit("device_token",MonotonicMs(),{{"position",int(i)},{"next_token",step.next_token},{"elapsed_ms",step.result.elapsed_ms},{"output_depth",int(step.result.request.r_end)},
            {"graph_compute_ms",step.result.graph_compute_ms},{"backend_wall_ms",step.result.backend_wall_ms},{"admission_wait_ms",step.result.admission_wait_ms}});
    }
    const auto prefix_before=runtime.snapshot().exact_prefix[3];
    event(AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued,"tool-1");
    const auto wait_start=MonotonicMs();
    do{observe();std::this_thread::sleep_for(std::chrono::duration<double,std::milli>(std::min(policy.epoch_ms,std::max(0.0,window-(MonotonicMs()-wait_start)))));}while(MonotonicMs()-wait_start<window);
    out.Emit("tool_wait",MonotonicMs(),{{"requested_ms",window},{"elapsed_ms",MonotonicMs()-wait_start},
        {"strict_prefix_before",int(prefix_before)},{"strict_prefix_after",int(runtime.snapshot().exact_prefix[3])}});
    const auto returned=MonotonicMs();
    event(AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned,"tool-1");
    ReadContract read;read.end=unsigned(tokens.size());read.round=4;read.prefix_epoch=runtime.snapshot().prefix_epoch;
    const auto barrier=runtime.EnsureRead(read,policy.strict_escalation_ms);
    const auto read_ms=MonotonicMs()-returned;
    double first_output_ms=-1;
    if(barrier.action==BarrierAction::Pass&&tokens.size()<c.capacity){
        const auto resumed=runtime.AdvanceStep(next_token,RouterInput{});
        if(resumed.status!=StepStatus::Produced)throw std::runtime_error("first resumed output failed");
        first_output_ms=MonotonicMs()-returned;
    }
    observe();
    out.Emit("resource_coverage",MonotonicMs(),coverage.Summary());
    out.Emit("device_summary",MonotonicMs(),{{"mode",DeviceModeName(c.mode)},{"simulation",false},{"acceptance_signed",false},{"fixed_history",true},{"tokens",int(tokens.size())},{"tool_window_ms",window},{"strict_pass",barrier.action==BarrierAction::Pass},{"tool_return_to_read_ms",read_ms},{"tool_return_to_first_output_ms",first_output_ms<0?Json():Json(first_output_ms)},{"wall_ms",MonotonicMs()-start},{"reserved_bytes",double(memory->reserved())},{"ledger_peak_bytes",double(memory->peak())}});
    if(barrier.action!=BarrierAction::Pass)throw std::runtime_error("native Strict failed");
    runtime.FinishMeasurements();
}
uint64_t hash_words(const std::vector<uint16_t> & words){uint64_t h=1469598103934665603ULL;for(auto w:words){h^=w;h*=1099511628211ULL;}return h;}
struct BaselineTotals {
    double graph=0,backend=0,admission=0,probe=0,wall=0,queue=0;
    std::vector<double> graphs;
    std::vector<int32_t> sampled;
};
void run_baseline(const CliConfig & c,const Profile & profile,const std::vector<llama_token> & prompt,TelemetryEmitter & out) {
    const auto policy=c.Effective(c.ablation);const auto count=c.warmup_tokens+c.measure_tokens;
    auto pass=[&](bool reference){
        auto memory=ledger(policy);auto pair=create_pair(c,policy,memory,&out);
        BaselineTotals totals;
        auto record=[&](unsigned pos,const StagedResult & x,int32_t sampled,double wall){
            if(x.status!=BackendStatus::OK||x.graph_compute_ms<=0)throw std::runtime_error("baseline graph failed");
            const bool measured=pos>=c.warmup_tokens;
            out.Emit("baseline_step",MonotonicMs(),{{"path",reference?"reference":"runtime_b0"},{"position",int(pos)},
                {"input_token",int(prompt[pos%prompt.size()])},{"sampled_token",sampled},{"measured",measured},
                {"graph_compute_ms",x.graph_compute_ms},{"backend_wall_ms",x.backend_wall_ms},
                {"admission_wait_ms",x.admission_wait_ms},{"probe_ms",x.admission_probe_ms},{"queue_ms",x.queue_wait_ms},{"step_wall_ms",wall}});
            totals.sampled.push_back(sampled);
            if(measured){totals.graph+=x.graph_compute_ms;totals.backend+=x.backend_wall_ms;totals.admission+=x.admission_wait_ms;
                totals.probe+=x.admission_probe_ms;totals.queue+=x.queue_wait_ms;totals.wall+=wall;totals.graphs.push_back(x.graph_compute_ms);}
        };
        if(reference){
            auto master=memory->Reserve("baseline.master",PhysicalMemoryLedger::KVBytes(c.capacity));
            auto hidden=memory->Reserve("baseline.hidden",64*MiB);if(!master||!hidden)throw std::runtime_error("baseline admission");
            struct Release {std::shared_ptr<PhysicalMemoryLedger> m;MemoryLease a,b;~Release(){m->Release(a,true);m->Release(b,true);}} release{memory,*master,*hidden};
            KvManager kv(c.capacity,4096,memory,64,domain(c));HiddenStatePool pool;HtpOwner owner(std::move(pair.htp),kv);
            AdrenoWorker gpu(std::move(pair.gpu),owner,pool,8,policy); // same dual residency as runtime B0
            for(unsigned pos=0;pos<count;++pos){
                const auto started=MonotonicMs();GraphRequest r;r.id=pos+1;r.begin=pos;r.end=pos+1;r.tokens={prompt[pos%prompt.size()]};
                r.device_generation=owner.generation();r.export_features=policy.token_safety_guard;ConfigureGraph(r,policy);
                auto x=owner.Submit(kv.Prepare(std::move(r))).get();
                if(x.logits.empty()||owner.Commit(x).get()!=CommitStatus::Committed)throw std::runtime_error("baseline reference commit failed");
                const auto token=int32_t(std::max_element(x.logits.begin(),x.logits.end())-x.logits.begin());record(pos,x,token,MonotonicMs()-started);
            }
        }else{
            RuntimeConfig config;config.capacity=c.capacity;config.words_per_layer=4096;config.policy=policy;config.telemetry=&out;
            config.physical_memory=memory;config.capture_device_snapshots=true;
            HeteroLoopRuntime runtime(profile,std::move(pair.htp),std::move(pair.gpu),config);
            for(unsigned pos=0;pos<count;++pos){const auto started=MonotonicMs();auto step=runtime.AdvanceStep(prompt[pos%prompt.size()],{});
                if(step.status!=StepStatus::Produced)throw std::runtime_error("baseline runtime step failed");
                record(pos,step.result,step.next_token,MonotonicMs()-started);
            }
            runtime.FinishMeasurements();
        }
        auto sorted=totals.graphs;std::sort(sorted.begin(),sorted.end());
        const auto rate=[&](double ms){return ms>0?1000*c.measure_tokens/ms:0;};
        out.Emit("baseline_summary",MonotonicMs(),{{"path",reference?"reference":"runtime_b0"},{"reference_kind","same_bridge_full_r4"},
            {"simulation",false},{"acceptance_signed",false},{"fixed_history",true},{"capacity",int(c.capacity)},
            {"warmup_tokens",int(c.warmup_tokens)},{"measured_tokens",int(c.measure_tokens)},{"position_begin",int(c.warmup_tokens)},{"position_end",int(count)},
            {"graph_ms",totals.graph},{"graph_median_ms",(sorted[(sorted.size()-1)/2]+sorted[sorted.size()/2])/2},{"backend_ms",totals.backend},{"admission_ms",totals.admission},
            {"probe_ms",totals.probe},{"queue_ms",totals.queue},{"step_wall_ms",totals.wall},
            {"graph_tokens_per_second",rate(totals.graph)},{"backend_tokens_per_second",rate(totals.backend)},{"end_to_end_tokens_per_second",rate(totals.wall)},
            {"orchestration_ms",std::max(0.0,totals.wall-totals.backend-totals.admission)},
            {"ledger_peak_bytes",double(memory->peak())}});
        return totals;
    };
    BaselineTotals reference,runtime;
    if(c.baseline_order=="reference_first"){reference=pass(true);runtime=pass(false);}else{runtime=pass(false);reference=pass(true);}
    const bool equal=reference.sampled==runtime.sampled;
    out.Emit("baseline_comparison",MonotonicMs(),{{"sampled_ids_equal",equal},{"graph_ratio_runtime_over_reference",runtime.graph/reference.graph},
        {"reference_kind","same_bridge_full_r4"},{"order",c.baseline_order},{"standard_llama_context_reference",false}});
    if(!equal)throw std::runtime_error("baseline paths sampled different tokens");
}
void run_generation(const CliConfig & c,const Profile & profile,const std::vector<llama_token> & prompt,TelemetryEmitter & out) {
    const auto policy=c.Effective(c.ablation);
    const auto tool=c.tool_result_file.empty()?std::vector<llama_token>{}:tokenize(c,c.tool_result_file,false);
    if(prompt.size()+tool.size()+c.tool_call_tokens>c.capacity)throw std::invalid_argument("prompt, generated call and tool text exceed capacity");
    auto params=llama_model_default_params();params.vocab_only=true;params.n_gpu_layers=0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> vocabulary(llama_model_load_from_file(c.model.c_str(),params),llama_model_free);
    if(!vocabulary)throw std::runtime_error("generation vocabulary unavailable");
    const auto * vocab=llama_model_get_vocab(vocabulary.get());
    auto thermal=thermal_monitor(c);auto memory=ledger(policy);auto pair=create_pair(c,policy,memory,&out,thermal);
    RuntimeConfig config;config.capacity=c.capacity;config.words_per_layer=4096;config.policy=policy;
    config.consumer=c.consumer;
    config.telemetry=&out;config.physical_memory=memory;config.capture_device_snapshots=true;
    if(!c.token_exit_file.empty())config.token_exit=TokenExitPolicy::Load(c.token_exit_file);
    ForegroundFrameProbe foreground(c.probe_timeout_ms);HtpInflationTracker inflation(profile);ProcMemReader proc;
    bind_probes(c,config,inflation,foreground,out);
    HeteroLoopRuntime runtime(profile,std::move(pair.htp),std::move(pair.gpu),config);
    std::string text,bytes_hex;Json::Array token_ids;
    GenerationHooks hooks;hooks.now_ms=MonotonicMs;
    hooks.tool_call_tokens=c.tool_call_tokens;
    hooks.tool_call_output=[&](int32_t token,unsigned position){
        out.Emit("tool_call_token",MonotonicMs(),{{"position",int(position)},{"token",token},{"external_tool_executed",false}});
    };
    hooks.observe=[&]{observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);};
    hooks.is_eog=[vocab](int32_t token){return llama_vocab_is_eog(vocab,token);};
    hooks.event=[&](const AgentEvent & e){out.Emit("agent_event",e.monotonic_us/1000.0,
        {{"stage",int(e.stage)},{"kind",int(e.kind)},{"call_id",e.call_id}});};
    hooks.tool_wait=[&](double ms){const auto start=MonotonicMs();do{observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);
        const auto remaining=ms-(MonotonicMs()-start);if(remaining<=0)break;
        std::this_thread::sleep_for(std::chrono::duration<double,std::milli>(std::min(policy.epoch_ms,remaining)));
    }while(true);};
    hooks.output=[&](int32_t token,unsigned position){
        std::vector<char> piece(256);auto n=llama_token_to_piece(vocab,token,piece.data(),int32_t(piece.size()),0,false);
        if(n<0){piece.resize(size_t(-int64_t(n)));n=llama_token_to_piece(vocab,token,piece.data(),int32_t(piece.size()),0,false);}
        if(n<0)throw std::runtime_error("token detokenization failed");
        text.append(piece.data(),size_t(n));token_ids.emplace_back(token);
        static const char hex[]="0123456789abcdef";
        for(int i=0;i<n;++i){const auto byte=static_cast<unsigned char>(piece[size_t(i)]);bytes_hex+=hex[byte>>4];bytes_hex+=hex[byte&15];}
        out.Emit("generated_token",MonotonicMs(),{{"position",int(position)},{"token",token}});
    };
    const auto start=MonotonicMs();
    const auto result=Generate(runtime,prompt,tool,c.max_new_tokens,c.tool_window_ms<0?400:c.tool_window_ms,hooks);
    out.Emit("generation_summary",MonotonicMs(),{{"simulation",false},{"acceptance_signed",false},
        {"fixed_history",false},{"prompt_tokens",int(prompt.size())},{"tool_prefill_tokens",int(result.tool_prefill_tokens)},
        {"provided_tool_text",!tool.empty()},{"external_tool_executed",false},{"tool_call_tokens",int(result.tool_call.size())},
        {"generated_tokens",int(result.tokens.size())},
        {"stop_reason",result.stop_reason},{"token_ids",std::move(token_ids)},{"text",Utf8Display(text)},
        {"output_bytes_hex",bytes_hex},{"wall_ms",MonotonicMs()-start},{"ledger_peak_bytes",double(memory->peak())}});
    runtime.FinishMeasurements();
}
struct EquivalenceData {
    std::shared_ptr<void> host_charge; // destroyed after the returned CPU vectors
    std::vector<uint16_t> words;std::vector<float> probe_logits;
};
EquivalenceData equivalence_pass(const CliConfig & c,const std::vector<llama_token> & tokens,unsigned split,TelemetryEmitter & out) {
    auto policy=c.Effective(c.ablation);auto memory=ledger(policy);
    auto pair=create_pair(c,policy,memory,&out);
    auto master=memory->Reserve("equiv.master",PhysicalMemoryLedger::KVBytes(c.capacity));if(!master)throw std::runtime_error("equivalence master admission");
    struct Release {std::shared_ptr<PhysicalMemoryLedger> m;MemoryLease l;~Release(){m->Release(l,true);}} release{memory,*master};
    std::optional<MemoryLease> hidden;
    struct HiddenRelease {std::shared_ptr<PhysicalMemoryLedger> ledger;std::optional<MemoryLease> & lease;~HiddenRelease(){if(lease)ledger->Release(*lease,true);}} hidden_release{memory,hidden};
    EquivalenceData values;const auto word_count=tokens.size()*4*24*4096;
    auto output_charge=memory->Reserve("equiv.output",word_count*sizeof(uint16_t)+4*MiB);
    if(!output_charge)throw std::runtime_error("E1 retained comparison output admission");
    values.host_charge=std::shared_ptr<void>(new MemoryLease(*output_charge),[memory](void * p){auto * lease=static_cast<MemoryLease *>(p);memory->Release(*lease,true);delete lease;});
    values.words.reserve(word_count);
    KvManager kv(c.capacity,4096,memory,64,domain(c));HtpOwner owner(std::move(pair.htp),kv);
    HiddenStatePool pool;std::unique_ptr<AdrenoWorker> secondary;
    if(c.e1_recovery_lane=="secondary"){
        hidden=memory->Reserve("equiv.hidden",64*MiB);if(!hidden)throw std::runtime_error("E1 hidden pool admission");
        secondary=std::make_unique<AdrenoWorker>(std::move(pair.gpu),owner,pool,8,policy);
    }
    uint64_t id=0;
    for(unsigned pos=0;pos<tokens.size();++pos){
        GraphRequest request;request.id=++id;request.begin=pos;request.end=pos+1;request.r_end=split?split:4;request.tokens={tokens[pos]};request.device_generation=owner.generation();ConfigureGraph(request,policy);
        auto result=owner.Submit(kv.Prepare(request)).get();
        if(result.status!=BackendStatus::OK||owner.Commit(result).get()!=CommitStatus::Committed)throw std::runtime_error("E1 decode failure");
        if(split){
            request.id=++id;request.recovery=true;request.tokens.clear();request.hidden=result.hidden;request.r_begin=split;request.r_end=4;request.skip_tok_embd=true;request.skip_lm_head=true;
            const auto boundary=kv.AcquireSnapshot().slots[pos][split-1];
            auto prepared=kv.PrepareRecovery(request,{{pos,split,boundary.version,boundary.epoch}});
            if(secondary){
                const auto lease=pool.Reserve(kv.AcquireSnapshot().prefix_epoch);if(!lease)throw std::runtime_error("E1 secondary checkpoint admission");
                pool.Write(*lease,request.hidden);auto completion=secondary->Submit(std::move(prepared),*lease).get();
                if(completion.commit!=CommitStatus::Committed)throw std::runtime_error("E1 secondary commit failure");
                result=std::move(completion.staged);
            }else {
                result=owner.Submit(std::move(prepared)).get();
                if(result.status!=BackendStatus::OK||owner.Commit(result).get()!=CommitStatus::Committed)throw std::runtime_error("E1 sliced recovery failure");
            }
        }
        for(unsigned round=1;round<=4;++round){const auto payload=kv.ReadSlice(pos,round);
            values.words.insert(values.words.end(),payload.begin(),payload.end());
            for(unsigned layer=0;layer<24;++layer){std::vector<uint16_t> words(payload.begin()+layer*4096,payload.begin()+(layer+1)*4096);const auto h=hash_words(words);
                out.Emit("e1_layer",MonotonicMs(),{{"split",int(split)},{"position",int(pos)},{"round",int(round)},{"layer",int(layer)},{"fp16_hash",std::to_string(h)}});
            }
        }
    }
    // A fresh R4 token reads the repaired prefix through the same canonical KV
    // import path, checking the output-head consequence as well as stored words.
    if(tokens.size()<c.capacity){
        GraphRequest probe;probe.id=++id;probe.begin=unsigned(tokens.size());probe.end=probe.begin+1;
        probe.tokens={tokens.back()};probe.device_generation=owner.generation();ConfigureGraph(probe,policy);
        auto result=owner.Submit(kv.Prepare(probe)).get();
        if(result.status!=BackendStatus::OK||result.logits.empty()||owner.Commit(result).get()!=CommitStatus::Committed)throw std::runtime_error("E1 repaired-prefix R4 probe failed");
        if(result.logits.size()*sizeof(float)>4*MiB)throw std::runtime_error("E1 probe exceeds retained logits envelope");
        values.probe_logits=std::move(result.logits);
    }
    return values;
}
// Exercise the same sync/async requests an embedding application can issue.
// No approximate token is ever committed, scored or sent to a tool.
void check_recovery_contract(HeteroLoopRuntime & rt,int32_t token,const std::string & id,
                             const std::function<void()> & observe,double deadline,TelemetryEmitter & out){
    const auto initial=rt.snapshot();
    const unsigned n=initial.length;
    if(n<5||initial.exact_prefix[1]!=n||initial.exact_prefix[2]!=0)
        throw std::invalid_argument("recovery_contract needs at least five shallow history tokens");
    const auto epoch=initial.prefix_epoch;
    const std::vector<KvTarget> target={{n-1,4}};
    const auto selected=KvDependencies::Selected();
    const auto window=KvDependencies::Window({0,0,2,1});
    if(!rt.EnsureTargets(target,epoch,selected))throw std::runtime_error("selected target not recovered");
    auto inspect=[&](KvDependencies dep,unsigned r3,unsigned r4){
        if(!rt.PrepareFallbacks(n,4,epoch))throw std::runtime_error("missing fallback source");
        const auto s=rt.snapshot();
        if(s.length!=n||s.exact_prefix!=initial.exact_prefix||rt.committed_steps()!=n)
            throw std::runtime_error("truncated publication changed exact frontier");
        for(unsigned p=0;p<n;++p){
            for(unsigned q=0;q<2;++q)if(s.slots[p][q].version!=initial.slots[p][q].version)
                throw std::runtime_error("lost exact lower round");
            for(unsigned q:{2u,3u}){
                const auto & v=s.slots[p][q];
                const bool required=p>=n-(q==2?r3:r4);
                if(!v.valid||v.computed!=required||v.exact_dependency||v.epoch!=epoch||
                   v.oldest_approx>=n||!v.max_round_gap)throw std::runtime_error("invalid mixed KV provenance");
            }
        }
        if(rt.ProbeReference(token).status!=BackendStatus::UNAVAILABLE)
            throw std::runtime_error("Strict accepted mixed KV");
        auto preview=rt.PreviewMixed(token,epoch);
        if(preview.status!=BackendStatus::OK||preview.logits.empty()||preview.exact_dependency||
           !std::all_of(preview.logits.begin(),preview.logits.end(),[](float f){return std::isfinite(f);})||
           rt.snapshot().commit_seq!=s.commit_seq||rt.committed_steps()!=n)
            throw std::runtime_error("mixed preview failed or published");
        out.Emit("recovery_contract",MonotonicMs(),{{"id",id},{"dependency",dep.name()},
            {"history",int(n)},{"computed_r3",int(r3)},{"computed_r4",int(r4)},{"strict_rejected",true},
            {"preview_values",int(preview.logits.size())},{"preview_published",false},{"retained_lower_rounds",true}});
        return s.slots[n-1][3].version;
    };
    const auto old=inspect(selected,1,1);
    if(!rt.QueueTargets(target,epoch,window))throw std::runtime_error("window target rejected");
    while(MonotonicMs()<deadline){
        observe();
        if(KvRecoveryPlanner::Plan(rt.snapshot(),target,1,window).spans.empty())break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    rt.FinishMeasurements();
    if(inspect(window,3,2)<=old)throw std::runtime_error("later target was not rebuilt");
}
void run_accuracy(const CliConfig & c,const Profile & profile,TelemetryEmitter & out) {
#ifdef HETEROLOOP_CUDA_CLI
    if(c.accuracy_kind=="joint_projection"||c.accuracy_kind=="decode_profile"){
        std::vector<WideExample> examples;
        for(const auto & row:LoadAccuracyDataset(c.dataset_file,c.max_examples)){
            auto prefix=tokenize_text(c,row.prompt);
            auto targets=tokenize_text(c,row.completion,false);
            if(prefix.size()<2||prefix.size()>129||targets.size()<32)
                throw std::invalid_argument("joint_projection needs 2..129 prompt tokens and >=32 targets: "+row.id);
            targets.resize(std::min<size_t>(64,targets.size()));
            std::vector<int32_t> inputs{prefix.back()};prefix.pop_back();
            inputs.insert(inputs.end(),targets.begin(),targets.end()-1);
            examples.push_back({row.id,std::move(prefix),std::move(inputs),std::move(targets)});
        }
        if(c.accuracy_kind=="decode_profile")RunCudaDecodeProfile(c,profile,examples,out);
        else RunCudaWideSuite(c,examples,out,false);
        return;
    }
#endif
    if(c.accuracy_kind=="kv_invalidation"){
        const auto policy=c.Effective(c.ablation);
        const auto dataset=LoadAccuracyDataset(c.dataset_file,c.max_examples);
        for(const auto & row:dataset){
            const auto prompt=tokenize_text(c,row.prompt),completion=tokenize_text(c,row.completion,false);
            if(prompt.size()<4)throw std::invalid_argument("invalidation requires at least four prompt tokens");
            auto memory=ledger(policy);
            auto pair=create_pair(c,policy,memory,&out);
            auto result=MeasureKvInvalidation(std::move(pair.htp),memory,policy,c.capacity,4096,prompt,
                completion.front(),unsigned((prompt.size()-2)/2)).object();
            result["id"]=row.id;out.Emit("kv_invalidation",MonotonicMs(),std::move(result));
        }
        out.Emit("invalidation_summary",MonotonicMs(),{{"examples",int(dataset.size())},{"task_accuracy_claimed",false}});
        return;
    }
    const bool progressive=c.accuracy_kind=="progressive_prefix";
    const bool contract=c.accuracy_kind=="recovery_contract";
    const bool repaired=c.accuracy_kind=="repaired_prefix"||progressive||contract;
    const bool dedicated=c.accuracy_kind=="selected_dedicated";
    const bool matched=dedicated||c.accuracy_kind=="selected_history";
    const auto candidate=c.Effective(c.ablation);auto reference=candidate;
    reference.htp_full=true;reference.fixed_output_depth=4;reference.adaptive_depth=false;reference.hetero_repair=false;
    reference.token_safety_guard=false;reference.profile_only=false;reference.Validate();
    const auto dataset=LoadAccuracyDataset(c.dataset_file,c.max_examples);AccuracyMetrics aggregate;
    out.Emit("accuracy_config",MonotonicMs(),{{"dataset",c.dataset_file},{"examples",int(dataset.size())},
        {"reference_domain",ReferenceDomainName(domain(c))},{"reference_policy",reference.ToJson()},{"candidate_policy",candidate.ToJson()},
        {"tokenization","separate_prompt_completion_special_only_prompt"},{"teacher_forced",true},{"task_accuracy_claimed",false},
        {"accuracy_kind",c.accuracy_kind},{"dedicated_cuda",dedicated},{"scope",matched?"full_prefill_then_first_64":repaired?"first_completion_token_after_strict_prefix_repair":"all_completion_tokens"}});
    for(const auto & row:dataset){
        const auto prompt=tokenize_text(c,row.prompt),completion=tokenize_text(c,row.completion,false);
        const auto scored=matched?size_t(64):repaired?size_t(1):completion.size();
        if(matched&&(prompt.size()<2||prompt.size()>129||completion.size()<scored))throw std::invalid_argument("need 2..129 prompt tokens and 64 targets");
        if(prompt.size()+(matched?scored:completion.size())-1>c.capacity)throw std::invalid_argument("accuracy example exceeds KV capacity: "+row.id);
        auto memory=ledger(candidate);std::vector<std::vector<float>> reference_logits;std::vector<MemoryLease> leases;
        struct Release {std::shared_ptr<PhysicalMemoryLedger> memory;std::vector<MemoryLease> & leases;~Release(){for(auto l:leases)memory->Release(l,true);}} release{memory,leases};
        AccuracyMetrics example;GraphRequest reference_prefix;
        auto pass=[&](const PolicyConfig & policy,bool baseline){
            auto thermal=thermal_monitor(c);auto pair=create_pair(c,policy,memory,&out,thermal);
            RuntimeConfig config;config.capacity=c.capacity;config.words_per_layer=4096;config.policy=policy;
            config.physical_memory=memory;config.capture_device_snapshots=true;config.telemetry=&out;
            if(dedicated)config.reuse_snapshot_rows=true;
            if(!baseline&&!c.token_exit_file.empty())config.token_exit=TokenExitPolicy::Load(c.token_exit_file);
            if(!baseline)config.consumer=c.consumer;
            // Completion scoring reuses TOOL_CALL for its permissive exit policy
            // but has no subsequent tool dispatch or overlap opportunity.
            if(!repaired)config.token_exit.predicted_tool_window_ms=0;
            HtpInflationTracker inflation(profile);ForegroundFrameProbe foreground(c.probe_timeout_ms);ProcMemReader proc;
            bind_probes(c,config,inflation,foreground,out);
            HeteroLoopRuntime runtime(profile,std::move(pair.htp),std::move(pair.gpu),config);
            AgentEvent event;event.session_id="accuracy-"+row.id;event.turn_id=1;event.revision=1;
            event.monotonic_us=uint64_t(MonotonicMs()*1000);event.stage=matched?AgentStage::PLANNING:AgentStage::TOOL_CALL;event.kind=AgentEventKind::StartRequest;
            if(runtime.SubmitAgentEvent(event)!=EventDisposition::Accepted)throw std::runtime_error("accuracy start rejected");
            if(matched){
                if(runtime.Prefill(std::vector<int32_t>(prompt.begin(),prompt.end()-1)).status!=StepStatus::Produced)
                    throw std::runtime_error("matched prompt prefill failed");
                ++event.revision;event.stage=AgentStage::TOOL_CALL;event.kind=AgentEventKind::StageChanged;
                event.monotonic_us=uint64_t(MonotonicMs()*1000);
                if(runtime.SubmitAgentEvent(event)!=EventDisposition::Accepted)throw std::runtime_error("accuracy stage rejected");
            }
            double decode_ms=0;
#ifdef HETEROLOOP_CUDA_CLI
            // Optional audit of the historical per-example timing protocol.
            const bool audit=dedicated&&c.consumer&&c.consumer->selected_history()&&!c.consumer->budget.rounds;
            std::vector<DecodeSample> samples;
            if(audit)samples.reserve(scored);
#endif
            auto advance=[&](int32_t token){
                const auto started=MonotonicMs();
                // Use the Agent benchmark's CUDA clock for the matching quality
                // comparison. Mobile foreground evidence is unavailable here.
                if(dedicated)runtime.Tick(started,true);
                else observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);
#ifdef HETEROLOOP_CUDA_CLI
                const auto clock_ms=audit?MonotonicMs()-started:0;
#endif
                auto step=runtime.AdvanceStep(token,{});
                if(step.status==StepStatus::Blocked&&!runtime.selected_history()){ReadContract read;read.end=runtime.snapshot().length;read.round=4;read.prefix_epoch=runtime.snapshot().prefix_epoch;
                    if(runtime.EnsureRead(read,policy.strict_escalation_ms).action!=BarrierAction::Pass)throw std::runtime_error("accuracy Strict catch-up failed");
                    step=runtime.AdvanceStep(token,{});
                }
                const auto duration=MonotonicMs()-started;
                decode_ms+=duration;
#ifdef HETEROLOOP_CUDA_CLI
                if(audit)samples.emplace_back(step,duration,clock_ms);
#endif
                if(step.status!=StepStatus::Produced||step.result.logits.empty())throw std::runtime_error("accuracy model step failed");
                return step;
            };
            StepOutput last;
            if(repaired){
                for(size_t i=0;i+1<prompt.size();++i)last=advance(prompt[i]);
                auto stage=[&](AgentStage s,AgentEventKind kind){event.stage=s;event.kind=kind;event.call_id="accuracy-tool";
                    event.predicted_window_us=kind==AgentEventKind::ToolIssued?
                        runtime.joint_tool_window_us().value_or(uint64_t(1000*(c.tool_window_ms<0?400:c.tool_window_ms))):0;
                    ++event.revision;event.monotonic_us=uint64_t(MonotonicMs()*1000);
                    if(runtime.SubmitAgentEvent(event)!=EventDisposition::Accepted)throw std::runtime_error("accuracy tool event rejected");};
                stage(AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued);
                const auto deadline=MonotonicMs()+(c.tool_window_ms<0?400:c.tool_window_ms);
                if(contract&&!baseline){
                    check_recovery_contract(runtime,prompt.back(),row.id,[&]{
                        observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);
                    },deadline,out);
                }else if(progressive&&!baseline){
                    const auto initial=runtime.snapshot();
                    if(!initial.length||initial.exact_prefix[1]!=initial.length||initial.exact_prefix[2]!=0)
                        throw std::runtime_error("expected native R2-only prefix");
                    for(unsigned q:{3u,4u}){
                        observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);
                        if(!runtime.QueueTargets({{initial.length-1,q}},initial.prefix_epoch))
                            throw std::runtime_error("progressive target rejected");
                        while(runtime.snapshot().exact_prefix[q-1]!=initial.length&&MonotonicMs()<deadline){
                            observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);
                            std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        }
                        const auto current=runtime.snapshot();
                        if(current.exact_prefix[q-1]!=initial.length||(q==3&&current.exact_prefix[3]!=0))
                            throw std::runtime_error("progressive prefix missed window or overfilled");
                        out.Emit("progressive_prefix",MonotonicMs(),{{"id",row.id},{"depth",int(q)},
                            {"strict_r3",int(current.exact_prefix[2])},{"strict_r4",int(current.exact_prefix[3])}});
                    }
                }else if(!progressive&&!contract){
                    while(MonotonicMs()<deadline){observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);std::this_thread::sleep_for(std::chrono::milliseconds(2));}
                }
                stage(AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned);
                ReadContract read;read.end=runtime.snapshot().length;read.round=4;read.prefix_epoch=runtime.snapshot().prefix_epoch;
                if(runtime.EnsureRead(read,policy.strict_escalation_ms).action!=BarrierAction::Pass)throw std::runtime_error("accuracy repaired-prefix Strict failed");
                observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);
                last.result=runtime.ProbeReference(prompt.back());last.commit_seq=runtime.snapshot().commit_seq;
                if(last.result.status!=BackendStatus::OK||last.result.logits.empty())throw std::runtime_error("accuracy repaired-prefix R4 probe failed");
                const auto & prefix=last.result.request;
                if(prefix.SnapshotSize()!=size_t(read.end)*kRounds)throw std::runtime_error("incomplete accuracy probe snapshot");
                if(baseline){
                    reference_prefix.snapshot_slices=prefix.snapshot_slices;
                    reference_prefix.snapshot_rows=prefix.snapshot_rows;
                }
                else {
                    const size_t n=reference_prefix.SnapshotSize();
                    if(prefix.SnapshotSize()!=n)throw std::runtime_error("accuracy prefix slice count mismatch");
                    uint64_t words=0,mismatches=0;double squared=0,max_abs=0;
                    for(size_t i=0;i<n;++i){const auto & a=reference_prefix.SnapshotAt(i);const auto & b=prefix.SnapshotAt(i);
                        if(a.position!=b.position||a.round!=b.round||a.data.size()!=b.data.size())throw std::runtime_error("accuracy prefix layout mismatch");
                        for(size_t j=0;j<a.data.size();++j){const double av=ggml_fp16_to_fp32(a.data[j]),bv=ggml_fp16_to_fp32(b.data[j]);
                            if(!std::isfinite(av)||!std::isfinite(bv))throw std::runtime_error("non-finite repaired KV");
                            const auto d=std::abs(av-bv);max_abs=std::max(max_abs,d);squared+=d*d;++words;mismatches+=a.data[j]!=b.data[j];}
                    }
                    const bool bitwise_logits=reference_logits.at(0).size()==last.result.logits.size()&&
                       !std::memcmp(reference_logits.at(0).data(),last.result.logits.data(),last.result.logits.size()*sizeof(float));
                    if(contract&&(words!=uint64_t(read.end)*4*24*4096||mismatches||!bitwise_logits))
                        throw std::runtime_error("Strict upgrade differs from Full R4 KV or probe logits");
                    out.Emit("accuracy_repair_kv",MonotonicMs(),{{"id",row.id},{"prefix_tokens",int(read.end)},
                        {"probe_logits",int(last.result.logits.size())},{"fp32_logits_bitwise_equal",bitwise_logits},
                        {"strict_bitwise_contract_checked",contract},
                        {"fp16_words",double(words)},{"mismatched_words",double(mismatches)},{"fp16_bitwise_equal",mismatches==0},
                        {"kv_max_abs",max_abs},{"kv_rmse",words?std::sqrt(squared/words):0},{"probe_only",true}});
                }
            }else if(matched)last=advance(prompt.back());
            else for(auto token:prompt)last=advance(token);
            for(size_t pos=0;pos<scored;++pos){
                if(baseline){
                    auto lease=memory->Reserve("accuracy.logits."+std::to_string(pos),last.result.logits.size()*sizeof(float));
                    if(!lease)throw std::runtime_error("accuracy reference logits memory admission");
                    leases.push_back(*lease);reference_logits.push_back(std::move(last.result.logits));
                }else{
                    const auto metrics=aggregate.Add(reference_logits.at(pos),last.result.logits,completion[pos]);
                    example.Add(reference_logits.at(pos),last.result.logits,completion[pos]);
                    auto fields=metrics.object();fields["id"]=row.id;fields["continuation_position"]=int(pos);
                    fields["output_depth"]=int(last.result.request.r_end);fields["kv_commit_seq"]=double(last.commit_seq);
                    out.Emit("accuracy_token",MonotonicMs(),std::move(fields));
                }
                if(pos+1<scored)last=advance(completion[pos]);
            }
#ifdef HETEROLOOP_CUDA_CLI
            for(unsigned p=0;p<samples.size();++p)samples[p].Emit(out,baseline?"cold_full":"cold_reuse",row.id,0,p);
#endif
            if(dedicated)out.Emit("matched_decode",MonotonicMs(),{{"id",row.id},{"reference",baseline},
                {"tokens",int(scored)},{"decode_ms",decode_ms},{"includes_cold_graphs",true}});
            runtime.FinishMeasurements();
        };
        pass(reference,true);pass(candidate,false);
        auto summary=example.Summary().object();summary["id"]=row.id;summary["prompt_tokens"]=int(prompt.size());
        summary["completion_tokens_available"]=int(completion.size());summary["accuracy_kind"]=c.accuracy_kind;summary["acceptance_signed"]=false;
        out.Emit("accuracy_example",MonotonicMs(),std::move(summary));
    }
    auto summary=aggregate.Summary().object();summary["examples"]=int(dataset.size());summary["reference_domain"]=ReferenceDomainName(domain(c));
    summary["acceptance_signed"]=false;summary["simulation"]=false;summary["task_accuracy_claimed"]=false;
    summary["accuracy_kind"]=c.accuracy_kind;
    out.Emit("accuracy_summary",MonotonicMs(),std::move(summary));
}
}
// Only used during the dedicated CUDA warmup. Hash the complete raw output,
// before grammar masking, and each physical KV row, including resident hits.
static std::string agent_scores(const std::vector<float> & logits){
    uint64_t h=1469598103934665603ULL;
    for(const float & v:logits){
        if(!std::isfinite(v))throw std::runtime_error("invalid agent logits");
        uint32_t bits;std::memcpy(&bits,&v,sizeof(bits));h^=bits;h*=1099511628211ULL;
    }
    return std::to_string(h);
}
static void verify_agent_prefix(HeteroLoopRuntime & rt,const AgentTokens & tokens,TelemetryEmitter & out,bool final=false){
    const auto before=rt.snapshot();
    if(rt.selected_history()){
        const auto mixed=rt.PreviewMixed(tokens.back(),before.prefix_epoch);
        if(mixed.status!=BackendStatus::OK||mixed.logits.size()!=49152||before.length+1!=tokens.size()||
           before.commit_seq!=rt.snapshot().commit_seq||before.exact_prefix[1]!=before.length)
            throw std::runtime_error("invalid selected history probe");
        out.Emit("selected_probe",MonotonicMs(),{{"final",final},{"length",int(before.length)},
            {"exact_prefix",int(before.exact_prefix[3])},{"probe_hash",agent_scores(mixed.logits)}});
        return;
    }
    const auto probe=rt.ProbeReference(tokens.back());
    if(probe.status!=BackendStatus::OK||probe.logits.empty()||before.length+1!=tokens.size()||
       before.commit_seq!=rt.snapshot().commit_seq||probe.request.SnapshotSize()!=size_t(before.length)*kRounds)
        throw std::runtime_error("agent probe missing prefix");
    Json::Array rows;
    for(size_t i=0;i<probe.request.SnapshotSize();++i){
        const auto & r=probe.request.SnapshotAt(i);
        if(r.position!=i/kRounds||r.round!=i%kRounds+1||r.data.size()!=24*4096)
            throw std::runtime_error("agent probe row mismatch");
        rows.emplace_back(std::to_string(hash_words(r.data)));
    }
    out.Emit(final?"agent_final_probe":"agent_probe",MonotonicMs(),{{"length",int(before.length)},{"kv_hashes",std::move(rows)},
        {"probe_hash",agent_scores(probe.logits)},{"logits",int(probe.logits.size())},{"probe_token",int(tokens.back())}});
}
static void run_agent(const CliConfig & c,const Profile & profile,const PolicyConfig & policy,TelemetryEmitter & out){
    const auto request=Json::ReadFile(c.prompt_file);
    const auto & turns=request.at("turns").array();
    const bool style=request.object().count("answer_style");
    const auto format=style?request.at("answer_style").string():"number";
    if(request.object().size()!=1u+style||turns.empty()||turns.size()>32||
       (format!="number"&&format!="free"))throw std::invalid_argument("invalid agent turns or answer style");
    std::vector<std::pair<std::string,AgentOptions>> tasks;
    for(const auto & turn:turns){
        AgentOptions options;options.reuse_prefix=c.reuse_prefix;options.max_action_tokens=c.max_new_tokens;
        options.reuse_tool_results=c.reuse_tool_results;
        options.prefill_batch=c.prefill_batch;
        options.retain_for_next_turn=c.agent_handoff&&tasks.size()+1<turns.size();
        for(const auto & item:turn.object()){
            if(item.first=="user")continue;
            const double n=item.second.number();
            if(n<0||n>32||std::floor(n)!=n)throw std::invalid_argument("invalid agent budget");
            if(item.first=="min_calls")options.min_calls=unsigned(n);
            else if(item.first=="max_calls")options.max_calls=unsigned(n);
            else throw std::invalid_argument("unknown agent option");
        }
        if(options.min_calls>options.max_calls||turn.at("user").string().empty())throw std::invalid_argument("invalid agent turn");
        tasks.emplace_back(turn.at("user").string(),options);
    }
    LlamaAgentCodec codec(c.model,c.capacity);
    ToolRegistry tools;
    for(const std::string name:{"add","mul"}){
        tools.Add(name,{{{"a",ToolType::Integer},{"b",ToolType::Integer}},
            [](const ToolCall & call,const std::atomic_bool &){
                const int a=int(call.arguments.at("a").number()),b=int(call.arguments.at("b").number());
                return Json(call.name=="add"?a+b:a*b);
            },true,name=="add"?"Compute a + b.":"Compute a * b."});
    }
    auto thermal=thermal_monitor(c);auto memory=ledger(policy);auto pair=create_pair(c,policy,memory,&out,thermal);
    RuntimeConfig config;config.capacity=c.capacity;config.words_per_layer=4096;config.policy=policy;
    config.reuse_snapshot_rows=true;
    config.consumer=c.consumer;
    config.telemetry=&out;config.physical_memory=memory;config.capture_device_snapshots=true;
    if(!c.token_exit_file.empty())config.token_exit=TokenExitPolicy::Load(c.token_exit_file);
    HtpInflationTracker inflation(profile);ForegroundFrameProbe foreground(c.probe_timeout_ms);ProcMemReader proc;
    bind_probes(c,config,inflation,foreground,out);
    HeteroLoopRuntime runtime(profile,std::move(pair.htp),std::move(pair.gpu),config);
    AgentHooks h;h.now_ms=MonotonicMs;h.telemetry=&out;
    unsigned trial=0;
    h.observe=[&]{
        // Dedicated CUDA benchmarks use the same scheduling clock and graph
        // memory checks as the throughput suite. No synthetic mobile samples.
        if(c.agent_trials)runtime.Tick(MonotonicMs(),true);
        else observe_resources(c,runtime,foreground,thermal.get(),proc,inflation,out);
    };
    h.begin_action=[&](const std::string & grammar){codec.Begin(grammar);};
    h.select=[&](const std::vector<float> & logits){
        if(c.agent_trials&&!trial)out.Emit("agent_logits",MonotonicMs(),{
            {"hash",agent_scores(logits)},{"values",int(logits.size())}});
        return codec.Select(logits);
    };
    h.piece=[&](int32_t token){return codec.Piece(token);};
    h.format_result=[&](const ToolCall & call,const Json & value){
        out.Emit("agent_math",MonotonicMs(),{{"call_id",call.id},{"name",call.name},{"arguments",call.arguments},{"value",value}});
        return codec.Result(value);
    };
    const auto instructions="Use the calculator tools for arithmetic. Arguments must be integers between -9999 and 9999.\n"+
        tools.Instructions()+(format=="number"?" Give only the number in the final field.":" Follow the requested answer format in the final field.");
    AgentLoop loop(runtime,"agent",std::move(tools),std::move(h));
    unsigned total=0,hits=0;
    for(;trial<=c.agent_trials;++trial){
        AgentTokens history;
        if(c.agent_trials){
            // Drop only the preceding trial's history. Keep model and graph
            // caches warm and keep ordinary prefix reuse within a dialogue.
            if(trial)runtime.AlignPrompt("agent",codec.Prompt({},tasks.front().first,instructions),false);
            out.Emit("agent_trial",MonotonicMs(),{{"trial",int(trial)},{"warmup",!trial},{"dedicated_cuda",true}});
        }
        const auto started=MonotonicMs();
        for(const auto & task:tasks){
            out.Emit("agent_request",MonotonicMs(),{{"min_calls",int(task.second.min_calls)},{"max_calls",int(task.second.max_calls)},
                {"tool_cache",c.reuse_tool_results},{"answer_style",format},{"retain_for_next_turn",task.second.retain_for_next_turn},
                {"chat_template",codec.fallback()?"chatml":"model"},{"prefix_reuse",c.reuse_prefix},{"sampling","llama_grammar_greedy"}});
            auto result=loop.Run(codec.Prompt(history,task.first,instructions),task.second);
            out.Emit("agent_answer",MonotonicMs(),{{"answer",result.answer},{"calls",int(result.calls)}});
            total+=result.calls;hits+=result.cache_hits;history=std::move(result.transcript);
            if(c.agent_trials&&!trial&&task.second.retain_for_next_turn)verify_agent_prefix(runtime,history,out);
        }
        if(c.agent_trials)out.Emit("agent_trial_end",MonotonicMs(),{{"trial",int(trial)},{"wall_ms",MonotonicMs()-started}});
        // The last answer has no consumer. Only in CUDA warmup, after timing,
        // verify Strict against R4 or probe the mixed history without a drain.
        if(c.agent_trials&&!trial&&c.agent_handoff){
            const auto s=runtime.snapshot();
            if(!s.length||(!runtime.selected_history()&&!runtime.EnsureTargets({{s.length-1,kRounds}},s.prefix_epoch)))
                throw std::runtime_error("final Agent verification barrier failed");
            verify_agent_prefix(runtime,history,out,true);
        }
    }
    loop.Close();runtime.FinishMeasurements();
    out.Emit("agent_summary",MonotonicMs(),{{"turns",int(tasks.size()*trial)},{"calls",int(total)},{"prefix_reuse",c.reuse_prefix},
        {"executions",int(total-hits)},{"tool_cache_hits",int(hits)},
        {"tool_execution","local_math"},{"simulation",false},{"task_accuracy_claimed",false},{"acceptance_signed",false}});
}
int main(int argc,char ** argv) {
    try{
        #ifdef HETEROLOOP_CUDA_CLI
        constexpr auto target=CliTarget::Cuda;
#else
        constexpr auto target=CliTarget::Android;
#endif
        const auto c=ParseCli(CommandLineUtf8(argc,argv),target);
        if(c.help){std::cout<<CliHelp(target);return 0;}
        if(target==CliTarget::Cuda){
            const auto * visible=std::getenv("CUDA_VISIBLE_DEVICES");
            if(!visible||!*visible)throw std::invalid_argument("Set CUDA_VISIBLE_DEVICES explicitly before CUDA execution");
        }
#if !defined(__ANDROID__) && !defined(HETEROLOOP_CUDA_CLI)
        throw std::runtime_error("device CLI execution requires Android; use host CTests for local verification");
#endif
        const auto profile=Profile::Load(c.profile);const auto p=c.Effective(c.ablation);validate_platform(c,p);
        if(profile.layout().segmented())throw std::invalid_argument("this llama bridge only admits Ouro");
        const auto tokens=(c.mode==DeviceMode::WeightAudit||c.mode==DeviceMode::Accuracy||c.mode==DeviceMode::Agent)?std::vector<llama_token>{}:tokenize(c,c.prompt_file);
        std::ofstream file;if(!c.output.empty()){file.open(std::filesystem::u8path(c.output));if(!file)throw std::runtime_error("cannot open output");}
        TelemetryEmitter out(c.output.empty()?std::cout:file);
        out.Emit("device_run",MonotonicMs(),{{"mode",DeviceModeName(c.mode)},{"experiment",c.experiment},{"ablation",c.experiment=="ablation"?Json(int(c.ablation)):Json()},
            {"device",c.target==CliTarget::Cuda?"CUDA GPU":"PLK110"},{"platform",c.target==CliTarget::Cuda?"CUDA/same-GPU logical lanes":"SM8850/v81/Adreno840"},{"reference_domain",ReferenceDomainName(domain(c))},{"heterogeneous_hardware",c.target!=CliTarget::Cuda},{"simulation",false},{"acceptance_signed",false},{"model",c.model},{"policy",p.ToJson()}});
        if(c.mode==DeviceMode::WeightAudit){out.Emit("weight_audit",MonotonicMs(),Sm8850DeviceFactory::AuditWeights().ToJson().object());return 0;}
        if(p.profile_only){out.Emit("policy_config",MonotonicMs(),p.ToJson().object());return 0;}
        if(c.mode==DeviceMode::Accuracy){run_accuracy(c,profile,out);return 0;}
#ifdef HETEROLOOP_CUDA_CLI
        if(c.mode==DeviceMode::Throughput){RunCudaThroughput(c,profile,tokens,out);return 0;}
#endif
        if(c.mode==DeviceMode::Agent){run_agent(c,profile,p,out);return 0;}
        if(c.mode==DeviceMode::Generate){run_generation(c,profile,tokens,out);return 0;}
        if(c.mode==DeviceMode::Baseline){run_baseline(c,profile,tokens,out);return 0;}
        if(c.mode==DeviceMode::Equivalence){const auto reference=equivalence_pass(c,tokens,0,out);bool equal=true;
            for(unsigned split=1;split<4;++split){
                const auto candidate=equivalence_pass(c,tokens,split,out);const bool match=reference.words==candidate.words;
                const bool probe=!reference.probe_logits.empty();bool logits_equal=true;Json maximum,rmse,top1;
                if(probe){AccuracyMetrics comparison;const auto metrics=comparison.Add(reference.probe_logits,candidate.probe_logits,0);
                    maximum=metrics.at("logit_max_abs");rmse=metrics.at("logit_rmse");top1=metrics.at("top1_agreement");
                    logits_equal=std::memcmp(reference.probe_logits.data(),candidate.probe_logits.data(),reference.probe_logits.size()*sizeof(float))==0;
                }
                equal=equal&&match&&logits_equal;
                out.Emit("e1_equivalence",MonotonicMs(),{{"split",int(split)},{"recovery_lane",c.e1_recovery_lane},
                    {"fp16_bitwise_equal",match},{"fp16_words_compared",double(reference.words.size())},
                    {"probe_checked",probe},{"fp32_logits_bitwise_equal",probe?Json(logits_equal):Json()},
                    {"probe_logit_max_abs",maximum},{"probe_logit_rmse",rmse},{"probe_top1_equal",top1},{"acceptance_signed",false}});
            }return equal?0:2;
        }
        if(c.mode==DeviceMode::Matrix){for(unsigned arm=0;arm<6;++arm){auto arm_policy=c.Effective(arm);
            out.Emit("matrix_arm",MonotonicMs(),{{"ablation",int(arm)},{"foreground_source",c.foreground_socket}});run_runtime(c,profile,tokens,arm_policy,c.tool_window_ms<0?400:c.tool_window_ms,out);}}
        else if(c.mode==DeviceMode::ToolWait){const auto windows=c.tool_window_ms<0?std::vector<double>{0,400,1000}:std::vector<double>{c.tool_window_ms};for(double window:windows)run_runtime(c,profile,tokens,p,window,out);}
        else run_runtime(c,profile,tokens,p,c.tool_window_ms<0?0:c.tool_window_ms,out);
        return 0;
    }catch(const std::exception & e){std::cerr<<"heteroloop_android_cli: "<<e.what()<<'\n';return 1;}
}
