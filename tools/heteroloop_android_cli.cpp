#include "runtime/cli_config.h"
#include "runtime/engine.h"
#include "runtime/generation.h"
#include "platform/android/probes.h"
#include "platform/sm8850/device_factory.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>
#include <algorithm>
#include <cmath>
using namespace heteroloop;
namespace {
std::vector<llama_token> tokenize(const CliConfig & c,const std::string & path,bool special=true) {
    std::ifstream in(std::filesystem::u8path(path),std::ios::binary);
    if(!in)throw std::runtime_error("cannot read prompt file");
    const std::string text((std::istreambuf_iterator<char>(in)),{});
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
Sm8850Options options(const CliConfig & c,PolicyConfig p,TelemetryEmitter * telemetry=nullptr,std::shared_ptr<ThermalMonitor> monitor={}){Sm8850Options o;o.model=c.model;o.cl_cache=c.cl_cache;o.capacity=c.capacity;o.policy=std::move(p);o.telemetry=telemetry;o.thermal_monitor=std::move(monitor);o.Validate();return o;}
std::shared_ptr<PhysicalMemoryLedger> ledger(const PolicyConfig & p) {
    const auto m=ProcMemReader{}.Read();if(!m.mem_known)throw std::runtime_error("MemAvailable unavailable");
    return std::make_shared<PhysicalMemoryLedger>(m.mem_available,m.mem_available,uint64_t(p.mem_floor_mib)*MiB);
}
void observe_resources(HeteroLoopRuntime & runtime,ForegroundFrameProbe & foreground,ThermalMonitor & thermal,
    ProcMemReader & proc,HtpInflationTracker & inflation,TelemetryEmitter & out) {
    const auto now=MonotonicMs();foreground.Poll(now);const auto m=proc.Read();const auto t=thermal.Read();
    const auto sample=foreground.Sample(now,m,t,inflation);runtime.ObserveResources(sample);
    Json::Object temperatures;for(const auto & entry:t.celsius)temperatures.emplace(entry.first,entry.second);
    out.Emit("resource_sample",now,{{"probe_known",sample.probe_known},
        {"rho_htp",std::isfinite(sample.rho_htp)?Json(sample.rho_htp):Json()},
        {"thermal",int(t.level)},{"thermal_known",t.known},{"thermal_sensor_complete",t.sensor_complete},
        {"thermal_status",t.android_status},{"thermal_source",t.source},{"thermal_monotonic_ms",t.monotonic_ms},
        {"thermal_celsius",std::move(temperatures)},{"mem_available",double(m.mem_available)},
        {"pss",double(m.pss)},{"rss",double(m.rss)},{"private_dirty",double(m.private_dirty)},
        {"foreground_active",sample.foreground_active},{"foreground_timestamp_ms",sample.foreground_timestamp_ms},
        {"scroll_p95_ms",std::isfinite(sample.scroll_p95_ms)?Json(sample.scroll_p95_ms):Json()},
        {"webgl_p95_ms",std::isfinite(sample.webgl_p95_ms)?Json(sample.webgl_p95_ms):Json()},{"qos",int(runtime.qos())}});
}
void run_runtime(const CliConfig & c,const Profile & profile,const std::vector<llama_token> & tokens,PolicyConfig policy,double window,TelemetryEmitter & out) {
    auto thermal=std::make_shared<ThermalMonitor>();
    auto memory=ledger(policy);auto pair=Sm8850DeviceFactory(options(c,policy,&out,thermal),memory).CreatePair();
    RuntimeConfig config;config.capacity=c.capacity;config.words_per_layer=4096;config.policy=policy;config.telemetry=&out;
    config.physical_memory=memory;config.capture_device_snapshots=true;
    HeteroLoopRuntime runtime(profile,std::move(pair.htp),std::move(pair.gpu),config);
    HtpInflationTracker inflation(profile);ForegroundFrameProbe foreground(c.probe_timeout_ms);ProcMemReader proc;
    if(!c.foreground_socket.empty()){std::string error;if(!foreground.Open(c.foreground_socket,error))throw std::runtime_error(error);}
    uint64_t revision=0;
    auto event=[&](AgentStage stage,AgentEventKind kind,std::string call={}){
        AgentEvent e;e.session_id="android";e.turn_id=1;e.revision=++revision;e.monotonic_us=uint64_t(MonotonicMs()*1000);e.stage=stage;e.kind=kind;e.call_id=std::move(call);
        if(runtime.SubmitAgentEvent(e)!=EventDisposition::Accepted)throw std::runtime_error("agent event rejected");
        out.Emit("agent_event",e.monotonic_us/1000.0,{{"stage",int(stage)},{"kind",int(kind)},{"call_id",e.call_id}});
    };
    auto observe=[&]{observe_resources(runtime,foreground,*thermal,proc,inflation,out);};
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
        // Observations cannot self-calibrate under foreground contention. The
        // tracker intentionally remains unknown until explicit reference calibration.
        inflation.Observe(unsigned(i+1),step.result.elapsed_ms,step.result.request.r_end);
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
    out.Emit("device_summary",MonotonicMs(),{{"mode",DeviceModeName(c.mode)},{"simulation",false},{"acceptance_signed",false},{"fixed_history",true},{"tokens",int(tokens.size())},{"tool_window_ms",window},{"strict_pass",barrier.action==BarrierAction::Pass},{"tool_return_to_read_ms",read_ms},{"tool_return_to_first_output_ms",first_output_ms<0?Json():Json(first_output_ms)},{"wall_ms",MonotonicMs()-start},{"reserved_bytes",double(memory->reserved())},{"ledger_peak_bytes",double(memory->peak())}});
    if(barrier.action!=BarrierAction::Pass)throw std::runtime_error("native Strict failed");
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
        auto memory=ledger(policy);auto pair=Sm8850DeviceFactory(options(c,policy,&out),memory).CreatePair();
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
            KvManager kv(c.capacity,4096,memory);HiddenStatePool pool;HtpOwner owner(std::move(pair.htp),kv);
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
    if(prompt.size()+tool.size()>c.capacity)throw std::invalid_argument("prompt and tool text exceed capacity");
    auto params=llama_model_default_params();params.vocab_only=true;params.n_gpu_layers=0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> vocabulary(llama_model_load_from_file(c.model.c_str(),params),llama_model_free);
    if(!vocabulary)throw std::runtime_error("generation vocabulary unavailable");
    const auto * vocab=llama_model_get_vocab(vocabulary.get());
    auto thermal=std::make_shared<ThermalMonitor>();auto memory=ledger(policy);auto pair=Sm8850DeviceFactory(options(c,policy,&out,thermal),memory).CreatePair();
    RuntimeConfig config;config.capacity=c.capacity;config.words_per_layer=4096;config.policy=policy;
    config.telemetry=&out;config.physical_memory=memory;config.capture_device_snapshots=true;
    HeteroLoopRuntime runtime(profile,std::move(pair.htp),std::move(pair.gpu),config);
    ForegroundFrameProbe foreground(c.probe_timeout_ms);HtpInflationTracker inflation(profile);ProcMemReader proc;
    if(!c.foreground_socket.empty()){std::string error;if(!foreground.Open(c.foreground_socket,error))throw std::runtime_error(error);}
    std::string text,bytes_hex;Json::Array token_ids;
    GenerationHooks hooks;hooks.now_ms=MonotonicMs;
    hooks.observe=[&]{observe_resources(runtime,foreground,*thermal,proc,inflation,out);};
    hooks.is_eog=[vocab](int32_t token){return llama_vocab_is_eog(vocab,token);};
    hooks.event=[&](const AgentEvent & e){out.Emit("agent_event",e.monotonic_us/1000.0,
        {{"stage",int(e.stage)},{"kind",int(e.kind)},{"call_id",e.call_id}});};
    hooks.tool_wait=[&](double ms){const auto start=MonotonicMs();do{observe_resources(runtime,foreground,*thermal,proc,inflation,out);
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
        {"provided_tool_text",!tool.empty()},{"external_tool_executed",false},{"generated_tokens",int(result.tokens.size())},
        {"stop_reason",result.stop_reason},{"token_ids",std::move(token_ids)},{"text",Utf8Display(text)},
        {"output_bytes_hex",bytes_hex},{"wall_ms",MonotonicMs()-start},{"ledger_peak_bytes",double(memory->peak())}});
}
std::vector<uint16_t> equivalence_pass(const CliConfig & c,const std::vector<llama_token> & tokens,unsigned split,TelemetryEmitter & out) {
    auto policy=c.Effective(c.ablation);auto memory=ledger(policy);
    auto pair=Sm8850DeviceFactory(options(c,policy,&out),memory).CreatePair();
    auto master=memory->Reserve("equiv.master",PhysicalMemoryLedger::KVBytes(c.capacity));if(!master)throw std::runtime_error("equivalence master admission");
    struct Release {std::shared_ptr<PhysicalMemoryLedger> m;MemoryLease l;~Release(){m->Release(l,true);}} release{memory,*master};
    KvManager kv(c.capacity,4096,memory);HtpOwner owner(std::move(pair.htp),kv);std::vector<uint16_t> values;
    uint64_t id=0;
    for(unsigned pos=0;pos<tokens.size();++pos){
        GraphRequest request;request.id=++id;request.begin=pos;request.end=pos+1;request.r_end=split?split:4;request.tokens={tokens[pos]};request.device_generation=owner.generation();ConfigureGraph(request,policy);
        auto result=owner.Submit(kv.Prepare(request)).get();
        if(result.status!=BackendStatus::OK||owner.Commit(result).get()!=CommitStatus::Committed)throw std::runtime_error("E1 decode failure");
        if(split){
            request.id=++id;request.recovery=true;request.tokens.clear();request.hidden=result.hidden;request.r_begin=split;request.r_end=4;request.skip_tok_embd=true;request.skip_lm_head=true;
            const auto boundary=kv.AcquireSnapshot().slots[pos][split-1];
            result=owner.Submit(kv.PrepareRecovery(request,{{pos,split,boundary.version,boundary.epoch}})).get();
            if(result.status!=BackendStatus::OK||owner.Commit(result).get()!=CommitStatus::Committed)throw std::runtime_error("E1 sliced recovery failure");
        }
        for(unsigned round=1;round<=4;++round){const auto payload=kv.ReadSlice(pos,round);
            values.insert(values.end(),payload.begin(),payload.end());
            for(unsigned layer=0;layer<24;++layer){std::vector<uint16_t> words(payload.begin()+layer*4096,payload.begin()+(layer+1)*4096);const auto h=hash_words(words);
                out.Emit("e1_layer",MonotonicMs(),{{"split",int(split)},{"position",int(pos)},{"round",int(round)},{"layer",int(layer)},{"fp16_hash",std::to_string(h)}});
            }
        }
    }
    return values;
}
}
int main(int argc,char ** argv) {
    try{
        const auto c=ParseCli(CommandLineUtf8(argc,argv),CliTarget::Android);
        if(c.help){std::cout<<CliHelp(CliTarget::Android);return 0;}
#ifndef __ANDROID__
        throw std::runtime_error("device CLI execution requires Android; use host CTests for local verification");
#endif
        const auto profile=Profile::Load(c.profile);const auto p=c.Effective(c.ablation);options(c,p).Validate();
        const auto tokens=c.mode==DeviceMode::WeightAudit?std::vector<llama_token>{}:tokenize(c,c.prompt_file);
        std::ofstream file;if(!c.output.empty()){file.open(std::filesystem::u8path(c.output));if(!file)throw std::runtime_error("cannot open output");}
        TelemetryEmitter out(c.output.empty()?std::cout:file);
        out.Emit("device_run",MonotonicMs(),{{"mode",DeviceModeName(c.mode)},{"experiment",c.experiment},{"ablation",c.experiment=="ablation"?Json(int(c.ablation)):Json()},
            {"device","PLK110"},{"platform","SM8850/v81/Adreno840"},{"simulation",false},{"acceptance_signed",false},{"model",c.model},{"policy",p.ToJson()}});
        if(c.mode==DeviceMode::WeightAudit){out.Emit("weight_audit",MonotonicMs(),Sm8850DeviceFactory::AuditWeights().ToJson().object());return 0;}
        if(p.profile_only){out.Emit("policy_config",MonotonicMs(),p.ToJson().object());return 0;}
        if(c.mode==DeviceMode::Generate){run_generation(c,profile,tokens,out);return 0;}
        if(c.mode==DeviceMode::Baseline){run_baseline(c,profile,tokens,out);return 0;}
        if(c.mode==DeviceMode::Equivalence){const auto reference=equivalence_pass(c,tokens,0,out);bool equal=true;
            for(unsigned split=1;split<4;++split){const bool match=reference==equivalence_pass(c,tokens,split,out);equal=equal&&match;out.Emit("e1_equivalence",MonotonicMs(),{{"split",int(split)},{"fp16_bitwise_equal",match},{"fp16_words_compared",double(reference.size())},{"acceptance_signed",false}});}return equal?0:2;
        }
        if(c.mode==DeviceMode::Matrix){for(unsigned arm=0;arm<6;++arm){auto arm_policy=c.Effective(arm);
            out.Emit("matrix_arm",MonotonicMs(),{{"ablation",int(arm)},{"foreground_source",c.foreground_socket}});run_runtime(c,profile,tokens,arm_policy,c.tool_window_ms<0?400:c.tool_window_ms,out);}}
        else if(c.mode==DeviceMode::ToolWait){const auto windows=c.tool_window_ms<0?std::vector<double>{0,400,1000}:std::vector<double>{c.tool_window_ms};for(double window:windows)run_runtime(c,profile,tokens,p,window,out);}
        else run_runtime(c,profile,tokens,p,c.tool_window_ms<0?0:c.tool_window_ms,out);
        return 0;
    }catch(const std::exception & e){std::cerr<<"heteroloop_android_cli: "<<e.what()<<'\n';return 1;}
}
