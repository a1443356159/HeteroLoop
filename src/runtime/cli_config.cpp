#include "runtime/cli_config.h"
#include <algorithm>
#include <cmath>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif
namespace heteroloop {
std::vector<std::string> CommandLineUtf8(int argc,char ** argv) {
    std::vector<std::string> args;
#ifdef _WIN32
    int count=0;auto ** wide=CommandLineToArgvW(GetCommandLineW(),&count);
    if(!wide)throw std::runtime_error("cannot read Unicode command line");
    for(int i=0;i<count;++i){
        const int n=WideCharToMultiByte(CP_UTF8,0,wide[i],-1,nullptr,0,nullptr,nullptr);
        std::string s(size_t(n),'\0');WideCharToMultiByte(CP_UTF8,0,wide[i],-1,s.data(),n,nullptr,nullptr);
        s.pop_back();args.push_back(std::move(s));
    }
    LocalFree(wide);(void)argc;(void)argv;
#else
    for(int i=0;i<argc;++i)args.emplace_back(argv[i]);
#endif
    return args;
}
DeviceMode ParseDeviceMode(const std::string & s) {
    if(s=="unit")return DeviceMode::Unit;
    if(s=="e1_equiv")return DeviceMode::Equivalence;
    if(s=="e4_qos")return DeviceMode::QoS;
    if(s=="e52_toolwait")return DeviceMode::ToolWait;
    if(s=="e6_matrix")return DeviceMode::Matrix;
    if(s=="weight_audit")return DeviceMode::WeightAudit;
    if(s=="generate")return DeviceMode::Generate;
    if(s=="agent")return DeviceMode::Agent;
    if(s=="throughput")return DeviceMode::Throughput;
    if(s=="baseline")return DeviceMode::Baseline;
    if(s=="accuracy")return DeviceMode::Accuracy;
    throw std::invalid_argument("unknown device mode "+s);
}
const char * DeviceModeName(DeviceMode m) {
    switch(m){
    case DeviceMode::Unit:return "unit";case DeviceMode::Equivalence:return "e1_equiv";
    case DeviceMode::QoS:return "e4_qos";case DeviceMode::ToolWait:return "e52_toolwait";
    case DeviceMode::Matrix:return "e6_matrix";case DeviceMode::WeightAudit:return "weight_audit";
    case DeviceMode::Generate:return "generate";
    case DeviceMode::Agent:return "agent";
    case DeviceMode::Throughput:return "throughput";
    case DeviceMode::Baseline:return "baseline";
    case DeviceMode::Accuracy:return "accuracy";
    }
    throw std::invalid_argument("invalid device mode");
}
PolicyConfig CliConfig::Effective(unsigned arm) const {
    auto p=experiment=="custom"?PolicyConfig{}:PolicyConfig::Ablation(arm);
    if(experiment=="ablation")for(const auto * key:{"adaptive_depth","demand_admission","resource_admission","hetero_repair","htp_full","profile_only"}) {
        const auto expected=p.ToJson().at(key).Dump();
        for(const auto * values:{&file_values,&overrides}){
            const auto i=values->find(key);
            if(i!=values->end()&&i->second.Dump()!=expected)throw std::invalid_argument(std::string("ablation flag is frozen: ")+key+"; use --experiment custom for a custom policy");
        }
    }
    p.Apply(file_values);p.Apply(overrides);
    if(p.htp_full&&p.fixed_output_depth&&p.fixed_output_depth!=4)throw std::invalid_argument("htp_full conflicts with fixed_output_depth !=4");
    if(experiment=="ablation"&&!p.fixed_output_depth)p.fixed_output_depth=arm==0?4:2;
    p.Validate();return p;
}
CliConfig ParseCli(const std::vector<std::string> & args,CliTarget target) {
    bool agent_option=false,batch_option=false;
    unsigned joint_rows=0;
    std::optional<JointProjection> projection;
    CliConfig c;c.target=target;if(target==CliTarget::Cuda)c.profile="profiles/cuda_accuracy.json";std::vector<std::string> files;const auto schema=PolicyConfig{}.ToJson();
    auto number=[](const std::string & v,double lo,double hi){const auto n=Json::Parse(v).number();if(!std::isfinite(n)||n<lo||n>hi)throw std::invalid_argument("CLI number out of range");return n;};
    for(size_t i=1;i<args.size();++i){
        const auto & a=args[i];
        if(a=="--help"){c.help=true;continue;}
        if(a=="--matrix"&&target==CliTarget::Replay){c.matrix=true;continue;}
        if(i+1==args.size())throw std::invalid_argument("missing option value: "+a);
        const auto & v=args[++i];
        if(a=="--profile")c.profile=v;
        else if(a=="--experiment")c.experiment=v;
        else if(a=="--prefill-batch"&&target!=CliTarget::Replay){
            const auto n=number(v,1,target==CliTarget::Cuda?128:4);
            if(n!=std::floor(n)||(target==CliTarget::Android&&n==3))throw std::invalid_argument("invalid prefill batch");
            c.prefill_batch=unsigned(n);batch_option=true;
        }
        else if(a=="--throughput-path"&&target==CliTarget::Cuda){
            if(v!="native"&&v!="runtime"&&v!="staged"&&v!="joint"&&v!="continuous"&&v!="serial"&&v!="loop-suite"&&v!="recovery"&&v!="wide")throw std::invalid_argument("invalid throughput path");
            c.throughput_path=v;
        }
        else if(a=="--dataset-file"&&target!=CliTarget::Replay)c.dataset_file=v;
        else if(a=="--token-exit-config"&&target!=CliTarget::Replay)c.token_exit_file=v;
        else if(a=="--consumer-config"&&target!=CliTarget::Replay){
            if(c.consumer)throw std::invalid_argument("duplicate consumer config");
            c.consumer=KvConsumerPolicy::Parse(Json::ReadFile(v));
        }
        else if(a=="--joint-rows"&&target==CliTarget::Cuda){
            const auto n=number(v,1,kMaxWideRepairs);
            if(joint_rows||n!=std::floor(n))throw std::invalid_argument("expected one integer joint row count");
            joint_rows=unsigned(n);
        }
        else if(a=="--joint-projection"&&target==CliTarget::Cuda){
            if(projection||(v!="native"&&v!="grouped"))throw std::invalid_argument("expected one native or grouped projection");
            projection=v=="native"?JointProjection::Native:JointProjection::Grouped;
        }
        else if(a=="--agent-trials"&&target==CliTarget::Cuda){
            const auto n=number(v,1,20);
            if(c.agent_trials||n!=std::floor(n))throw std::invalid_argument("expected one integer agent trial count");
            agent_option=true;c.agent_trials=unsigned(n);
        }
        else if((a=="--prefix-reuse"||a=="--tool-cache"||a=="--agent-handoff")&&target!=CliTarget::Replay){
            if(v!="0"&&v!="1")throw std::invalid_argument(a+" requires 0 or 1");
            agent_option=true;
            if(a=="--prefix-reuse")c.reuse_prefix=v=="1";
            else if(a=="--agent-handoff")c.agent_handoff=v=="1";
            else c.reuse_tool_results=v=="1";
        }
        else if(a=="--accuracy-kind"&&target!=CliTarget::Replay)c.accuracy_kind=v;
        else if(a=="--decode-control"&&target==CliTarget::Cuda)c.decode_control=v;
        else if(a=="--e1-recovery-lane"&&target!=CliTarget::Replay)c.e1_recovery_lane=v;
        else if(a=="--max-examples"&&target!=CliTarget::Replay){const auto n=number(v,1,1000000);if(n!=std::floor(n))throw std::invalid_argument("integer example count required");c.max_examples=unsigned(n);}
        else if((a=="--cuda-device"||a=="--cuda-vram-floor-mib")&&target==CliTarget::Cuda){const auto n=number(v,a=="--cuda-device"?0:512,a=="--cuda-device"?1024:1048576);if(n!=std::floor(n))throw std::invalid_argument("integer CUDA option required");if(a=="--cuda-device")c.cuda_device=unsigned(n);else c.cuda_vram_floor_mib=unsigned(n);}
        else if(a=="--baseline-order"&&target!=CliTarget::Replay)c.baseline_order=v;
        else if(a=="--output")c.output=v;
        else if(a=="--config")files.push_back(v);
        else if(a=="--tool-window-ms")c.tool_window_ms=number(v,0,1000000);
        else if(a=="--ablation"){if(v.size()!=2||v[0]!='B'||v[1]<'0'||v[1]>'5')throw std::invalid_argument("ablation must be B0..B5");c.ablation=unsigned(v[1]-'0');c.ablation_explicit=true;}
        else if(a=="--trace"&&target==CliTarget::Replay)c.trace=v;
        else if(a=="--load"&&target==CliTarget::Replay)c.load=v;
        else if(a=="--model"&&target!=CliTarget::Replay)c.model=v;
        else if(a=="--prompt-file"&&target!=CliTarget::Replay)c.prompt_file=v;
        else if(a=="--tool-result-file"&&target!=CliTarget::Replay)c.tool_result_file=v;
        else if(a=="--tool-call-tokens"&&target!=CliTarget::Replay){
            const auto n=number(v,1,2048);
            if(n!=std::floor(n))throw std::invalid_argument("integer tool call budget required");
            c.tool_call_tokens=unsigned(n);
        }
        else if(a=="--max-new-tokens"&&target!=CliTarget::Replay){const auto n=number(v,1,2048);if(std::floor(n)!=n)throw std::invalid_argument("integer token count required");c.max_new_tokens=unsigned(n);}
        else if((a=="--warmup-tokens"||a=="--measure-tokens")&&target!=CliTarget::Replay){const auto n=number(v,a=="--warmup-tokens"?0:1,2048);if(std::floor(n)!=n)throw std::invalid_argument("integer token count required");if(a=="--warmup-tokens")c.warmup_tokens=unsigned(n);else c.measure_tokens=unsigned(n);}
        else if(a=="--foreground-socket"&&target!=CliTarget::Replay)c.foreground_socket=v;
        else if(a=="--htp-baseline"&&target==CliTarget::Android)c.htp_baseline=v;
        else if(a=="--cl-cache"&&target==CliTarget::Android)c.cl_cache=v;
        else if(a=="--probe-timeout-ms"&&target!=CliTarget::Replay)c.probe_timeout_ms=number(v,1,60000);
        else if(a=="--capacity"&&target!=CliTarget::Replay){const auto n=number(v,1,2048);if(std::floor(n)!=n)throw std::invalid_argument("integer capacity required");c.capacity=unsigned(n);}
        else if(a=="--mode"&&target!=CliTarget::Replay)c.mode=ParseDeviceMode(v);
        else {
            if(a.rfind("--",0)!=0)throw std::invalid_argument("unknown option "+a);
            auto k=a.substr(2);std::replace(k.begin(),k.end(),'-','_');
            auto it=schema.object().find(k);if(it==schema.object().end())throw std::invalid_argument("unknown option "+a);
            const auto kind=it->second.Dump();
            if(kind=="true"||kind=="false"){
                if(v!="0"&&v!="1"&&v!="true"&&v!="false")throw std::invalid_argument("boolean values must be 0/1 or true/false");
                c.overrides[k]=v=="1"||v=="true";
            }else if(kind.front()=='"')c.overrides[k]=v;
            else c.overrides[k]=Json::Parse(v);
        }
    }
    if(c.experiment!="ablation"&&c.experiment!="custom")throw std::invalid_argument("experiment must be ablation or custom");
    if(c.e1_recovery_lane!="primary"&&c.e1_recovery_lane!="secondary")throw std::invalid_argument("E1 recovery lane must be primary or secondary");
    const bool profile_decode=c.accuracy_kind=="decode_profile";
    if(profile_decode){
        const auto & arm=c.decode_control;
        if(target!=CliTarget::Cuda||c.capacity!=512||!c.consumer||!c.consumer->selected_history()||
           c.consumer->budget.rounds||!c.foreground_socket.empty()||
           (arm!="full"&&arm!="reuse"&&arm!="guard2"&&arm!="fixed2"&&arm!="quiet"&&arm!="native"&&arm!="staged4"&&
            arm!="generic"&&arm!="direct"&&arm!="resident"))
            throw std::invalid_argument("decode_profile requires CUDA 512, a zero-budget selected consumer and a valid control");
    }else if(!c.decode_control.empty())throw std::invalid_argument("decode-control requires decode_profile");
    const bool matched_history=profile_decode||c.accuracy_kind=="selected_history"||c.accuracy_kind=="selected_dedicated";
    if(c.accuracy_kind!="completion"&&c.accuracy_kind!="repaired_prefix"&&c.accuracy_kind!="kv_invalidation"&&
       c.accuracy_kind!="progressive_prefix"&&c.accuracy_kind!="recovery_contract"&&c.accuracy_kind!="joint_projection"&&
       !matched_history)
        throw std::invalid_argument("invalid accuracy-kind");
    if(c.baseline_order!="reference_first"&&c.baseline_order!="runtime_first")throw std::invalid_argument("invalid baseline order");
    if(c.experiment=="custom"&&(c.ablation_explicit||c.matrix||c.mode==DeviceMode::Matrix))throw std::invalid_argument("custom experiment cannot carry an ablation label or matrix");
    for(const auto & f:files){const auto j=Json::ReadFile(f);for(const auto & e:j.object())c.file_values[e.first]=e.second;}
    if((c.matrix||c.mode==DeviceMode::Matrix)&&(c.file_values.count("fixed_output_depth")||c.overrides.count("fixed_output_depth")))
        throw std::invalid_argument("matrix freezes per-arm depth: B0 R4, B1..B5 R2");
    if(c.matrix||(target!=CliTarget::Replay&&c.mode==DeviceMode::Matrix))for(const auto * k:{"adaptive_depth","demand_admission","resource_admission","hetero_repair","htp_full","profile_only"})
        if(c.file_values.count(k)||c.overrides.count(k))throw std::invalid_argument("matrix freezes B0..B5 feature flags; use single-arm overrides");
    (void)c.Effective(c.ablation);
    if(joint_rows||projection){
        if(!c.consumer||!c.consumer->lookahead)throw std::invalid_argument("joint overrides need a lookahead consumer");
        if(projection)c.consumer->lookahead->projection=*projection;
        if(joint_rows)c.consumer->lookahead->max_paired_rows=joint_rows;
        c.consumer->Validate();
    }
    if(c.consumer){
        const auto p=c.Effective(c.ablation);
        if(c.consumer->selected_history()&&(target!=CliTarget::Cuda||c.token_exit_file.empty()||
           (c.mode!=DeviceMode::Agent&&c.mode!=DeviceMode::Generate&&
           !(c.mode==DeviceMode::Accuracy&&(c.accuracy_kind=="completion"||matched_history)))))
            throw std::invalid_argument("selected history requires CUDA dynamic decode");
        if(c.consumer->lookahead&&c.consumer->lookahead->projection!=JointProjection::Compact&&
           (target!=CliTarget::Cuda||c.mode==DeviceMode::Throughput||p.affinity_mode=="gpu_only"))
            throw std::invalid_argument("wide joint projections require live primary CUDA recovery");
        if(c.experiment!="custom"||p.htp_full||p.profile_only||p.barrier_mode_override=="best_available"||
           !(c.mode==DeviceMode::Generate||c.mode==DeviceMode::Agent||c.mode==DeviceMode::ToolWait||
             c.mode==DeviceMode::Unit||(c.mode==DeviceMode::Throughput&&c.throughput_path=="recovery")||(c.mode==DeviceMode::Accuracy&&
             (c.accuracy_kind=="completion"||c.accuracy_kind=="repaired_prefix"||matched_history))))
            throw std::invalid_argument("consumer-config requires custom live execution with bounded or strict history");
    }
    if(matched_history&&(target!=CliTarget::Cuda||!c.consumer||c.token_exit_file.empty()))
        throw std::invalid_argument("matched history requires CUDA token exit and consumer policy");
    if(c.accuracy_kind=="progressive_prefix"||c.accuracy_kind=="recovery_contract"){
        const auto policy=c.Effective(c.ablation);
        if(c.mode!=DeviceMode::Accuracy||c.experiment!="custom"||!c.token_exit_file.empty()||
           policy.fixed_output_depth!=2||!policy.hetero_repair||policy.timing_policy!="on_demand")
            throw std::invalid_argument("prefix validation requires custom R2 on_demand with background recovery");
    }
    if(c.accuracy_kind=="kv_invalidation"){
        const auto depth=c.Effective(c.ablation).fixed_output_depth;
        if(target!=CliTarget::Cuda||c.mode!=DeviceMode::Accuracy||c.experiment!="custom"||!c.token_exit_file.empty()||!depth||depth>=4)
            throw std::invalid_argument("kv_invalidation requires custom CUDA accuracy with fixed source depth 1..3");
    }
    if(c.accuracy_kind=="joint_projection"||c.throughput_path=="wide"){
        const auto p=c.Effective(c.ablation);
        if(target!=CliTarget::Cuda||c.capacity!=512||c.experiment!="custom"||p.fixed_output_depth!=2||
           p.adaptive_depth||p.htp_full||p.profile_only||!c.token_exit_file.empty()||c.consumer||
           p.timing_policy!="on_demand"||p.max_gpu_batch<4||!p.span_coalescing||p.max_span_len<32||p.strict_batch!=32)
            throw std::invalid_argument("wide sweep requires CUDA 512, fixed R2, on_demand, span >=32 and strict batch 32");
    }
    if(c.trace!="A"&&c.trace!="B"&&c.trace!="C")throw std::invalid_argument("trace must be A, B or C");
    if(c.load!="Idle"&&c.load!="Steady-FG"&&c.load!="Burst-FG")throw std::invalid_argument("unknown foreground load");
    if(target!=CliTarget::Replay&&!c.help){
        if(target==CliTarget::Cuda&&c.mode==DeviceMode::Agent&&!batch_option)c.prefill_batch=128;
        if(batch_option&&c.mode!=DeviceMode::Agent&&c.mode!=DeviceMode::Throughput)throw std::invalid_argument("prefill-batch requires agent or throughput");
        if(c.mode==DeviceMode::Throughput){
            if(target!=CliTarget::Cuda||c.throughput_path.empty()||c.capacity!=512||!batch_option)
                throw std::invalid_argument("CUDA throughput requires explicit path, capacity 512 and prefill-batch");
            if(c.throughput_path=="recovery"){
                const auto p=c.Effective(c.ablation);
                if(!c.consumer||!c.consumer->lookahead||c.consumer->lookahead->max_paired_rows!=3||
                   p.timing_policy!="demand_aware"||p.max_gpu_batch<4||!p.span_coalescing||p.max_span_len<3||
                   !p.hetero_repair||p.affinity_mode=="gpu_only"||p.fixed_output_depth!=2||p.adaptive_depth||
                   !c.token_exit_file.empty()||c.prefill_batch!=128)
                    throw std::invalid_argument("recovery benchmark needs R2, demand_aware, primary recovery and a three-row consumer");
            }else if(c.throughput_path=="loop-suite"||c.throughput_path=="wide"){
                const auto p=c.Effective(c.ablation);
                if(c.experiment!="custom"||p.adaptive_depth||p.htp_full||p.fixed_output_depth!=2||
                   p.timing_policy!="on_demand"||!c.token_exit_file.empty()||c.prefill_batch!=128)
                    throw std::invalid_argument("loop-suite requires custom fixed R2, on_demand, prefill-batch 128");
            }else if(c.throughput_path=="joint"){
                if(c.token_exit_file.empty())throw std::invalid_argument("joint requires a token policy");
            }else if(!c.Effective(c.ablation).htp_full||!c.token_exit_file.empty())throw std::invalid_argument("throughput control requires B0");
        }else if(!c.throughput_path.empty())throw std::invalid_argument("throughput-path requires throughput");
        if(!c.token_exit_file.empty()&&(c.experiment!="custom"||(c.mode!=DeviceMode::Unit&&c.mode!=DeviceMode::ToolWait&&c.mode!=DeviceMode::Generate&&c.mode!=DeviceMode::Accuracy&&c.mode!=DeviceMode::Agent&&c.mode!=DeviceMode::Throughput)))
            throw std::invalid_argument("token-exit-config requires custom unit/toolwait/generate/accuracy/agent mode");
        if(agent_option&&c.mode!=DeviceMode::Agent)throw std::invalid_argument("agent controls require agent mode");
        if(c.agent_handoff&&!c.reuse_prefix)throw std::invalid_argument("agent handoff requires prefix reuse");
        if(c.agent_trials&&!c.foreground_socket.empty())throw std::invalid_argument("dedicated CUDA trials cannot use a mobile foreground probe");
        if(c.mode==DeviceMode::Agent&&c.tool_window_ms>=0)throw std::invalid_argument("agent measures actual tool duration");
        if(c.e1_recovery_lane!="primary"&&c.mode!=DeviceMode::Equivalence)throw std::invalid_argument("e1-recovery-lane requires e1_equiv mode");
        if(c.accuracy_kind!="completion"&&c.mode!=DeviceMode::Accuracy)throw std::invalid_argument("accuracy-kind requires accuracy mode");
        if(!c.tool_result_file.empty()&&c.mode!=DeviceMode::Generate)throw std::invalid_argument("tool-result-file requires generate mode");
        if(c.tool_call_tokens&&(c.mode!=DeviceMode::Generate||c.tool_result_file.empty()||c.tool_call_tokens>=c.capacity))
            throw std::invalid_argument("tool-call-tokens requires generate, supplied tool result and room for context");
        if(c.mode==DeviceMode::Accuracy&&c.dataset_file.empty())throw std::invalid_argument("accuracy requires --dataset-file");
        if(!c.dataset_file.empty()&&c.mode!=DeviceMode::Accuracy)throw std::invalid_argument("dataset-file requires accuracy mode");
        if(target==CliTarget::Cuda&&c.mode==DeviceMode::WeightAudit)throw std::invalid_argument("Android weight-sharing audit is unavailable on CUDA");
        if(c.capacity%32)throw std::invalid_argument("device capacity must be a multiple of 32");
        if(c.model.empty())throw std::invalid_argument("--model required");
        if(c.mode!=DeviceMode::WeightAudit&&c.mode!=DeviceMode::Accuracy&&c.prompt_file.empty())throw std::invalid_argument("--prompt-file required");
        if(c.mode==DeviceMode::QoS&&c.foreground_socket.empty())throw std::invalid_argument("e4_qos requires --foreground-socket");
        if(!c.htp_baseline.empty()&&(c.mode==DeviceMode::Baseline||c.mode==DeviceMode::Equivalence||
            c.mode==DeviceMode::WeightAudit||c.model!="ouro-q4.gguf"))
            throw std::invalid_argument("HTP reference requires packaged Android runtime mode and ouro-q4.gguf");
        if(c.mode==DeviceMode::Baseline&&(!c.Effective(c.ablation).htp_full||c.warmup_tokens+c.measure_tokens>c.capacity))throw std::invalid_argument("baseline requires B0/R4 and warmup+measure <=capacity");
    }
    return c;
}
std::string CliHelp(CliTarget t) {
    std::ostringstream o;
    o<<(t==CliTarget::Replay?"heteroloop_replay [--matrix] [--trace A|B|C] [--load Idle|Steady-FG|Burst-FG]":"heteroloop_android_cli --model GGUF --prompt-file FILE --mode unit|e1_equiv|e4_qos|e52_toolwait|e6_matrix|weight_audit|generate|baseline|accuracy [--max-new-tokens 32] [--tool-result-file FILE] [--foreground-socket PATH] [--capacity 2048] [--cl-cache .cl_cache] [--probe-timeout-ms 1000]");
    o<<" [--experiment ablation|custom] [--profile FILE] [--config FILE] [--ablation B0..B5] [--output JSONL] [--tool-window-ms N] [--warmup-tokens 2] [--measure-tokens 8] [--baseline-order reference_first|runtime_first]\nPrecedence: defaults < B arm < JSON files < CLI; B-arm feature flags and deployment safety bounds cannot be overridden. B0 requires R4; matrix fixes B1..B5 at R2. Custom mode has no B label.\n";
    if(t!=CliTarget::Replay)o<<"  accuracy: --dataset-file JSONL [--max-examples 128] [--accuracy-kind completion|repaired_prefix|progressive_prefix|recovery_contract]\n  token adaptive execution: --experiment custom --token-exit-config FILE (optional guarded chunks)\n  generate: --tool-result-file FILE [--tool-call-tokens N]\n  e1_equiv: --e1-recovery-lane primary|secondary\n";
    if(t!=CliTarget::Replay)o<<"  --mode agent --prompt-file TURNS.json [--prefix-reuse 1|0] [--agent-handoff 1|0] [--tool-cache 1|0] [--max-new-tokens N per action] [--prefill-batch N]\n";
    if(t==CliTarget::Cuda)o<<"  --accuracy-kind decode_profile --decode-control full|reuse|guard2|fixed2|quiet|native|staged4|generic|direct|resident\n";
    if(t==CliTarget::Cuda)o<<"  --agent-trials N  dedicated GPU benchmark with one warmup and 1..20 measured conversations\n";
    if(t!=CliTarget::Replay)o<<"  --experiment custom --consumer-config FILE (agent, generate, unit, e52_toolwait, accuracy completion/repaired_prefix)\n";
    if(t==CliTarget::Cuda)o<<"  --mode throughput --throughput-path native|runtime|staged|joint|serial|continuous|loop-suite|recovery|wide --capacity 512 --prefill-batch N\n"
        <<"  --consumer-config FILE --joint-projection grouped|native --joint-rows 1..31 (CUDA lookahead)\n"
        <<"  --mode accuracy --accuracy-kind joint_projection --dataset-file JSONL (fixed R2 width sweep)\n";
    if(t==CliTarget::Android)o<<"  --htp-baseline FILE (uncontended graph references matched to demo_build.json)\n";
    if(t==CliTarget::Cuda)o<<"  CUDA: --cuda-device 0 --cuda-vram-floor-mib 512 (both lanes use this physical GPU)\n"
        <<"  Isolated CUDA probe: --mode accuracy --accuracy-kind kv_invalidation --experiment custom --fixed-output-depth 1|2|3\n";
    const auto schema=PolicyConfig{}.ToJson();
    for(const auto & e:schema.object()){auto k=e.first;std::replace(k.begin(),k.end(),'_','-');o<<"  --"<<k<<" (V1 default "<<e.second.Dump()<<")\n";}
    auto result=o.str();
    if(t==CliTarget::Cuda){
        const auto pos=result.find("heteroloop_android_cli");if(pos!=std::string::npos)result.replace(pos,22,"heteroloop_cuda_cli");
        for(const std::string option:{" [--cl-cache .cl_cache]","|weight_audit"}){const auto at=result.find(option);if(at!=std::string::npos)result.erase(at,option.size());}
    }
    return result;
}
}
