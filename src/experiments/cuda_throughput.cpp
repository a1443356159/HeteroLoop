#include "experiments/cuda_throughput.h"
#include "platform/cuda/device_factory.h"
#include "platform/android/probes.h"
#include "ggml-cuda.h"
#include "llama-heteroloop.h"
#include <algorithm>
#include <cmath>
#include <memory>

namespace heteroloop {
namespace {
constexpr unsigned prompt_size=128,decode_size=32,trials=4;
using Tokens=std::vector<int32_t>;
struct ProfileTimes {
    double graph=0,backend=0,queue=0,import=0,readback=0,workspace=0;
    double prepare=0,publish=0,first=0;
    unsigned batches=0;
    void Add(const StagedResult & x){
        ++batches;graph+=x.graph_compute_ms;backend+=x.backend_wall_ms;queue+=x.queue_wait_ms;
        import+=x.import_ms;readback+=x.readback_ms;workspace+=x.workspace_ms;
        prepare+=x.prepare_ms;publish+=x.publish_ms;
    }
};
void Report(TelemetryEmitter & out,const CliConfig & c,unsigned t,const char * phase,unsigned count,
            double wall,const ProfileTimes & m,const Tokens & selected,Json::Object fields={}){
    Json::Array ids;for(int32_t id:selected)ids.emplace_back(id);
    fields.insert({{"path",c.throughput_path},{"phase",phase},{"trial",int(t)},{"warmup",t==0},
        {"tokens",int(count)},{"wall_ms",wall},{"tokens_per_second",1000*count/wall},
        {"batch_limit",int(c.prefill_batch)},{"logical_batches",int(m.batches)},{"top1",std::move(ids)},
        {"prepare_ms",m.prepare},{"publish_ms",m.publish},{"first_batch_ms",m.first},
        {"fixed_history",true},{"capacity",int(c.capacity)},{"graph_ms",m.graph},{"backend_ms",m.backend},
        {"queue_ms",m.queue},{"import_ms",m.import},{"readback_ms",m.readback},{"workspace_ms",m.workspace}});
    out.Emit("throughput_phase",MonotonicMs(),std::move(fields));
}
class Native {
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model_{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx_{nullptr,llama_free};
    ggml_backend_dev_t device_;
    const CliConfig & c_;
    TelemetryEmitter & out_;
    const uint64_t host_floor_;
    llama_batch batch_{};
    int vocab_=0;
    void Admit(){
        size_t free=0,total=0;
        ggml_backend_dev_memory(device_,&free,&total);
        const auto host=ReadAvailableMemory();
        const bool allowed=host.mem_known&&host.mem_available>=host_floor_&&free>=uint64_t(c_.cuda_vram_floor_mib)*MiB;
        out_.Emit("cuda_admission",MonotonicMs(),{{"allowed",allowed},{"role","llama_context"},
            {"vram_free_bytes",double(free)},{"host_available_bytes",double(host.mem_available)}});
        if(!allowed)throw std::runtime_error("native CUDA memory admission");
    }
public:
    Native(const CliConfig & c,unsigned slots,TelemetryEmitter & out):c_(c),out_(out),
        host_floor_(uint64_t(c.Effective(c.ablation).mem_floor_mib)*MiB){
        auto reg=ggml_backend_cuda_reg();
        if(!reg||c.cuda_device>=ggml_backend_reg_dev_count(reg))throw std::runtime_error("native CUDA device");
        device_=ggml_backend_reg_dev_get(reg,c.cuda_device);Admit();
        auto p=llama_model_default_params();ggml_backend_dev_t devices[]={device_,nullptr};
        p.devices=devices;p.n_gpu_layers=999;p.check_tensors=true;p.load_mode=LLAMA_LOAD_MODE_NONE;
        const llama_model_tensor_buft_override overrides[]={{".*",ggml_backend_dev_buffer_type(device_)},{nullptr,nullptr}};
        p.tensor_buft_overrides=overrides;
        model_.reset(llama_model_load_from_file(c.model.c_str(),p));
        llama_hl_geometry geometry;
        if(!model_||!llama_hl_model_geometry(*model_,geometry))throw std::runtime_error("native Ouro weight geometry");
        vocab_=llama_vocab_n_tokens(llama_model_get_vocab(model_.get()));
        auto cp=llama_context_default_params();
        cp.n_ctx=c.capacity;cp.n_seq_max=slots;cp.kv_unified=true;cp.n_batch=cp.n_ubatch=128;
        cp.type_k=cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads=cp.n_threads_batch=4;
        Admit();ctx_.reset(llama_init_from_model(model_.get(),cp));
        if(!ctx_||!llama_get_memory(ctx_.get())||vocab_<=0||llama_n_ctx(ctx_.get())!=c.capacity)
            throw std::runtime_error("native context init");
        out_.Emit("native_context",MonotonicMs(),{{"sequences",int(slots)},{"kv_unified",true},
            {"n_ctx",int(llama_n_ctx(ctx_.get()))},{"batch",128},{"fp16_kv",true},{"flash_attention_requested",true},
            {"engine","llama_decode"},{"logical_layers",int(geometry.logical_layers)}});
        batch_=llama_batch_init(128,0,1);
    }
    ~Native(){llama_batch_free(batch_);}
    void Clear(){llama_memory_clear(llama_get_memory(ctx_.get()),false);}
    void Remove(unsigned slot){
        if(!llama_memory_seq_rm(llama_get_memory(ctx_.get()),slot,-1,-1))throw std::runtime_error("native slot eviction");
    }
    void Append(int32_t token,unsigned pos,unsigned slot,bool output){
        if(batch_.n_tokens>=128)throw std::logic_error("native batch overflow");
        const auto i=batch_.n_tokens++;
        batch_.token[i]=token;batch_.pos[i]=int(pos);batch_.n_seq_id[i]=1;batch_.seq_id[i][0]=int(slot);
        batch_.logits[i]=int8_t(output);
    }
    Tokens Run(ProfileTimes & m){
        const auto before=MonotonicMs();Admit();const auto start=MonotonicMs();
        m.workspace+=start-before;
        if(llama_decode(ctx_.get(),batch_)!=0)throw std::runtime_error("llama_decode failed");
        llama_synchronize(ctx_.get());m.backend+=MonotonicMs()-start;
        Tokens predictions;
        for(int i=0;i<batch_.n_tokens;++i)if(batch_.logits[i]){
            const float * values=llama_get_logits_ith(ctx_.get(),i);
            if(!values||!std::all_of(values,values+vocab_,[](float x){return std::isfinite(x);}))
                throw std::runtime_error("native logits unavailable");
            predictions.push_back(int32_t(std::max_element(values,values+vocab_)-values));
        }
        batch_.n_tokens=0;++m.batches;return predictions;
    }
};
void NativeSingle(const CliConfig & c,const Tokens & input,TelemetryEmitter & out){
    Native model(c,1,out);
    for(unsigned t=0;t<trials;++t){
        model.Clear();
        for(bool prefill:{true,false}){
            ProfileTimes m;Tokens predictions;
            const unsigned count=prefill?prompt_size:decode_size;
            const double start=MonotonicMs();
            for(unsigned i=0;i<count;){
                const auto n=std::min(count-i,prefill?c.prefill_batch:1u);
                for(unsigned j=0;j<n;++j){
                    const unsigned pos=(prefill?0:prompt_size)+i+j;
                    model.Append(input.at(pos),pos,0,j+1==n);
                }
                const auto result=model.Run(m);predictions.push_back(result.at(0));i+=n;
                if(i==n)m.first=MonotonicMs()-start;
            }
            Report(out,c,t,prefill?"prefill":"decode",count,MonotonicMs()-start,m,predictions);
        }
    }
}
// The same four independent histories are replayed in both controls. A
// released slot immediately takes a queued request, even if another sequence
// still has decode work. All positions are sequence-local.
void NativeSlots(const CliConfig & c,const Tokens & input,TelemetryEmitter & out){
    struct Job {unsigned offset,pp,tg;};
    const std::array<Job,4> jobs={{{0,40,8},{40,64,24},{80,48,20},{104,56,12}}};
    const unsigned limit=c.throughput_path=="serial"?1:2;
    Native model(c,2,out);
    for(unsigned trial=0;trial<trials;++trial){
        struct Slot {unsigned job=4,pos=0;};
        std::array<Slot,2> slots{};
        std::array<Tokens,4> outputs;
        unsigned next=0,done=0,mixed=0,refills=0,paired=0,pp=0,tg=0;
        model.Clear();ProfileTimes stats;
        const double start=MonotonicMs();
        while(done<jobs.size()){
            std::vector<unsigned> order;
            bool has_prompt=false,has_decode=false;
            for(unsigned s=0;s<limit;++s){
                auto & slot=slots[s];
                if(slot.job==jobs.size()&&next<jobs.size()){
                    if(next>=limit&&done<next)++refills;
                    slot={next++,0};
                }
                if(slot.job==jobs.size())continue;
                const auto & job=jobs.at(slot.job);
                const auto n=slot.pos==0?job.pp:1u;
                if(slot.pos==0){has_prompt=true;pp+=n;}else{has_decode=true;++tg;}
                for(unsigned k=0;k<n;++k){
                    model.Append(input.at(job.offset+slot.pos),slot.pos,s,k+1==n);++slot.pos;
                }
                order.push_back(s);
            }
            mixed+=has_prompt&&has_decode;paired+=order.size()>1;
            auto result=model.Run(stats);
            if(stats.batches==1)stats.first=MonotonicMs()-start;
            if(result.size()!=order.size())throw std::runtime_error("native result routing");
            for(size_t i=0;i<order.size();++i){
                auto & slot=slots[order[i]];const auto & job=jobs.at(slot.job);
                outputs.at(slot.job).push_back(result[i]);
                if(slot.pos==job.pp+job.tg){model.Remove(order[i]);slot={};++done;}
            }
        }
        const double wall=MonotonicMs()-start;
        Tokens selected;for(const auto & row:outputs)selected.insert(selected.end(),row.begin(),row.end());
        Report(out,c,trial,"mixed",pp+tg,wall,stats,selected,{{"prefilled",int(pp)},{"decoded",int(tg)},
            {"requests",int(done)},{"refills",int(refills)},{"mixed_steps",int(mixed)},{"multi_sequence_steps",int(paired)}});
    }
}
void Runtime(const CliConfig & c,const Profile & profile,const Tokens & input,TelemetryEmitter & out){
    const auto policy=c.Effective(c.ablation);
    const auto host=ReadSystemMemory();if(!host.mem_known)throw std::runtime_error("throughput host memory");
    auto memory=std::make_shared<PhysicalMemoryLedger>(host.mem_available,host.mem_available,uint64_t(policy.mem_floor_mib)*MiB);
    CudaOptions opts;opts.model=c.model;opts.capacity=c.capacity;opts.device=c.cuda_device;
    opts.native_storage=c.throughput_path!="staged";
    opts.vram_floor_bytes=uint64_t(c.cuda_vram_floor_mib)*MiB;opts.policy=policy;opts.telemetry=&out;
    auto pair=CudaDeviceFactory(opts,memory).CreatePair();
    RuntimeConfig cfg;cfg.capacity=c.capacity;cfg.words_per_layer=4096;cfg.physical_memory=memory;
    cfg.policy=policy;cfg.capture_device_snapshots=cfg.reuse_snapshot_rows=true;cfg.telemetry=&out;
    if(c.throughput_path=="joint"){
        cfg.token_exit=TokenExitPolicy::Load(c.token_exit_file);
        if(!cfg.token_exit.joint_scheduling)throw std::invalid_argument("joint scheduling disabled");
    }
    HeteroLoopRuntime rt(profile,std::move(pair.htp),std::move(pair.gpu),cfg);
    RecoveryWork previous;
    for(unsigned t=0;t<trials;++t){
        rt.AlignPrompt("rate",Tokens(input.begin(),input.begin()+prompt_size),false);
        auto event=[&](AgentStage stage,AgentEventKind kind,unsigned rev){
            AgentEvent e{"rate","",t+1,rev,uint64_t(MonotonicMs()*1000),stage,kind};
            if(rt.SubmitAgentEvent(e)!=EventDisposition::Accepted)throw std::runtime_error("throughput stage");
        };
        event(AgentStage::PLANNING,AgentEventKind::StartRequest,1);
        for(bool prefill:{true,false}){
            if(!prefill)event(AgentStage::FINAL_RESPONSE,AgentEventKind::StageChanged,2);
            ProfileTimes m;Tokens predictions;Json::Array depths;
            const unsigned count=prefill?prompt_size:decode_size;
            const double start=MonotonicMs();
            for(unsigned i=0;i<count;){
                const auto n=prefill?rt.PrefillWidth(count-i,c.prefill_batch):1u;
                RouterInput plan;plan.future_demand_probability=0;
                auto step=prefill?rt.Prefill(Tokens(input.begin()+i,input.begin()+i+n)):rt.AdvanceStep(input.at(prompt_size+i),plan);
                if(step.status!=StepStatus::Produced)throw std::runtime_error("runtime throughput step failed");
                m.Add(step.result);predictions.push_back(step.next_token);depths.emplace_back(int(step.result.request.r_end));
                i+=n;
                if(i==n)m.first=MonotonicMs()-start;
            }
            const auto work=rt.FinishMeasurements();const auto elapsed=MonotonicMs()-start;
            Report(out,c,t,prefill?"prefill":"decode",count,elapsed,m,predictions,
                {{"depths",std::move(depths)},{"foreground_rounds",double(work.foreground-previous.foreground)},
                 {"catchup_rounds",double(work.catchup-previous.catchup)},{"background_rounds",double(work.background_primary+work.background_secondary-previous.background_primary-previous.background_secondary)},
                 {"pending_rounds",int(rt.pending_debt())},{"ledger_peak_bytes",double(memory->peak())}});
            previous=work;
        }
    }
}
}
void RunCudaThroughput(const CliConfig & c,const Profile & profile,const Tokens & input,TelemetryEmitter & out){
    if(input.size()<172)throw std::invalid_argument("throughput requires at least 172 fixed input tokens");
    if((c.throughput_path=="serial"||c.throughput_path=="continuous")&&c.prefill_batch!=128)
        throw std::invalid_argument("native slot suite requires a 128 token budget");
    Json::Array ids;for(unsigned i=0;i<172;++i)ids.emplace_back(int(input[i]));
    out.Emit("throughput_inputs",MonotonicMs(),{{"input_ids",std::move(ids)},{"warmup_passes",1},
        {"measured_passes",c.throughput_path=="loop-suite"?int(kLoopArms):c.throughput_path=="recovery"?int(kRecoveryTrials):
            c.throughput_path=="wide"?int(kWideTrials):3}});
    if(c.throughput_path=="wide"){
        WideExample example{"throughput",Tokens(input.begin(),input.begin()+128),
            Tokens(input.begin()+128,input.begin()+160),Tokens(input.begin()+129,input.begin()+161)};
        RunCudaWideSuite(c,{example},out,true);
    }else if(c.throughput_path=="recovery")RunCudaRecoverySuite(c,profile,input,out);
    else if(c.throughput_path=="loop-suite"){
        Native model(c,1,out);
        RunCudaLoopSuite(c,input,out,[&](const Tokens & tokens,unsigned position){
            if(!position)model.Clear();
            for(unsigned i=0;i<tokens.size();++i)model.Append(tokens[i],position+i,0,i+1==tokens.size());
            ProfileTimes m;
            const auto token=model.Run(m).at(0);
            return NativeSample{token,m.backend,m.workspace};
        });
    }else if(c.throughput_path=="native")NativeSingle(c,input,out);
    else if(c.throughput_path=="continuous"||c.throughput_path=="serial")NativeSlots(c,input,out);
    else Runtime(c,profile,input,out);
}
} // namespace heteroloop
