#include "experiments/cuda_throughput.h"
#include "experiments/accuracy.h"
#include "runtime/r2_pipeline.h"
#include "platform/android/probes.h"
#include "platform/cuda/device_factory.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace heteroloop {
namespace {
using Tokens=std::vector<int32_t>;
constexpr unsigned prompt=128,steps=32;
constexpr const char * names[]={"native","full","shallow","serial","delayed4","paired","pack2","pack3"};
constexpr LoopSchedule schedules[]={LoopSchedule::Full,LoopSchedule::Full,LoopSchedule::Shallow,
    LoopSchedule::Serial,LoopSchedule::Delayed4,LoopSchedule::Paired,LoopSchedule::Pack2,LoopSchedule::Pack3};
static_assert(std::size(names)==kLoopArms&&std::size(schedules)==kLoopArms);
Json::Array histogram(const LoopTiming & t){
    Json::Array counts;for(unsigned i=0;i<=kMaxJointRepairs;++i)counts.emplace_back(int(t.widths[i]));return counts;
}
struct Run {
    Tokens inputs,outputs;
    std::vector<std::vector<float>> scores;
    std::vector<uint16_t> kv;
    std::vector<float> probe;
    double prefill=0,wall=0,drain=0;
    Json::Array gaps;
    LoopTiming timing;
    unsigned commits=0,pending=0;
};
Json::Array ids(const Tokens & t){
    Json::Array a;for(auto i:t)a.emplace_back(int(i));return a;
}
int32_t top(const StagedResult & x){
    return int32_t(std::max_element(x.logits.begin(),x.logits.end())-x.logits.begin());
}
double kl_r4_r2(const std::vector<float> & p,const std::vector<float> & q){
    if(p.empty()||p.size()!=q.size())throw std::runtime_error("logit shape");
    auto log_z=[](const std::vector<float> & v){
        double peak=*std::max_element(v.begin(),v.end()),sum=0;
        for(float x:v)sum+=std::exp(x-peak);
        return peak+std::log(sum);
    };
    const double a=log_z(p),b=log_z(q);
    double kl=0;
    for(size_t i=0;i<p.size();++i)kl+=std::exp(p[i]-a)*((p[i]-a)-(q[i]-b));
    return kl;
}
struct Difference {
    uint64_t count=0,changed=0;
    double max_abs=0;
    template<class T> void Add(const std::vector<T> & a,const std::vector<T> & b){
        if(a.empty()||a.size()!=b.size())throw std::runtime_error("incomplete comparison");
        count+=a.size();
        for(size_t i=0;i<a.size();++i){
            auto fp=[](T v){
                if constexpr(sizeof(T)==2)return double(ggml_fp16_to_fp32(v));
                else return double(v);
            };
            if(!std::isfinite(fp(a[i]))||!std::isfinite(fp(b[i])))throw std::runtime_error("nonfinite comparison");
            changed+=std::memcmp(&a[i],&b[i],sizeof(T))!=0;
            max_abs=std::max(max_abs,std::abs(fp(a[i])-fp(b[i])));
        }
    }
    Json Summary()const{
        return Json::Object{{"values",double(count)},{"changed",double(changed)},{"max_abs",max_abs}};
    }
};
}

void RunCudaLoopSuite(const CliConfig & c,const Tokens & input,TelemetryEmitter & out,const NativeStep & native){
    const auto host=ReadSystemMemory();
    if(!host.mem_known)throw std::runtime_error("no host memory observation");
    const auto policy=c.Effective(c.ablation);
    if(policy.max_gpu_batch<4)throw std::invalid_argument("loop-suite requires max_gpu_batch >= 4");
    auto mem=std::make_shared<PhysicalMemoryLedger>(host.mem_available,host.mem_available,uint64_t(policy.mem_floor_mib)*MiB);
    // All arms share a bounded staging and untimed reference budget. No
    // secondary instance is initialized. Diagnostic vectors live on the host.
    const auto charge=mem->Reserve("loop.comparison",PhysicalMemoryLedger::KVBytes(c.capacity)+384*MiB);
    if(!charge)throw std::runtime_error("loop comparison memory");
    struct Release{PhysicalMemoryLedger & mem;MemoryLease l;~Release(){mem.Release(l,true);}} release{*mem,*charge};
    CudaOptions opts;opts.model=c.model;opts.capacity=c.capacity;opts.device=c.cuda_device;
    opts.vram_floor_bytes=uint64_t(c.cuda_vram_floor_mib)*MiB;opts.policy=policy;opts.telemetry=&out;
    auto pair=CudaDeviceFactory(opts,mem).CreatePair();
    KvManager kv(c.capacity,4096,mem,64,ReferenceDomain::CUDA,{},true);
    HtpOwner owner(std::move(pair.htp),kv);
    const Tokens seed(input.begin(),input.begin()+prompt);
    const Tokens fixed(input.begin()+prompt,input.begin()+prompt+steps);
    auto run=[&](unsigned arm,bool ar,const Tokens & history,unsigned count){
        Run v;v.inputs.reserve(steps);v.outputs.reserve(steps);v.scores.reserve(steps);v.gaps.reserve(steps);
        owner.Control([&](KvManager & store){store.RetainPrompt(seed,false);}).get();
        R2Pipeline pipe(kv,owner,policy,schedules[arm]);
        const auto start=MonotonicMs();
        int32_t current=arm?top(pipe.Prefill(seed)):native(seed,0).token;
        v.prefill=MonotonicMs()-start;
        const auto before=kv.published_seq();
        double last=MonotonicMs();const auto begin=last;
        for(unsigned i=0;i<count;++i){
            const auto token=ar?current:history.at(i);
            v.inputs.push_back(token);
            if(arm){
                auto x=pipe.Advance(token,count-i);
                current=top(x);
                v.scores.push_back(std::move(x.logits));
            }else{
                auto sample=native({token},prompt+i);
                current=sample.token;
                v.timing.backend_ms+=sample.backend_ms;
                v.timing.workspace_ms+=sample.admission_ms;
            }
            v.outputs.push_back(current);
            const auto now=MonotonicMs();v.gaps.emplace_back(now-last);last=now;
        }
        v.pending=pipe.pending();
        if(arm)pipe.Drain();
        const auto done=MonotonicMs();
        v.drain=done-last;v.wall=done-begin;
        if(arm)v.timing=pipe.timing();
        v.commits=unsigned(kv.published_seq()-before);
        if(!arm){v.timing.graphs=count;return v;}
        const auto state=kv.AcquireSnapshot();
        const unsigned deep=arm==2?prompt:state.length;
        if(pipe.pending()||kv.Stats().pending||state.length!=prompt+count||
           state.exact_prefix[0]!=state.length||state.exact_prefix[1]!=state.length||
           state.exact_prefix[2]!=deep||state.exact_prefix[3]!=deep)
            throw std::runtime_error("unexpected strict frontier");
        if(arm==2)return v;
        // Compare all newly computed rows, including R1/2. Common R4
        // prefill is outside this count. A fresh probe is never committed.
        v.kv.reserve(size_t(count)*4*24*4096);
        owner.Control([&](KvManager & store){
            for(unsigned pos=prompt;pos<prompt+count;++pos)for(unsigned q=1;q<=4;++q){
                const auto row=store.ReadSlice(pos,q);
                v.kv.insert(v.kv.end(),row.begin(),row.end());
            }
        }).get();
        v.probe=pipe.Probe(input.at(prompt+count));
        if(kv.published_seq()!=state.commit_seq||kv.Stats().pending)throw std::runtime_error("probe published");
        return v;
    };
    bool verified=true;
    for(bool ar:{false,true})for(unsigned t=0;t<=kLoopArms;++t){
        // Balanced cyclic orders after warmup. Never compare a divergent
        // R4 generation to repaired KV from the shallow model's trajectory.
        std::array<Run,kLoopArms> runs;
        for(unsigned j=0;j<kLoopArms;++j){
            const unsigned arm=(t+j)%kLoopArms;
            auto & v=runs[arm];v=run(arm,ar,fixed,steps);
            const auto & m=v.timing;
            out.Emit("loop_trial",MonotonicMs(),{{"path",names[arm]},{"ar",ar},{"trial",int(t)},{"warmup",!t},
                {"order",int(j)},{"inputs",ids(v.inputs)},{"outputs",ids(v.outputs)},{"steps",int(steps)},
                {"prefill_ms",v.prefill},{"wall_ms",v.wall},{"pending_at_last_output",int(v.pending)},
                {"drain_ms",v.drain},{"tps",1000*steps/v.wall},{"output_gaps_ms",std::move(v.gaps)},
                {"graphs",int(m.graphs)},{"pairs",int(m.paired)},{"repair_batches",int(m.repair_batches)},
                {"width_counts",histogram(m)},{"peak_pending",int(m.peak_pending)},
                {"repaired",int(m.repair_tokens)},{"commits",int(v.commits)},{"graph_ms",m.graph_ms},
                {"backend_ms",m.backend_ms},{"workspace_ms",m.workspace_ms},{"readback_ms",m.readback_ms}});
        }
        if(runs[0].outputs!=runs[1].outputs||runs[0].inputs!=runs[1].inputs)
            throw std::runtime_error("llama_decode and Full R4 token streams differ");
        for(unsigned a=3;a<kLoopArms;++a){
            const auto & r=runs[a];
            const auto & shallow=runs[2];
            if(r.inputs!=shallow.inputs)throw std::runtime_error("mixed AR input diverged");
            Difference logits;
            for(unsigned i=0;i<steps;++i)logits.Add(shallow.scores.at(i),r.scores.at(i));
            if(!r.kv.size()||!r.probe.size())throw std::runtime_error("no KV comparison");
            if(r.outputs!=shallow.outputs)verified=false;
            out.Emit("loop_output_check",MonotonicMs(),{{"path",names[a]},{"trial",int(t)},{"ar",ar},
                {"same_top1",r.outputs==shallow.outputs},{"r2_logits",logits.Summary()}});
            if(logits.changed)verified=false;
        }
        Run forced;
        if(ar)forced=run(1,false,runs[2].inputs,steps);
        const auto & ref=ar?forced:runs[1];
        unsigned matches=0;double kl=0;
        for(unsigned i=0;i<steps;++i){
            matches+=runs[2].outputs[i]==ref.outputs[i];
            kl+=kl_r4_r2(ref.scores[i],runs[2].scores[i]);
        }
        out.Emit("loop_depth_gap",MonotonicMs(),{{"trial",int(t)},{"ar",ar},{"r4_top1",ids(ref.outputs)},
            {"same_history",ids(ref.inputs)},{"matching_top1",int(matches)},{"mean_kl_r4_r2",kl/steps}});
        for(unsigned a=3;a<kLoopArms;++a){
            const auto & r=runs[a];
            if(ref.inputs!=r.inputs)throw std::runtime_error("unpaired reference");
            Difference words,probe;words.Add(ref.kv,r.kv);probe.Add(ref.probe,r.probe);
            const bool exact=!words.changed&&!probe.changed;
            out.Emit("loop_kv_check",MonotonicMs(),{{"path",names[a]},{"trial",int(t)},{"ar",ar},
                {"kv_fp16",words.Summary()},{"probe_fp32",probe.Summary()},{"bitwise_equal",exact},
                {"probe_input",int(input.at(prompt+steps))},{"reference_input_ids",ids(ref.inputs)}});
            if(!exact)verified=false;
        }
    }
    // Position 160 and its predecessor have different 32-row attention
    // extents. Exercise that pair and a non-power-of-two remaining queue.
    constexpr unsigned tail=35;
    const Tokens extra(input.begin()+prompt,input.begin()+prompt+tail);
    const auto ref=run(1,false,extra,tail),shallow=run(2,false,extra,tail);
    for(unsigned arm=4;arm<kLoopArms;++arm){
        const auto v=run(arm,false,extra,tail);
        Difference words,probe,logits;
        words.Add(ref.kv,v.kv);probe.Add(ref.probe,v.probe);
        for(unsigned i=0;i<tail;++i)logits.Add(shallow.scores[i],v.scores[i]);
        if(words.changed||probe.changed||logits.changed||v.outputs!=shallow.outputs)verified=false;
        out.Emit("loop_boundary",MonotonicMs(),{{"steps",int(tail)},{"path",names[arm]},
            {"pending_at_last_output",int(v.pending)},{"graphs",int(v.timing.graphs)},
            {"width_counts",histogram(v.timing)},
            {"kv_fp16",words.Summary()},{"probe_fp32",probe.Summary()},{"r2_logits",logits.Summary()}});
    }
    out.Emit("loop_summary",MonotonicMs(),{{"paired_verified",verified},{"simulated",false},
        {"ledger_peak_bytes",double(mem->peak())},{"pending",int(kv.Stats().pending)}});
    if(!verified)throw std::runtime_error("paired equivalence failed");
}
// Compare numerical modes at identical positions. Never compare KV across
// independently generated trajectories, or count repeated timings as labels.
void RunCudaWideSuite(const CliConfig & c,const std::vector<WideExample> & examples,TelemetryEmitter & out,bool timed){
    const auto host=ReadSystemMemory();
    if(!host.mem_known||examples.empty())throw std::runtime_error("wide test setup");
    const auto policy=c.Effective(c.ablation);
    auto mem=std::make_shared<PhysicalMemoryLedger>(host.mem_available,host.mem_available,uint64_t(policy.mem_floor_mib)*MiB);
    const auto charge=mem->Reserve("wide.comparison",PhysicalMemoryLedger::KVBytes(c.capacity)+384*MiB);
    if(!charge)throw std::runtime_error("wide comparison memory");
    struct Release{PhysicalMemoryLedger & mem;MemoryLease l;~Release(){mem.Release(l,true);}} release{*mem,*charge};
    CudaOptions opts;opts.model=c.model;opts.capacity=c.capacity;opts.device=c.cuda_device;
    opts.vram_floor_bytes=uint64_t(c.cuda_vram_floor_mib)*MiB;opts.policy=policy;opts.telemetry=&out;
    auto pair=CudaDeviceFactory(opts,mem).CreatePair();
    KvManager kv(c.capacity,4096,mem,64,ReferenceDomain::CUDA,{},true);
    HtpOwner owner(std::move(pair.htp),kv);
    struct Arm {unsigned width;JointProjection mode;};
    std::vector<Arm> arms;
    for(unsigned b:{0u,1u,2u,3u,4u,7u,8u,15u,16u,31u}){
        arms.push_back({b,JointProjection::Grouped});
        if(b>3)arms.push_back({b,JointProjection::Native});
    }
    auto run=[&](const WideExample & ex,Arm arm,bool ar,bool full=false){
        Run v;
        const auto n=unsigned(ex.inputs.size()),prefix=unsigned(ex.prefix.size());
        if(!prefix||prefix>128||n<32||n>64||ex.targets.size()!=n||prefix+n>=c.capacity)
            throw std::runtime_error("invalid wide input");
        owner.Control([&](KvManager & store){store.RetainPrompt(ex.prefix,false);}).get();
        R2Pipeline pipe(kv,owner,policy,full?LoopSchedule::Full:LoopSchedule::Wide,arm.width,arm.mode);
        const auto start=MonotonicMs();
        auto current=top(pipe.Prefill(ex.prefix));
        v.prefill=MonotonicMs()-start;
        const auto seq=kv.published_seq();
        v.inputs.reserve(n);v.outputs.reserve(n);v.scores.reserve(n);v.gaps.reserve(n);
        const auto begin=MonotonicMs();auto last=begin;
        for(unsigned i=0;i<n;++i){
            const auto token=ar?current:ex.inputs[i];
            auto x=pipe.Advance(token);
            if(x.logits.size()!=49152)throw std::runtime_error("wide logits shape");
            current=top(x);
            v.inputs.push_back(token);v.outputs.push_back(current);v.scores.push_back(std::move(x.logits));
            const double now=MonotonicMs();v.gaps.emplace_back(now-last);last=now;
        }
        v.pending=pipe.pending();pipe.Drain();
        const auto done=MonotonicMs();v.drain=done-last;v.wall=done-begin;v.timing=pipe.timing();
        const auto s=kv.AcquireSnapshot();
        const unsigned pairs=arm.width?(n-1)/arm.width:0;
        if(s.length!=prefix+n||pipe.pending()||kv.Stats().pending||v.timing.paired!=pairs||
           (arm.width&&v.timing.widths.at(arm.width)!=pairs)||v.timing.repair_tokens!=(full?0u:n)||
           v.pending!=(full?0u:n-pairs*arm.width)||s.commit_seq!=seq+n+v.timing.repair_batches||
           !std::all_of(s.exact_prefix.begin(),s.exact_prefix.end(),[&](auto end){return end==s.length;}))
            throw std::runtime_error("wide queue, commit or frontier mismatch");
        if(ar)return v;
        v.kv.reserve(size_t(n)*kRounds*24*4096);
        owner.Control([&](KvManager & store){
            for(unsigned p=prefix;p<prefix+n;++p)for(unsigned q=1;q<=kRounds;++q){
                const auto row=store.ReadSlice(p,q);v.kv.insert(v.kv.end(),row.begin(),row.end());
            }
        }).get();
        v.probe=pipe.Probe(ex.targets.back());
        if(kv.published_seq()!=s.commit_seq||kv.Stats().pending||v.probe.size()!=49152)
            throw std::runtime_error("wide probe publication or shape");
        return v;
    };
    auto exits=[](const std::vector<float> & scores){
        double peak=-INFINITY,next=-INFINITY;
        for(double x:scores){
            if(x>peak){next=peak;peak=x;}else if(x>next)next=x;
        }
        double z=0,weighted=0;
        for(double x:scores){const double p=std::exp(x-peak);z+=p;weighted+=p*(peak-x);}
        return std::log(z)+weighted/z<=3.0&&peak-next>=0.15;
    };
    std::vector<AccuracyMetrics> totals(arms.size());
    AccuracyMetrics depth;
    for(const auto & ex:examples){
        const auto full=run(ex,{0,JointProjection::Compact},false,true);
        const auto shallow=run(ex,arms.front(),false);
        const auto n=unsigned(ex.targets.size());
        out.Emit("wide_history",MonotonicMs(),{{"id",ex.id},{"prefix",ids(ex.prefix)},{"inputs",ids(ex.inputs)},
            {"targets",ids(ex.targets)},{"r2_top1",ids(shallow.outputs)},{"r4_top1",ids(full.outputs)}});
        for(unsigned i=0;i<n;++i)depth.Add(full.scores[i],shallow.scores[i],ex.targets[i]);
        for(size_t j=0;j<arms.size();++j){
            const auto arm=arms[j];
            Run candidate;if(j)candidate=run(ex,arm,false);
            const auto & v=j?candidate:shallow;
            if(v.inputs!=full.inputs||v.inputs!=shallow.inputs)throw std::runtime_error("wide history diverged");
            Difference words,probe,logits;
            words.Add(full.kv,v.kv);probe.Add(full.probe,v.probe);
            AccuracyMetrics local;
            Json::Array changes,flips;
            for(unsigned i=0;i<n;++i){
                logits.Add(shallow.scores[i],v.scores[i]);
                local.Add(shallow.scores[i],v.scores[i],ex.targets[i]);
                totals[j].Add(shallow.scores[i],v.scores[i],ex.targets[i]);
                if(v.outputs[i]!=shallow.outputs[i])changes.emplace_back(int(i));
                if(exits(shallow.scores[i])!=exits(v.scores[i]))flips.emplace_back(int(i));
            }
            const bool identical=!words.changed&&!probe.changed&&!logits.changed;
            out.Emit("wide_check",MonotonicMs(),{{"id",ex.id},{"projection",JointName(arm.mode)},{"rows",int(arm.width)},
                {"pairs",int(v.timing.paired)},{"pending",int(v.pending)},{"kv_fp16",words.Summary()},
                {"probe_fp32",probe.Summary()},{"probe_top1_equal",std::max_element(v.probe.begin(),v.probe.end())-v.probe.begin()==
                    std::max_element(full.probe.begin(),full.probe.end())-full.probe.begin()},
                {"r2_logits",logits.Summary()},{"scores",local.Summary()},{"top1",ids(v.outputs)},
                {"top1_changes",std::move(changes)},{"guard_changes",std::move(flips)},{"bitwise_equal",identical}});
            if(!identical&&arm.mode!=JointProjection::Native)
                throw std::runtime_error("grouped projection drift");
        }
    }
    for(size_t j=0;j<arms.size();++j)
        out.Emit("wide_scores",MonotonicMs(),{{"projection",JointName(arms[j].mode)},{"rows",int(arms[j].width)},
            {"vs_r2",totals[j].Summary()}});
    out.Emit("wide_depth",MonotonicMs(),{{"r2_vs_r4",depth.Summary()},{"examples",int(examples.size())},
        {"guard_max_entropy",3.0},{"guard_min_margin",0.15},{"task_accuracy_claimed",false}});
    if(timed){
        for(unsigned t=0;t<=kWideTrials;++t)for(size_t j=0;j<arms.size();++j){
            const auto arm=arms[(j+5*t)%arms.size()];
            auto v=run(examples.front(),arm,true);
            out.Emit("wide_trial",MonotonicMs(),{{"projection",JointName(arm.mode)},{"rows",int(arm.width)},
                {"trial",int(t)},{"order",int(j)},{"warmup",!t},{"inputs",ids(v.inputs)},{"outputs",ids(v.outputs)},
                {"pairs",int(v.timing.paired)},{"pending",int(v.pending)},{"repaired",int(v.timing.repair_tokens)},
                {"wall_ms",v.wall},{"drain_ms",v.drain},{"prefill_ms",v.prefill},{"gaps_ms",std::move(v.gaps)},
                {"graph_ms",v.timing.graph_ms},{"readback_ms",v.timing.readback_ms}});
        }
    }
}

// End-to-end greedy runtime control. Include the projection, consumer,
// ledger, commits, telemetry and actual Strict catch-up in wall time.
// An untimed forced R4 replay follows precisely the R2 output trajectory.
void RunCudaRecoverySuite(const CliConfig & c,const Profile & profile,const Tokens & input,TelemetryEmitter & out){
    const auto host=ReadSystemMemory();
    if(!host.mem_known)throw std::runtime_error("no host memory observation");
    auto mem=std::make_shared<PhysicalMemoryLedger>(host.mem_available,host.mem_available,
        uint64_t(c.Effective(c.ablation).mem_floor_mib)*MiB);
    const auto charge=mem->Reserve("runtime.comparison",128*MiB);
    if(!charge)throw std::runtime_error("runtime comparison memory");
    struct Release{PhysicalMemoryLedger & mem;MemoryLease l;~Release(){mem.Release(l,true);}} release{*mem,*charge};
    const Tokens seed(input.begin(),input.begin()+prompt);
    Run control;
    // A single model stays warm per arm. 0 is demand-only, 4 is the untimed reference.
    for(unsigned cap:{0u,4u,1u,2u,3u}){
        const bool full=cap==4;
        RuntimeConfig cfg;cfg.capacity=c.capacity;cfg.words_per_layer=4096;cfg.physical_memory=mem;
        cfg.capture_device_snapshots=cfg.reuse_snapshot_rows=true;cfg.telemetry=&out;
        cfg.policy=c.Effective(c.ablation);
        if(full)cfg.policy.fixed_output_depth=4;
        else{
            cfg.consumer=c.consumer;
            if(cap)cfg.consumer->lookahead->max_paired_rows=cap;
            else cfg.policy.timing_policy="on_demand";
        }
        CudaOptions opts;opts.model=c.model;opts.capacity=c.capacity;opts.device=c.cuda_device;
        opts.vram_floor_bytes=uint64_t(c.cuda_vram_floor_mib)*MiB;opts.policy=cfg.policy;opts.telemetry=&out;
        auto pair=CudaDeviceFactory(opts,mem).CreatePair();
        HeteroLoopRuntime rt(profile,std::move(pair.htp),std::move(pair.gpu),cfg);
        RecoveryWork before;
        for(unsigned trial=0;trial<=(full?0:kRecoveryTrials);++trial){
            Run v;v.scores.reserve(steps);v.inputs.reserve(steps);v.outputs.reserve(steps);
            rt.AlignPrompt("live",seed,false);
            auto stage=[&](AgentStage phase,AgentEventKind kind,unsigned revision){
                AgentEvent e{"live","",trial+1,revision,uint64_t(MonotonicMs()*1000),phase,kind};
                if(rt.SubmitAgentEvent(e)!=EventDisposition::Accepted)throw std::runtime_error("live stage");
            };
            stage(AgentStage::PLANNING,AgentEventKind::StartRequest,1);
            const auto start=MonotonicMs();
            auto prefill=rt.Prefill(seed);
            v.prefill=MonotonicMs()-start;
            if(prefill.status!=StepStatus::Produced)throw std::runtime_error("live prefill failed");
            int32_t token=prefill.next_token;
            stage(AgentStage::FINAL_RESPONSE,AgentEventKind::StageChanged,2);
            const auto begin=MonotonicMs();auto last=begin;
            for(unsigned i=0;i<steps;++i){
                if(full)token=control.inputs.at(i);
                v.inputs.push_back(token);
                rt.Tick(last,true);
                RouterInput router;router.future_demand_probability=1;router.steps_to_strict=steps-i;
                auto x=rt.AdvanceStep(token,router);
                if(x.status!=StepStatus::Produced||x.result.request.r_end!=(full?4u:2u))throw std::runtime_error("live decode failed");
                token=x.next_token;v.outputs.push_back(token);v.scores.push_back(std::move(x.result.logits));
                const auto now=MonotonicMs();v.gaps.emplace_back(now-last);last=now;
            }
            const auto snapshot=rt.snapshot();
            ReadContract read;read.end=snapshot.length;read.round=4;read.prefix_epoch=snapshot.prefix_epoch;
            v.pending=read.end-snapshot.exact_prefix[3];
            if(rt.EnsureRead(read,cfg.policy.strict_escalation_ms).action!=BarrierAction::Pass)
                throw std::runtime_error("live recovery drain failed");
            const auto done=MonotonicMs();v.wall=done-begin;v.drain=done-last;
            const auto work=rt.FinishMeasurements();
            const auto background=work.background_primary-before.background_primary;
            const auto strict=work.catchup-before.catchup;
            if(read.end!=prompt+steps||rt.snapshot().exact_prefix[3]!=read.end||rt.pending_debt()||
               work.discarded_repair||work.foreground!=work.committed_foreground||work.replay||work.background_secondary||
               background+strict!=(full?0u:steps*2)||work.optional_reserved!=work.background_primary)
                throw std::runtime_error("live recovery accounting");
            before=work;
            auto probe=rt.ProbeReference(input.at(prompt+steps));
            if(probe.status!=BackendStatus::OK||probe.request.SnapshotSize()!=size_t(read.end)*4)
                throw std::runtime_error("incomplete live probe");
            v.probe=std::move(probe.logits);v.kv.reserve(size_t(steps)*4*24*4096);
            for(size_t i=size_t(prompt)*4;i<probe.request.SnapshotSize();++i){
                const auto & row=probe.request.SnapshotAt(i);
                if(row.position!=i/4||row.round!=i%4+1)throw std::runtime_error("live KV order");
                v.kv.insert(v.kv.end(),row.data.begin(),row.data.end());
            }
            const bool first=!cap&&!trial;
            const auto & ref=first?v:control;
            Difference words,logits,deep;
            words.Add(ref.kv,v.kv);deep.Add(ref.probe,v.probe);
            if(!full)for(unsigned i=0;i<steps;++i)logits.Add(ref.scores.at(i),v.scores.at(i));
            if(words.changed||deep.changed||logits.changed||ref.inputs!=v.inputs||(!full&&ref.outputs!=v.outputs))
                throw std::runtime_error("live recovery differs from control");
            out.Emit("live_recovery",MonotonicMs(),{{"cap",int(cap)},{"reference",full},{"trial",int(trial)},
                {"steps",int(steps)},{"prefill_ms",v.prefill},{"wall_ms",v.wall},{"drain_ms",v.drain},
                {"output_gaps_ms",std::move(v.gaps)},{"pending_at_last_output",int(v.pending)},
                {"background",int(background)},{"catchup",int(strict)},{"inputs",ids(v.inputs)},{"outputs",ids(v.outputs)},
                {"kv_fp16",words.Summary()},{"probe_fp32",deep.Summary()},{"r2_logits",logits.Summary()}});
            if(first)control=std::move(v);
        }
    }
}
} // namespace heteroloop
