#include "runtime/replay.h"
#include "runtime/adreno_worker.h"
#include "runtime/session.h"
#include "backends/mock/mock_backend.h"
#include <algorithm>

namespace heteroloop {
Json ReplaySummary::ToJson() const {return Json::Object{
    {"trace",trace},{"load",load},{"ablation",int(ablation)},{"tokens",int(tokens)},
    {"repair_token_rounds",int(repairs)},{"waste_token_rounds",int(waste)},
    {"gpu_batches",int(gpu_batches)},{"htp_batches",int(htp_batches)},
    {"barrier_misses",int(barrier_misses)},{"completion_ms",completion_ms},{"tool_resume_stall_ms",resume_stall_ms},
    {"debt_spans",int(debt_spans)},{"peak_debt_token_rounds",int(peak_debt)},{"final_debt_token_rounds",int(final_debt)},
    {"graph_builds",int(graph_builds)},{"graph_cache_hits",int(graph_hits)},
    {"dmabuf_transfers",int(dmabuf_transfers)},{"staging_transfers",int(staging_transfers)},
    {"final_commit_seq",double(final_seq)},{"strict_pass",strict_pass},{"native_strict_pass",native_strict_pass},{"effective_read_mode",effective_read_mode},{"simulation",true}};}

ReplaySummary RunReplay(const Profile & profile,const std::string & trace,unsigned b,const std::string & load,TelemetryEmitter * log,double override_window,std::optional<FeatureFlags> override_flags,std::optional<PolicyConfig> override_policy) {
    if((trace!="A"&&trace!="B"&&trace!="C")||(load!="Idle"&&load!="Steady-FG"&&load!="Burst-FG"))throw std::invalid_argument("trace/load name");
    auto policy=override_policy.value_or(PolicyConfig::Ablation(b));
    if(override_flags)policy.SetFlags(*override_flags);
    policy.Validate();const auto flags=policy.Flags();Coordinator coordinator(profile,policy);
    KvManager kv(64);HiddenStatePool pool(64*4096,4096);
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    HtpOwner htp(std::make_unique<MockHTPBackend>(profile,hp),kv);
    AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(profile,gp),htp,pool,8,policy);
    InferenceSession session(htp,kv,policy);
    ReplaySummary sum;sum.trace=trace;sum.load=load;sum.ablation=b;double now=0;
    ReadContract simulated_read;simulated_read.low_risk_calibrated=true;
    const auto read_mode=coordinator.barrier.Effective(simulated_read).mode;
    sum.effective_read_mode=read_mode==ReadMode::STRICT_RECOVERY?"strict":read_mode==ReadMode::BOUNDED_APPROX?"bounded":"best_available";
    auto event=[&](const std::string & name,Json::Object fields={}){if(log){fields["trace"]=trace;fields["load"]=load;fields["ablation"]=int(b);log->Emit(name,now,std::move(fields));}};
    event("request_start");event("policy_config",policy.ToJson().object());
    event("feature_flags",{{"adaptive_depth",flags.adaptive_depth},{"demand_admission",flags.demand_admission},{"resource_admission",flags.resource_admission},{"hetero_repair",flags.hetero_repair},{"htp_full",flags.htp_full},{"profile_only",flags.profile_only}});
    if(flags.profile_only){sum.strict_pass=true;sum.native_strict_pass=true;event("summary",sum.ToJson().object());return sum;}
    const bool deep=trace!="A";const unsigned count=trace=="A"?32:16;
    std::vector<std::vector<float>> hidden(count);std::vector<unsigned> depths(count,4);
    std::vector<KvResumeBoundary> boundaries(count);
    unsigned gpu_rounds=0;double next_gpu=0;uint64_t last_registered=0;
    auto pressure=[&](unsigned pos){
        ResourceSample sample;sample.now_ms=now;
        if(load=="Steady-FG")sample.foreground_active=true;
        if(load=="Burst-FG"&&pos%16>=4&&pos%16<12)sample.scroll_p95_ms=25;
        const auto q=coordinator.qos.Update(sample);event("qos_sample",{{"tier",int(q)}});return q;
    };
    auto repair=[&](unsigned pos,bool native,unsigned batch,double overlapped=0)->double {
        GraphRequest r;r.id=10000+sum.repairs;r.begin=pos;r.end=pos+batch;r.r_begin=depths[pos];
        r.recovery=true;r.skip_tok_embd=true;r.skip_lm_head=true;r.device_generation=htp.generation();
        const auto snap=kv.AcquireSnapshot();bool checkpoint=true;
        for(unsigned p=pos;p<pos+batch;++p)checkpoint=checkpoint&&depths[p]==r.r_begin&&strict_slot(snap.slots[p][r.r_begin-1])&&
            boundaries[p].prefix_epoch==snap.prefix_epoch&&boundaries[p].version==snap.slots[p][r.r_begin-1].version;
        if(!checkpoint) {
            r.r_begin=0;r.recovery=false;r.skip_tok_embd=false;r.skip_lm_head=false;
            for(unsigned p=pos;p<pos+batch;++p)r.tokens.push_back(int32_t(100+p));
        }else for(unsigned p=pos;p<pos+batch;++p)r.hidden.insert(r.hidden.end(),hidden[p].begin(),hidden[p].end());
        ConfigureGraph(r,policy);r.allow_b8=policy.allow_b8;r.idle_evidence=load=="Idle";
        r=r.recovery?kv.PrepareRecovery(std::move(r),{boundaries.begin()+pos,boundaries.begin()+pos+batch}):kv.Prepare(std::move(r));
        StagedResult staged;CommitStatus status;
        event("job_dispatch",{{"position",int(pos)},{"batch",int(batch)},{"device",native?"HTP":"GPU"},{"resume_depth",int(r.r_begin)}});
        if(native){staged=htp.Submit(r).get();status=htp.Commit(staged).get();++sum.htp_batches;}
        else {
            auto lease=pool.Reserve(r.snapshot.prefix_epoch);if(!lease)throw std::runtime_error("replay hidden capacity");
            pool.Write(*lease,r.hidden);gpu.SetQoS(coordinator.qos.tier(),load=="Idle",coordinator.qos.evidence_known());
            auto result=gpu.Submit(r,*lease).get();staged=std::move(result.staged);status=result.commit;++sum.gpu_batches;
            gpu_rounds+=batch*(4-r.r_begin);
        }
        if(status!=CommitStatus::Committed)throw std::runtime_error("replay commit conflict");
        sum.repairs+=batch*(4-r.r_begin);now+=std::max(0.0,staged.elapsed_ms-overlapped);
        event("job_commit",{{"position",int(pos)},{"batch",int(batch)},{"device",native?"HTP":"GPU"},{"elapsed_ms",staged.elapsed_ms},{"commit_seq",double(kv.published_seq())}});
        return staged.elapsed_ms;
    };
    auto effective_pass=[&](unsigned end,unsigned round,bool calibrated){
        ReadContract c;c.end=end;c.round=round;c.low_risk_calibrated=calibrated;c.allow_cross_backend=policy.allow_calibrated_gpu_strict;
        return coordinator.barrier.Check(kv.AcquireSnapshot(),c).action==BarrierAction::Pass;
    };
    auto native_catchup=[&](unsigned end,unsigned round){
        for(unsigned p=0;p<end;++p)if(!strict_slot(kv.AcquireSnapshot().slots[p][round-1]))repair(p,true,1);
    };
    auto optional_work=[&](unsigned length,bool wait){
        if(!flags.hetero_repair)return;
        coordinator.debt.SetDemand(policy.timing_policy!="demand_aware"||!flags.demand_admission||deep);
        const auto snap=kv.AcquireSnapshot();auto job=coordinator.debt.Next(snap.exact_prefix[3],now);if(!job)return;
        const bool predicted=policy.timing_policy=="demand_aware"?false:deep;
        if(!policy.TimingReady(job->begin,length,wait,false,predicted))return;
        const auto q=pressure(length-1);
        if(now<next_gpu||!coordinator.EpochDue(now,policy.timing_policy=="immediate"))return;
        AdmissionContext ctx;ctx.qos=q;ctx.htp_busy=true;ctx.idle=load=="Idle";ctx.context_length=length;
        ctx.probe_known=coordinator.qos.evidence_known();
        ctx.allow_b8=policy.allow_b8;ctx.deep_demand=policy.timing_policy!="demand_aware"||deep;ctx.now_ms=now;
        const auto plan=coordinator.PlanRecovery(*job,ctx);
        event("admission",{{"action",int(plan.action)},{"batch",int(plan.batch)}});
        if(plan.action!=Affinity::GPU_BACKFILL&&plan.action!=Affinity::HTP_REPAIR)return;
        const auto end=std::min(job->end,job->begin+plan.batch);
        coordinator.debt.Transition(job->id,plan.action==Affinity::GPU_BACKFILL?DebtState::DISPATCHED_GPU:DebtState::DISPATCHED_HTP);
        repair(job->begin,plan.action==Affinity::HTP_REPAIR,end-job->begin);
        const auto published=kv.AcquireSnapshot();bool exact=true;
        for(unsigned p=job->begin;p<end;++p)exact=exact&&strict_slot(published.slots[p][3]);
        coordinator.debt.Advance(job->id,end,exact);
        if(flags.resource_admission&&q==QoS::YELLOW){next_gpu=now+policy.yellow_batch_gap_ms;now=next_gpu;event("batch_cooldown",{{"duration_ms",policy.yellow_batch_gap_ms}});}
    };
    for(unsigned p=0;p<count;++p) {
        // Pressure evolves even while the timing policy keeps all debt dormant.
        const auto current_qos=pressure(p);
        unsigned d=flags.htp_full?4:2;
        if(policy.fixed_output_depth&&!flags.htp_full)d=policy.fixed_output_depth;
        if(flags.adaptive_depth&&!flags.htp_full){RouterInput input;input.qos=current_qos;input.position=p;input.stage=deep?AgentStage::TOOL_CALL:AgentStage::FINAL_RESPONSE;input.features.observed_position=p;input.features.valid=true;input.features.calibrated_low_risk=true;input.overlap=1;input.future_demand_probability=deep?1:0;d=coordinator.PlanStep(input).target_out_depth;}
        depths[p]=d;
        if(!effective_pass(p,d,true))native_catchup(p,d);
        const auto output=session.AdvanceStep({"replay",1,p},int32_t(100+p),d,ReadMode::STRICT_RECOVERY,true);
        if(output.status!=StepStatus::Produced)throw std::runtime_error("replay decode blocked");
        now+=output.result.elapsed_ms;hidden[p]=output.result.hidden;boundaries[p]={p,d,output.commit_seq,1};++sum.tokens;
        event("token_served",{{"position",int(p)},{"depth",int(d)}});
        if(d<4) {
            const auto registered=coordinator.debt.Register(p,d,4,1,ReadMode::BEST_AVAILABLE,now,now+1000);
            // Count spans at registration, independent of later batch splits.
            if(registered!=last_registered)++sum.debt_spans;
            last_registered=registered;
            htp.Control([p,d](KvManager & s){for(unsigned q=d+1;q<=4;++q)s.Materialize(p,p+1,q);}).get();
            sum.peak_debt=std::max(sum.peak_debt,coordinator.debt.pending_rounds());optional_work(p+1,false);
        }
    }
    if(deep) {
        const double window=override_window>=0?override_window:(trace=="B"?400:0);
        const double tool_return=now+window,predicted_return=now+1000;unsigned in_flight=count;double overlap=0;
        event("tool_start",{{"predicted_window_ms",1000},{"actual_window_ms",window}});
        const bool prefill=policy.timing_policy=="demand_aware"&&flags.demand_admission;
        if(prefill&&!flags.htp_full) {
            coordinator.debt.SetDemand(true);coordinator.debt.RequireStrict();
            // Only the simulator knows when the tool will actually return.
            // Retry at control epochs while waiting for a stable recovery.
            while(now<tool_return&&pressure(count-1)>=QoS::RED)
                now=std::min(tool_return,now+policy.epoch_ms);
            for(unsigned p=0;p<count;++p) {
                if(strict_slot(kv.AcquireSnapshot().slots[p][3]))continue;
                if(now>=tool_return)break;
                const auto snap=kv.AcquireSnapshot();
                const auto & boundary=snap.slots[p][depths[p]-1];
                const bool resume=strict_slot(boundary)&&boundaries[p].version==boundary.version&&boundaries[p].prefix_epoch==snap.prefix_epoch;
                RecoveryJob job;job.begin=p;job.end=p+1;job.current_depth=depths[p];job.target_depth=kRounds;
                AdmissionContext ctx;ctx.qos=pressure(count-1);ctx.strict=true;ctx.tool_wait=true;ctx.context_length=count;
                ctx.probe_known=coordinator.qos.evidence_known();ctx.resumable_tokens=resume?1u:0u;
                ctx.need=RecoveryNeed::ToolDeadline;ctx.remaining_window_ms=std::max(0.0,predicted_return-now);
                const auto plan=coordinator.PlanRecovery(job,ctx);
                event("admission",{{"action",int(plan.action)},{"batch",int(plan.batch)},{"reason",plan.reason}});
                if(plan.action!=Affinity::HTP_REPAIR)break;
                const double cost=plan.predicted_ms;
                // Actual return belongs to the simulator, never to the causal router.
                if(now+cost>tool_return){in_flight=p;overlap=tool_return-now;break;}
                repair(p,true,1);
            }
        }
        now=std::max(now,tool_return);event("tool_return");const double resume_begin=now;
        if(in_flight<count)repair(in_flight,true,1,overlap);
        if(!effective_pass(count,4,true)){
            ++sum.barrier_misses;event("barrier_block");
            ReadContract c;c.end=count;c.low_risk_calibrated=true;
            const auto mode=coordinator.barrier.Effective(c).mode;
            const double wait=mode==ReadMode::BOUNDED_APPROX?policy.bounded_escalation_ms:policy.strict_escalation_ms;
            now+=wait;event("barrier_escalation",{{"blocked_ms",wait}});native_catchup(count,4);
        }
        sum.strict_pass=effective_pass(count,4,true);if(!sum.strict_pass)throw std::runtime_error("replay barrier failed");
        auto out=session.AdvanceStep({"replay",1,count},999,4,ReadMode::STRICT_RECOVERY,true);
        if(out.status!=StepStatus::Produced)throw std::runtime_error("resume failed");
        now+=out.result.elapsed_ms;++sum.tokens;sum.resume_stall_ms=now-resume_begin;
        event("barrier_release");event("token_served",{{"position",int(count)},{"depth",4}});sum.waste=gpu_rounds;
    }else {sum.waste=sum.repairs;sum.strict_pass=true;coordinator.debt.SetDemand(false);}
    const auto final=kv.AcquireSnapshot();
    sum.native_strict_pass=!deep||final.exact_prefix[3]>=count;
    for(unsigned p=0;p<count;++p)for(unsigned q=depths[p]+1;q<=4;++q)if(!strict_slot(final.slots[p][q-1]))++sum.final_debt;
    sum.graph_builds=hp->graph_builds+gp->graph_builds;sum.graph_hits=hp->graph_hits+gp->graph_hits;
    sum.dmabuf_transfers=gp->dmabuf_transfers;sum.staging_transfers=gp->staging_transfers;
    sum.completion_ms=now;sum.final_seq=kv.published_seq();event("request_end");event("summary",sum.ToJson().object());return sum;
}
} // namespace heteroloop
