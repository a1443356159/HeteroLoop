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
    {"final_commit_seq",double(final_seq)},{"strict_pass",strict_pass},{"simulation",true}};}
ReplaySummary RunReplay(const Profile & profile,const std::string & trace,unsigned b,const std::string & load,TelemetryEmitter * log,double override_window,std::optional<FeatureFlags> override_flags) {
    if((trace!="A"&&trace!="B"&&trace!="C")||(load!="Idle"&&load!="Steady-FG"&&load!="Burst-FG"))throw std::invalid_argument("trace/load name");
    const auto flags=override_flags.value_or(FeatureFlags::Ablation(b));Coordinator coordinator(profile,flags);
    KvStore kv(64);HiddenStatePool pool(64*4096,4096);
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    HtpOwner htp(std::make_unique<MockHTPBackend>(profile,hp),kv);
    AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(profile,gp),htp,pool);
    InferenceSession session(htp,kv);
    ReplaySummary sum;sum.trace=trace;sum.load=load;sum.ablation=b;
    double now=0;
    auto event=[&](const std::string & name,Json::Object fields={}){if(log){fields["trace"]=trace;fields["load"]=load;fields["ablation"]=int(b);log->Emit(name,now,std::move(fields));}};
    event("request_start");
    event("feature_flags",{{"adaptive_depth",flags.adaptive_depth},{"demand_admission",flags.demand_admission},{"resource_admission",flags.resource_admission},{"hetero_repair",flags.hetero_repair},{"htp_full",flags.htp_full},{"profile_only",flags.profile_only}});
    if(flags.profile_only){sum.strict_pass=true;if(log)log->Emit("summary",now,sum.ToJson().object());return sum;}
    coordinator.agent.SubmitAgentEvent({"replay","",1,1,0,AgentStage::PLANNING,AgentEventKind::StartRequest});
    const bool deep=trace!="A";const unsigned count=trace=="A"?32:16;
    std::vector<std::vector<float>> hidden(count);
    auto pressure=[&](unsigned pos){return load=="Idle"?QoS::GREEN:load=="Steady-FG"?QoS::YELLOW:(pos%16>=4&&pos%16<12?QoS::RED:QoS::GREEN);};
    auto repair=[&](unsigned pos,bool strict,unsigned batch,double already_overlapped=0)->double {
        GraphRequest r;r.id=10000+sum.repairs;r.begin=pos;r.end=pos+batch;r.r_begin=2;r.r_end=4;r.recovery=true;
        r.skip_tok_embd=true;r.skip_lm_head=true;r.device_generation=htp.generation();
        for(unsigned p=pos;p<pos+batch;++p)r.hidden.insert(r.hidden.end(),hidden[p].begin(),hidden[p].end());
        r=kv.Freeze(std::move(r));StagedResult staged;CommitStatus status;
        if(strict){staged=htp.Submit(r).get();status=htp.Commit(staged).get();++sum.htp_batches;}
        else {
            auto lease=pool.Reserve(r.snapshot.prefix_epoch);if(!lease)throw std::runtime_error("replay hidden capacity");
            pool.Write(*lease,r.hidden);gpu.SetQoS(QoS::GREEN,true);
            auto result=gpu.Submit(r,*lease).get();staged=std::move(result.staged);status=result.commit;++sum.gpu_batches;
        }
        if(status!=CommitStatus::Committed)throw std::runtime_error("replay commit conflict");
        sum.repairs+=batch*2;
        now+=std::max(0.0,staged.elapsed_ms-already_overlapped);
        event("job_commit",{{"position",int(pos)},{"batch",int(batch)},{"device",strict?"HTP":"GPU"},{"elapsed_ms",staged.elapsed_ms},{"commit_seq",double(kv.published_seq())}});
        return staged.elapsed_ms;
    };
    for(unsigned p=0;p<count;++p) {
        unsigned d=flags.htp_full?4:2;
        if(flags.adaptive_depth&&!flags.htp_full){RouterInput input;input.position=p;input.stage=trace=="A"?AgentStage::FINAL_RESPONSE:AgentStage::TOOL_CALL;input.features.observed_position=p;input.features.calibrated_low_risk=true;input.overlap=1;input.future_demand_probability=deep?1:0;d=coordinator.PlanStep(input).target_out_depth;}
        const auto output=session.AdvanceStep({"replay",1,p},int32_t(100+p),d,ReadMode::STRICT_RECOVERY);
        if(output.status!=StepStatus::Produced)throw std::runtime_error("replay decode blocked");
        now+=output.result.elapsed_ms;hidden[p]=output.result.hidden;++sum.tokens;
        event("token_served",{{"position",int(p)},{"depth",int(d)}});
        if(d<4) {
            const auto id=coordinator.debt.Register(p,d,4,1,ReadMode::STRICT_RECOVERY,now,now+1000);
            (void)id;
            htp.Control([p](KvStore & s){s.Materialize(p,p+1,3);s.Materialize(p,p+1,4);}).get();
            coordinator.debt.SetDemand(!flags.demand_admission||deep);
            // Frozen Async-Full baseline performs optional GPU work whenever admitted.
            if(flags.hetero_repair&&!flags.demand_admission) {
                const auto q=pressure(p);
                if(q<QoS::RED) {
                    RecoveryJob j;j.begin=p;j.end=p+1;j.current_depth=2;j.target_depth=4;
                    AdmissionContext ctx;ctx.qos=q;ctx.htp_busy=true;ctx.idle=(load=="Idle");ctx.context_length=std::max(p+1,count);
                    const auto plan=coordinator.PlanRecovery(j,ctx);
                    if(plan.action==Affinity::GPU_BACKFILL)repair(p,false,1);
                    else if(plan.action==Affinity::HTP_REPAIR)repair(p,true,1);
                    if(flags.resource_admission&&q==QoS::YELLOW){now+=10;event("batch_cooldown",{{"duration_ms",10}});}
                }
            }
        }
    }
    if(deep) {
        const double window=override_window>=0?override_window:(trace=="B"?400:0);
        const double wait_begin=now,tool_return=now+window;
        unsigned in_flight_position=count;double in_flight_overlap=0;
        coordinator.agent.SubmitAgentEvent({"replay","tool-1",1,2,uint64_t(now*1000),AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued});
        coordinator.agent.PredictToolWindow(uint64_t((wait_begin+1000)*1000));event("tool_start",{{"predicted_window_ms",1000}});
        // Demand-aware strict pre-backfill consumes the known elapsed wait window, not future router features.
        if(flags.demand_admission&&!flags.htp_full) {
            for(unsigned p=0;p<count;++p) {
                if(strict_slot(kv.AcquireSnapshot().slots[p][3]))continue;
                const double cost=profile.HtpRound(count)*2;
                // Simulator orders completion and tool-return events. Admission sees only the
                // predicted window; an early return may interrupt a submitted, indivisible batch.
                if(now>=tool_return)break;
                if(now+cost>tool_return){in_flight_position=p;in_flight_overlap=tool_return-now;break;}
                repair(p,true,1);
            }
        }
        now=std::max(now,tool_return);
        coordinator.agent.SubmitAgentEvent({"replay","tool-1",1,3,uint64_t(now*1000),AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned});
        coordinator.debt.SetDemand(true);event("tool_return",{{"early",coordinator.agent.early_tool_return()}});
        const double resume_begin=now;
        if(in_flight_position<count)repair(in_flight_position,true,1,in_flight_overlap);
        ReadContract c;c.end=count;c.round=4;c.prefix_epoch=1;
        auto decision=coordinator.barrier.Check(kv.AcquireSnapshot(),c);
        if(decision.action!=BarrierAction::Pass){++sum.barrier_misses;event("barrier_block");}
        for(unsigned p=0;p<count&&!flags.htp_full;++p) {
            if(strict_slot(kv.AcquireSnapshot().slots[p][3]))continue;
            repair(p,true,1);
        }
        sum.strict_pass=coordinator.barrier.Check(kv.AcquireSnapshot(),c).action==BarrierAction::Pass;
        if(!sum.strict_pass)throw std::runtime_error("strict replay failed");
        // Includes the first resumed user-visible token as specified by the timing contract.
        auto out=session.AdvanceStep({"replay",1,count},999,4,ReadMode::STRICT_RECOVERY);
        if(out.status!=StepStatus::Produced)throw std::runtime_error("resume failed");
        now+=out.result.elapsed_ms;++sum.tokens;sum.resume_stall_ms=now-resume_begin;
        event("barrier_release");event("token_served",{{"position",int(count)},{"depth",4}});
        // GPU work cannot serve this strict workload. Report its cost as unused work.
        sum.waste=sum.gpu_batches*2;
    } else {sum.waste=sum.repairs;sum.strict_pass=true;coordinator.debt.SetDemand(false);}
    sum.completion_ms=now;sum.final_seq=kv.published_seq();event("request_end");
    if(log)log->Emit("summary",now,sum.ToJson().object());
    return sum;
}
} // namespace heteroloop
