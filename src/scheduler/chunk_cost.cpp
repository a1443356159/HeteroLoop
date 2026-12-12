#include "scheduler/coordinator.h"
#include "scheduler/kv_recovery_planner.h"
#include <algorithm>
#include <cmath>

namespace heteroloop {
void ChunkForecast::Validate() const {
    const auto probability=[](double v){return std::isfinite(v)&&v>=0&&v<=1;};
    if(!probability(future_demand_probability)||!std::isfinite(predicted_tool_window_ms)||
       predicted_tool_window_ms<0||predicted_tool_window_ms>1000000||
       (exit_risk&&!std::all_of(exit_risk->begin(),exit_risk->end(),probability)))
        throw std::invalid_argument("invalid chunk forecast");
}

ChunkEstimate Coordinator::EstimateChunk(const Snapshot & s,const ChunkContext & x) const {
    x.forecast.Validate();
    if(s.length>=kContextLimit||x.resume_depth.size()!=s.length||
       !std::isfinite(x.optional_delay_ms)||x.optional_delay_ms<0||
       !std::isfinite(x.secondary_delay_ms)||x.secondary_delay_ms<0)
        throw std::invalid_argument("invalid chunk context");

    // Price one boundary token against a single future Strict read. A longer
    // horizon requires a predictor of stage length and within-chunk escalation.
    ChunkEstimate result;
    result.forecast=x.forecast;
    const auto & resources=x.resources;
    result.inflation=std::isfinite(resources.rho_htp)?std::max(1.0,resources.rho_htp):1.0;
    const unsigned length=s.length+1;
    const double round=profile_.HtpRound(length)*result.inflation;
    const auto & layout=profile_.layout();const auto max=layout.loops;
    if(!(s.layout==layout)||std::any_of(s.exact_prefix.begin(),s.exact_prefix.end(),[&](unsigned n){return n>s.length;})||
       (layout.segmented()&&(s.modules.size()<s.length||s.full_output_prefix>s.exact_prefix[max-1])))
        throw std::invalid_argument("chunk layout mismatch");
    const auto prelude=profile_.FixedBlock(length,false)*result.inflation;
    const auto coda=profile_.FixedBlock(length,true)*result.inflation;
    const unsigned limit=policy_.span_coalescing&&!layout.segmented()?policy_.max_span_len:1;
    const auto closure=s.length?KvRecoveryPlanner::Plan(s,{{s.length-1,max}},limit):KvRecoveryPlan{};
    result.closure_rounds=closure.closure_missing;
    const bool missing_output=layout.segmented()&&std::any_of(s.modules.begin(),s.modules.begin()+s.length,
        [](const ModuleVersion & v){return !v.output;});

    const char * unavailable=nullptr;
    if(!policy_.debt_aware_router)unavailable="debt_disabled";
    else if(!x.forecast.future_demand_probability)unavailable="no_future_demand";
    else if(x.stage!=AgentStage::TOOL_CALL||!x.forecast.predicted_tool_window_ms)unavailable="no_predicted_wait";
    // A mixed target is not guaranteed to advance a future Strict frontier.
    else if(x.sparse_selection)unavailable="unverified_sparse_overlap";
    else if(resources.allowance&&(!resources.allowance->rounds||!resources.allowance->service_ms))unavailable="consumer_budget";
    else if(!flags_.hetero_repair||policy_.timing_policy=="on_demand")unavailable="no_prescheduling";
    else if(resources.qos>=QoS::RED)unavailable="pressure_stop";
    else if(!resources.probe_known&&resources.qos==QoS::GREEN)unavailable="no_resource_sample";
    else if(x.recovery_busy)unavailable="outstanding_recovery";
    else if(x.optional_delay_ms>=x.forecast.predicted_tool_window_ms)unavailable="cooldown";
    else result.budget_ms=x.forecast.predicted_tool_window_ms-x.optional_delay_ms;

    for(unsigned d=1;d<=max;++d){
        auto & cost=result.costs[d-1];
        const auto measured=profile_.GetProfile("htp_T"+std::to_string(d)+(length<=512?"_L512":"_L2048"));
        cost.depth_profiled=measured.has_value();
        cost.decode_ms=measured?*measured*result.inflation:d*round+prelude+coda;
        if(x.forecast.exit_risk)cost.risk_ms=policy_.risk_lambda*x.forecast.exit_risk->at(d-1);

        // Split the native closure at the candidate's required historical
        // depth. A missing checkpoint replays from zero, including ready KV.
        const auto required=(missing_output||(x.full_history_on_gap&&s.exact_prefix[d-1]<s.length))?max:
            layout.last()&&d<max?1u:d;
        // A strict read also needs its own coda history. Core-only jobs cannot
        // earn overlap credit for that work, even at the maximum loop count.
        const auto history_coda=(s.length-s.full_output_prefix)*coda;
        if(required==max)cost.mandatory_ms+=history_coda;
        else cost.future_ms+=history_coda;
        if(d<max)cost.future_ms+=coda;
        // A full core without its terminal hidden state needs replay for
        // coda reconstruction. It is absent from the missing-core closure.
        if(layout.segmented())for(unsigned p=s.full_output_prefix;p<s.exact_prefix[max-1];++p){
            if(x.resume_depth[p]==max)continue;
            cost.replay_rounds+=max;
            if(required==max){cost.mandatory_rounds+=max;cost.mandatory_ms+=prelude;}
            else{cost.future_rounds+=max;cost.future_ms+=prelude;}
        }
        unsigned replay_inputs=0;
        auto free=x.free_checkpoints;
        std::vector<RecoveryJob> future;
        const auto append=[&](unsigned position,unsigned ready,unsigned resume){
            if(ready==max)return;
            cost.future_rounds+=max-resume;
            if(!resume)++replay_inputs;
            cost.replay_rounds+=ready-resume;
            if(!future.empty()&&future.back().end==position&&future.back().current_depth==resume&&
               future.back().end-future.back().begin<limit){
                ++future.back().end;
            }else{
                RecoveryJob job;
                job.begin=position;job.end=position+1;job.current_depth=resume;job.target_depth=max;
                future.push_back(job);
            }
        };
        for(const auto & span:closure.spans)for(unsigned p=span.begin;p<span.end;++p){
            unsigned ready=span.ready_depth,resume=x.resume_depth[p];
            if(layout.last()&&p>s.exact_prefix[max-1])resume=0;
            if(resume>ready)resume=0;
            if(ready<required){
                if(!resume)cost.mandatory_ms+=prelude;
                cost.mandatory_rounds+=required-resume;
                cost.replay_rounds+=ready-resume;
                if(resume)++free;
                ready=required;resume=0;
                if(ready<max&&free){--free;resume=ready;}
            }
            append(p,ready,resume);
        }
        // Upgrading any earlier shared slot also invalidates the new token's
        // checkpoint, even if the pool had room when this token was decoded.
        const bool overwritten=layout.last()&&required<max&&s.exact_prefix[max-1]<s.length;
        append(s.length,d,free&&!overwritten?d:0);
        cost.mandatory_ms+=cost.mandatory_rounds*round;

        // Unscheduled work uses the synchronous native catch-up cost. Replace
        // it batch by batch only while a legal speculative window remains.
        unsigned remaining=cost.future_rounds;
        auto ctx=resources;
        ctx.context_length=length;ctx.strict=true;ctx.calibrated_strict=false;
        ctx.tool_wait=true;ctx.htp_busy=false;ctx.deep_demand=true;
        ctx.need=RecoveryNeed::ToolDeadline;ctx.remaining_window_ms=result.budget_ms;
        if(remaining)cost.window_reason=unavailable?unavailable:"available";
        double secondary_delay=x.secondary_delay_ms-x.optional_delay_ms;
        for(auto & job:future){
            while(job.begin<job.end&&ctx.remaining_window_ms>0){
                if(!policy_.TimingReady(job.begin,length,true,false,true)){
                    cost.window_reason="timing_policy";ctx.remaining_window_ms=0;break;
                }
                ctx.resumable_tokens=job.current_depth?job.end-job.begin:0;
                ctx.secondary_available=resources.secondary_available&&secondary_delay<=0;
                const auto plan=PlanRecovery(job,ctx);
                cost.window_reason=plan.reason;
                if(plan.action!=Affinity::GPU_BACKFILL&&plan.action!=Affinity::HTP_REPAIR){
                    // A known secondary cooldown can expire inside the window.
                    // Waiting consumes the budget but hides no compute.
                    if(resources.secondary_available&&secondary_delay>0&&ctx.remaining_window_ms>secondary_delay){
                        ctx.remaining_window_ms-=secondary_delay;
                        secondary_delay=0;
                        continue;
                    }
                    ctx.remaining_window_ms=0;break;
                }
                if(plan.action==Affinity::GPU_BACKFILL){
                    ++cost.secondary_batches;
                    if(ctx.qos==QoS::YELLOW&&flags_.resource_admission)secondary_delay=policy_.yellow_batch_gap_ms;
                }else ++cost.primary_batches;
                if(ctx.allowance)ctx.allowance->Reserve(plan.batch*(max-job.current_depth),plan.predicted_ms);
                remaining-=plan.batch*(max-job.current_depth);
                if(!job.current_depth)replay_inputs-=plan.batch;
                job.begin+=plan.batch;
                cost.future_ms+=plan.predicted_ms;
                cost.masked_ms+=std::min(ctx.remaining_window_ms,plan.predicted_ms);
                const double gap=ctx.qos==QoS::YELLOW&&!ctx.probe_known?policy_.yellow_batch_gap_ms:0;
                ctx.remaining_window_ms=std::max(0.0,ctx.remaining_window_ms-plan.predicted_ms-gap);
                secondary_delay-=plan.predicted_ms+gap;
            }
            if(ctx.remaining_window_ms<=0)break;
        }
        cost.future_ms+=remaining*round+replay_inputs*prelude;
        if(policy_.debt_aware_router)
            cost.expected_stall_ms=x.forecast.future_demand_probability*std::max(0.0,cost.future_ms-cost.masked_ms);
        cost.score_ms=cost.decode_ms+cost.mandatory_ms+cost.risk_ms+cost.expected_stall_ms;
        if(!std::isfinite(cost.score_ms))throw std::invalid_argument("nonfinite chunk cost");
    }
    return result;
}
} // namespace heteroloop
