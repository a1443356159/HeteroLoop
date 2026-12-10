#pragma once
#include "scheduler/router.h"
#include "scheduler/debt.h"
#include "scheduler/barrier.h"
#include "scheduler/qos.h"
#include "runtime/profile.h"
#include "agent/adapter.h"

namespace heteroloop {
struct FeatureFlags {
    bool adaptive_depth=true,demand_admission=true,resource_admission=true,hetero_repair=true,htp_full=false,profile_only=false;
    static FeatureFlags Ablation(unsigned b);
};
enum class Affinity { GPU_BACKFILL, HTP_REPAIR, DEFER_HOLD, DROP_TO_REUSE };
struct Admission {Affinity action=Affinity::DEFER_HOLD;unsigned batch=1;double utility=0;};
struct AdmissionContext {
    QoS qos=QoS::GREEN;bool strict=false,tool_wait=false,deep_demand=true,htp_busy=false,idle=true,allow_b8=false;
    unsigned context_length=512;
    double now_ms=0,remaining_window_ms=0;
};
class Coordinator {
public:
    explicit Coordinator(Profile p,FeatureFlags f={}):profile_(std::move(p)),flags_(f){}
    ExitDecision PlanStep(const RouterInput &);
    Admission PlanRecovery(const RecoveryJob &,const AdmissionContext &) const;
    bool EpochDue(double now_ms,bool event);
    SpanDebtQueue debt;
    AgentRuntimeAdapter agent;
    DemandDrivenCausalBarrier barrier;
    QoSMonitor qos;
    const FeatureFlags & flags() const {return flags_;}
private:
    Profile profile_;FeatureFlags flags_;DebtAwareChunkRouter router_;double last_epoch_=-20;
};
} // namespace heteroloop
