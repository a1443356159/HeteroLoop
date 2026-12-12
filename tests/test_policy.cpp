#include "runtime/kv_store.h"
#include "runtime/engine.h"
#include "runtime/replay.h"
#include "backends/mock/mock_backend.h"
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>

using namespace heteroloop;
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::string(__FILE__)+":"+std::to_string(__LINE__)+" " #x);}while(false)
template<class F> void Throws(F f){bool thrown=false;try{f();}catch(const std::exception &){thrown=true;}CHECK(thrown);}
Profile profile(){return Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/plk110_sm8850_ouro14_q4.json");}
RouterInput safe(unsigned p=0){RouterInput in;in.position=p;in.stage=AgentStage::TOOL_CALL;in.features.observed_position=p;in.features.valid=true;in.features.calibrated_low_risk=true;in.overlap=1;return in;}
PolicyConfig fast(){PolicyConfig p;p.chunk_size=1;p.hysteresis_calm_window=0;return p;}
unsigned depth(PolicyConfig p,RouterInput in=safe()){return DebtAwareChunkRouter(p).Decide(in).target_out_depth;}
void config_schema(){
    PolicyConfig p;auto serialized=p.ToJson();PolicyConfig loaded;loaded.Apply(Json::Parse(serialized.Dump()));CHECK(loaded.ToJson().Dump()==serialized.Dump());
    const auto before=p.ToJson().Dump();Throws([&]{p.Apply(Json::Parse("{\"chunk_size\":0}"));});CHECK(before==p.ToJson().Dump());
    for(const auto * bad:{"{\"typo\":1}","{\"chunk_size\":1.5}","{\"chunk_size\":-1}","{\"token_safety_guard\":0}","{\"epoch_ms\":0}","{\"max_gpu_batch\":3}","{\"timing_policy\":\"bad\"}","{\"barrier_mode_override\":\"bad\"}","{\"affinity_mode\":\"bad\"}","{\"transport_policy\":\"bad\"}","{\"mem_floor_mib\":3000}","{\"rho_htp_yellow\":2}","{\"thermal_red_limit\":5}"})Throws([&]{p.Apply(Json::Parse(bad));});
    p.chunk_size=0;Throws([&]{p.Validate();});
    for(unsigned b=0;b<6;++b){const auto f=FeatureFlags::Ablation(b);const auto c=PolicyConfig::Ablation(b);CHECK(c.adaptive_depth==f.adaptive_depth&&c.demand_admission==f.demand_admission&&c.resource_admission==f.resource_admission&&c.hetero_repair==f.hetero_repair&&c.htp_full==f.htp_full);}
    Throws([]{PolicyConfig::Ablation(6);});
}
void router_policy(){
    auto p=fast();CHECK(depth(p)==2);
    p.adaptive_depth=false;CHECK(depth(p)==4);p=fast();p.htp_full=true;CHECK(depth(p)==4);
    for(auto chunk:{1u,8u,16u,32u}) {
        PolicyConfig c;c.chunk_size=chunk;DebtAwareChunkRouter r(c);unsigned first=99;
        for(unsigned i=0;i<=32;++i)if(r.Decide(safe(i)).target_out_depth<4&&first==99)first=i;
        CHECK(first==((c.hysteresis_calm_window-1+chunk-1)/chunk)*chunk);
    }
    auto invalid=safe();invalid.features.exit_gate_prob=1.1;CHECK(depth(fast(),invalid)==4);
    invalid=safe();invalid.features.logits_entropy=-0.01;CHECK(depth(fast(),invalid)==4);
    invalid=safe();invalid.features.far_attention_mass=-0.01;CHECK(depth(fast(),invalid)==4);
    p=fast();p.hysteresis_calm_window=4;DebtAwareChunkRouter calm(p);for(unsigned i=0;i<3;++i)CHECK(calm.Decide(safe(i)).target_out_depth==4);CHECK(calm.Decide(safe(3)).target_out_depth==2);
    for(const auto & field:{"guard_min_margin","guard_max_entropy","guard_min_exit_prob","guard_max_far_attn"}){
        auto c=fast();auto in=safe();in.features.far_attention_mass=0.2;
        CHECK(depth(c,in)==2);
        c.Set(field,Json(std::string(field)=="guard_min_margin"?0.9:std::string(field)=="guard_max_entropy"?0.1:std::string(field)=="guard_min_exit_prob"?1.0:0.1));
        CHECK(depth(c,in)==4);c.token_safety_guard=false;CHECK(depth(c,in)==2);
        in.stage=AgentStage::PLANNING;CHECK(depth(c,in)==4); // guard removal retains stage routing
    }
    p=fast();auto in=safe();in.stage=AgentStage::RESULT_REASONING;CHECK(depth(p,in)==4);p.stage_prior_enabled=false;CHECK(depth(p,in)==2);
    p=fast();in=safe();in.exit_risk={0,0,0,0};CHECK(depth(p,in)==2);p.allow_r1_exit=true;CHECK(depth(p,in)==1);
    p=fast();in=safe();in.overlap=0;in.pending_debt=256;CHECK(depth(p,in)==4);p.debt_aware_router=false;CHECK(depth(p,in)==2);
    p=fast();in=safe();in.overlap=0;in.pending_debt=64;p.router_debt_scale=1;const double high=DebtAwareChunkRouter(p).Cost(2,in);p.router_debt_scale=1000;CHECK(DebtAwareChunkRouter(p).Cost(2,in)<high);
    p=fast();p.risk_lambda=10000;CHECK(depth(p)==4);
    p=fast();in=safe(17);in.features.observed_position=0;CHECK(depth(p,in)==4);p.feature_max_age=32;CHECK(depth(p,in)==2);
    p=fast();p.token_safety_guard=false;in=safe();in.features.valid=false;CHECK(depth(p,in)==2);in.stage=AgentStage::TOOL_WAIT;CHECK(!DebtAwareChunkRouter(p).Decide(in).decode_allowed);
    for(unsigned lock:{0u,2u}){
        p=fast();p.hysteresis_danger_lock=lock;DebtAwareChunkRouter r(p);CHECK(r.Decide(safe(0)).target_out_depth==2);
        auto danger=safe(1);danger.features.top1_top2_margin=0;CHECK(r.Decide(danger).target_out_depth==4);
        CHECK(r.Decide(safe(2)).target_out_depth==(lock?4u:2u));CHECK(r.Decide(safe(3)).target_out_depth==2);
    }
}
void debt_policy(){
    for(bool merge:{false,true})for(unsigned span:{1u,4u,8u}){
        PolicyConfig p;p.span_coalescing=merge;p.max_span_len=span;SpanDebtQueue q(p);
        for(unsigned i=0;i<9;++i)q.Register(i,2,4,1,ReadMode::STRICT_RECOVERY,i,100+i);
        CHECK(q.jobs().size()==(merge?(9+span-1)/span:9));CHECK(q.pending_rounds()==18);CHECK(q.jobs()[0].deadline_ms==100);
    }
    for(bool closure:{false,true}){
        PolicyConfig p;p.monotonic_closure=closure;p.span_coalescing=false;SpanDebtQueue q(p);
        q.Register(0,2,4,1,ReadMode::STRICT_RECOVERY,0,100);auto late=q.Register(4,2,4,1,ReadMode::STRICT_RECOVERY,0,100);
        q.SetPriority(late,100);q.SetDemand(true);CHECK(q.Next(0,0)->begin==(closure?0u:4u));
    }
    // Completing optional FP16 work must not silently re-enqueue it on every token.
    SpanDebtQueue q;auto id=q.Register(0,2,4,1,ReadMode::BEST_AVAILABLE,0,100);q.SetDemand(true);q.Transition(id,DebtState::DISPATCHED_GPU);q.Advance(id,1,false);q.SetDemand(true);CHECK(!q.Next(0,1));q.RequireStrict();CHECK(q.Next(0,1));
    for(bool exact:{false,true}){
        SpanDebtQueue split;
        for(unsigned i=0;i<4;++i)split.Register(i,2,4,1,ReadMode::BEST_AVAILABLE,0,100);
        split.SetDemand(true);const auto job=split.Next(0,1);CHECK(job&&job->end==4);
        split.Transition(job->id,DebtState::DISPATCHED_GPU);split.Advance(job->id,2,exact);
        CHECK(split.pending_rounds()==4&&split.Next(0,1)->begin==2);
        split.RequireStrict();
        if(exact){
            CHECK(!split.Next(0,1));
            Snapshot invalidated;invalidated.length=4;invalidated.exact_prefix={4,4,0,0};
            split.Reconcile(invalidated);
        }
        const auto reopened=split.Next(0,1);
        CHECK(reopened&&reopened->begin==0&&reopened->end==2&&split.pending_rounds()==8);
    }
}
Snapshot snapshot(){
    Snapshot s;s.length=8;s.slots.resize(8);s.exact_prefix.fill(8);
    for(auto & token:s.slots)for(unsigned q=0;q<4;++q)token[q]={true,true,true,q+1,NumericClass::HTP_REFERENCE,ApproxQualityClass::EXACT_PREFIX,1,1,kContextLimit,0};
    return s;
}
void barrier_policy(){
    auto s=snapshot();s.slots[7][3].computed=false;s.slots[7][3].exact_dependency=false;s.slots[7][3].quality=ApproxQualityClass::REUSE_APPROX;s.slots[7][3].oldest_approx=7;s.slots[7][3].max_round_gap=2;
    for(auto override_mode:{"best_available","bounded","fixed_lag"}){
        PolicyConfig policy;policy.barrier_mode_override=override_mode;
        DemandDrivenCausalBarrier b(policy);ReadContract strict;strict.end=8;
        CHECK(b.Effective(strict).mode==ReadMode::STRICT_RECOVERY);
        CHECK(b.Check(snapshot(),strict).action==BarrierAction::Pass);
        CHECK(b.Check(s,strict,policy.strict_escalation_ms).action==BarrierAction::HtpCatchUp);
        CHECK(b.Check(s,strict,1000).action==BarrierAction::StrictTimeout);
    }
    ReadContract c;c.end=8;c.low_risk_calibrated=true;PolicyConfig p;
    CHECK(DemandDrivenCausalBarrier(p).Check(s,c,1).action==BarrierAction::Blocked);p.strict_escalation_ms=1;CHECK(DemandDrivenCausalBarrier(p).Check(s,c,1).action==BarrierAction::HtpCatchUp);
    p=PolicyConfig{};p.barrier_mode_override="best_available";CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Pass);c.low_risk_calibrated=false;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Blocked);c.low_risk_calibrated=true;
    c.mode=ReadMode::BEST_AVAILABLE;p.barrier_mode_override="strict";CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Blocked);
    p.barrier_mode_override="bounded";p.bounded_slack=0;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Blocked);p.bounded_slack=1;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Pass);
    p.bounded_max_debt=0;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Blocked);p.bounded_escalation_ms=2;CHECK(DemandDrivenCausalBarrier(p).Check(s,c,2).action==BarrierAction::HtpCatchUp);p.bounded_max_debt=1;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Pass);
    p.barrier_mode_override="fixed_lag";p.periodic_lag=1;s.slots[7][3].oldest_approx=6;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Blocked);p.periodic_lag=2;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Pass);
    s=snapshot();s.slots[7][3].numeric=NumericClass::CROSS_BACKEND_FP16;c.mode=ReadMode::STRICT_RECOVERY;c.allow_cross_backend=true;p=PolicyConfig{};
    auto best=c;best.mode=ReadMode::BEST_AVAILABLE;best.allow_cross_backend=false;
    CHECK(DemandDrivenCausalBarrier(p).Check(s,best).action==BarrierAction::Blocked);
    best.allow_cross_backend=true;CHECK(DemandDrivenCausalBarrier(p).Check(s,best).action==BarrierAction::Pass);
    CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Blocked);p.allow_calibrated_gpu_strict=true;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Pass);
    CHECK(!strict_slot(s.slots[7][3]));c.allow_cross_backend=false;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Blocked);c.allow_cross_backend=true;c.low_risk_calibrated=false;CHECK(DemandDrivenCausalBarrier(p).Check(s,c).action==BarrierAction::Blocked);
    // Execute a chain of GPU repairs: causal closure may advance, native HTP ancestry may not.
    auto prof=profile();KvStore kv(8);auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    HtpOwner owner(std::make_unique<MockHTPBackend>(prof,hp),kv);HiddenStatePool pool(16384,4096);
    AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(prof,gp),owner,pool);
    std::vector<std::vector<float>> hidden;
    for(unsigned i=0;i<3;++i){GraphRequest r;r.begin=i;r.end=i+1;r.r_end=2;r.tokens={int32_t(10+i)};r.device_generation=owner.generation();auto result=owner.Submit(kv.Freeze(r)).get();hidden.push_back(result.hidden);CHECK(owner.Commit(result).get()==CommitStatus::Committed);}
    owner.Control([](KvStore & store){store.Materialize(0,3,3);store.Materialize(0,3,4);}).get();
    for(unsigned i=0;i<3;++i){GraphRequest r;r.begin=i;r.end=i+1;r.r_begin=2;r.recovery=true;r.skip_tok_embd=true;r.skip_lm_head=true;r.hidden=hidden[i];r.device_generation=owner.generation();auto lease=pool.Reserve(1);CHECK(gpu.Submit(kv.Freeze(r),*lease).get().commit==CommitStatus::Committed);CHECK(closed_slot(kv.AcquireSnapshot().slots[i][3]));}
    c=ReadContract{};c.end=3;c.low_risk_calibrated=true;c.allow_cross_backend=true;p=PolicyConfig{};
    CHECK(DemandDrivenCausalBarrier(p).Check(kv.AcquireSnapshot(),c).action==BarrierAction::Blocked);p.allow_calibrated_gpu_strict=true;CHECK(DemandDrivenCausalBarrier(p).Check(kv.AcquireSnapshot(),c).action==BarrierAction::Pass);
    GraphRequest descendant;descendant.begin=3;descendant.end=4;descendant.tokens={13};descendant.device_generation=owner.generation();CHECK(owner.Commit(owner.Submit(kv.Freeze(descendant)).get()).get()==CommitStatus::Committed);
    s=kv.AcquireSnapshot();CHECK(closed_slot(s.slots[3][3]));CHECK(s.slots[3][3].numeric==NumericClass::CROSS_BACKEND_FP16);CHECK(s.exact_prefix[3]==0); // HTP execution cannot erase GPU ancestry
    for(unsigned i=0;i<4;++i){GraphRequest r;r.begin=i;r.end=i+1;r.tokens={int32_t(10+i)};r.device_generation=owner.generation();CHECK(owner.Commit(owner.Submit(kv.Freeze(r)).get()).get()==CommitStatus::Committed);}
    CHECK(kv.AcquireSnapshot().exact_prefix[3]==4);
}
void qos_policy(){
    PolicyConfig p;ResourceSample s;
    auto tier=[&](const PolicyConfig & c){return QoSMonitor(c).Update(s);};
    s.scroll_p95_ms=21;CHECK(tier(p)==QoS::GREEN);p.scroll_p95_red_ms=20;CHECK(tier(p)==QoS::RED);
    p=PolicyConfig{};s=ResourceSample{};s.webgl_p95_ms=31;CHECK(tier(p)==QoS::GREEN);p.webgl_p95_red_ms=30;CHECK(tier(p)==QoS::RED);
    p=PolicyConfig{};s=ResourceSample{};s.rho_htp=1.08;CHECK(tier(p)==QoS::GREEN);p.rho_htp_yellow=1.05;p.rho_htp_reopen=1.04;CHECK(tier(p)==QoS::YELLOW);
    p=PolicyConfig{};s.rho_htp=1.2;CHECK(tier(p)==QoS::YELLOW);p.rho_htp_red=1.15;CHECK(tier(p)==QoS::RED);
    p=PolicyConfig{};s=ResourceSample{};s.mem_available=1600*MiB;CHECK(tier(p)==QoS::GREEN);p.mem_floor_mib=1700;CHECK(tier(p)==QoS::URGENT);
    p=PolicyConfig{};s=ResourceSample{};s.thermal=2;CHECK(tier(p)==QoS::GREEN);p.thermal_yellow_level=2;CHECK(tier(p)==QoS::YELLOW);p.thermal_red_limit=2;CHECK(tier(p)==QoS::RED);p.thermal_urgent_level=2;CHECK(tier(p)==QoS::URGENT);
    for(bool red:{false,true})for(double cooldown:{0.0,25.0}){
        p=PolicyConfig{};if(red)p.cooldown_red_ms=cooldown;else p.cooldown_yellow_ms=cooldown;
        QoSMonitor monitor(p);s=ResourceSample{};s.foreground_active=true;if(red)s.rho_htp=1.3;const auto high=red?QoS::RED:QoS::YELLOW;CHECK(monitor.Update(s)==high);
        s.foreground_active=false;s.rho_htp=1;s.now_ms=1;CHECK(monitor.Update(s)==(cooldown?high:QoS::GREEN));s.now_ms=26;CHECK(monitor.Update(s)==QoS::GREEN);
    }
    for(unsigned reopen:{2048u,2500u}){
        p=PolicyConfig{};p.mem_reopen_mib=reopen;p.cooldown_red_ms=0;QoSMonitor monitor(p);s=ResourceSample{};s.mem_available=1500*MiB;CHECK(monitor.Update(s)==QoS::URGENT);s.now_ms=1;s.mem_available=2200*MiB;CHECK(monitor.Update(s)==(reopen==2500?QoS::URGENT:QoS::GREEN));
    }
    for(double reopen:{1.10,1.115}){
        p=PolicyConfig{};p.rho_htp_reopen=reopen;p.cooldown_yellow_ms=0;QoSMonitor monitor(p);s=ResourceSample{};s.foreground_active=true;monitor.Update(s);s.now_ms=1;s.foreground_active=false;s.rho_htp=1.11;CHECK(monitor.Update(s)==(reopen==1.10?QoS::YELLOW:QoS::GREEN));
    }
    PhysicalMemoryLedger a(100*MiB),b(100*MiB,100*MiB,50*MiB);CHECK(a.urgent());CHECK(!b.urgent());CHECK(b.Reserve("x",MiB));
}
void admission_policy(){
    auto prof=profile();PolicyConfig p;RecoveryJob j;j.end=8;j.current_depth=2;j.target_depth=4;j.expected_gain=20;
    AdmissionContext c;c.htp_busy=true;c.context_length=512;
    for(auto mode:{"bidirectional","gpu_only","htp_only"}){p.affinity_mode=mode;const auto a=Coordinator(prof,p).PlanRecovery(j,c);CHECK(a.action==(p.affinity_mode=="htp_only"?Affinity::HTP_REPAIR:Affinity::GPU_BACKFILL));}
    p=PolicyConfig{};
    for(auto cap:{1u,2u,4u,8u}){p.max_gpu_batch=cap;p.allow_b8=cap==8;const auto a=Coordinator(prof,p).PlanRecovery(j,c);CHECK(a.action==Affinity::GPU_BACKFILL&&a.batch==cap);}
    p.allow_b8=false;CHECK(Coordinator(prof,p).PlanRecovery(j,c).batch<=4);
    p=PolicyConfig{};c.deep_demand=false;CHECK(Coordinator(prof,p).PlanRecovery(j,c).action==Affinity::DROP_TO_REUSE);p.demand_admission=false;CHECK(Coordinator(prof,p).PlanRecovery(j,c).action!=Affinity::DROP_TO_REUSE);
    c.deep_demand=true;c.qos=QoS::YELLOW;p.resource_admission=true;const auto aware=Coordinator(prof,p).PlanRecovery(j,c);p.resource_admission=false;const auto unaware=Coordinator(prof,p).PlanRecovery(j,c);CHECK(aware.utility!=unaware.utility);
    c.qos=QoS::RED;CHECK(Coordinator(prof,p).PlanRecovery(j,c).action!=Affinity::GPU_BACKFILL);c.qos=QoS::GREEN;
    p.hetero_repair=false;CHECK(Coordinator(prof,p).PlanRecovery(j,c).action==Affinity::HTP_REPAIR);p.hetero_repair=true;p.profile_only=true;CHECK(Coordinator(prof,p).PlanRecovery(j,c).action==Affinity::DEFER_HOLD);
    p=PolicyConfig{};p.affinity_mode="gpu_only";c.strict=true;c.calibrated_strict=true;CHECK(Coordinator(prof,p).PlanRecovery(j,c).action==Affinity::HTP_REPAIR);p.allow_calibrated_gpu_strict=true;CHECK(Coordinator(prof,p).PlanRecovery(j,c).action==Affinity::GPU_BACKFILL);c.calibrated_strict=false;CHECK(Coordinator(prof,p).PlanRecovery(j,c).action==Affinity::HTP_REPAIR);
    p=PolicyConfig{};p.epoch_ms=100;Coordinator epoch(prof,p);CHECK(epoch.EpochDue(0,false));CHECK(!epoch.EpochDue(20,false));CHECK(epoch.EpochDue(100,false));CHECK(epoch.EpochDue(101,true));
    p=PolicyConfig{};c.strict=false;c.qos=QoS::YELLOW;
    for(const auto * field:{"utility_stall_weight","utility_cost_scale","yellow_gpu_penalty","yellow_htp_penalty"}){
        auto tuned=p;
        if(std::string(field)=="yellow_htp_penalty")tuned.affinity_mode="htp_only";else tuned.affinity_mode="gpu_only";
        const auto before=Coordinator(prof,tuned).PlanRecovery(j,c).utility;
        tuned.Set(field,Json(7.0));CHECK(Coordinator(prof,tuned).PlanRecovery(j,c).utility!=before);
    }
    for(unsigned fixed:{1u,2u,3u,4u}){p=PolicyConfig{};p.fixed_output_depth=fixed;CHECK(Coordinator(prof,p).PlanStep(safe()).target_out_depth==fixed);CHECK(RunReplay(prof,"B",5,"Idle",nullptr,400,{},p).strict_pass);}
}
void data_plane_policy(){
    PolicyConfig p;const auto prefix=TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,writeback=TransferDirection::GPU_TO_HTP_WRITEBACK;
    CHECK(AsymmetricTransport::Select(prefix,MiB,true,p)==TransportMode::STAGING_COPY);p.dmabuf_threshold_bytes=MiB;CHECK(AsymmetricTransport::Select(prefix,MiB,true,p)==TransportMode::DMABUF_ZERO_COPY);
    p.transport_policy="staging_only";CHECK(AsymmetricTransport::Select(prefix,4*MiB,true,p)==TransportMode::STAGING_COPY);p.transport_policy="dmabuf_only";CHECK(AsymmetricTransport::Select(writeback,1,true,p)==TransportMode::DMABUF_ZERO_COPY);Throws([&]{AsymmetricTransport::Select(prefix,MiB,false,p);});
    auto prof=profile();auto base=PolicyConfig::Ablation(2);base.timing_policy="immediate";
    const auto cached=RunReplay(prof,"A",2,"Idle",nullptr,-1,{},base);base.graph_cache_enabled=false;const auto uncached=RunReplay(prof,"A",2,"Idle",nullptr,-1,{},base);
    CHECK(cached.graph_hits>0&&uncached.graph_hits==0&&uncached.graph_builds>cached.graph_builds);CHECK(cached.tokens==uncached.tokens&&cached.repairs==uncached.repairs);
    base.transport_policy="dmabuf_only";const auto dma=RunReplay(prof,"A",2,"Idle",nullptr,-1,{},base);CHECK(dma.dmabuf_transfers>0&&dma.staging_transfers==0);
    base.transport_policy="staging_only";const auto staging=RunReplay(prof,"A",2,"Idle",nullptr,-1,{},base);CHECK(staging.dmabuf_transfers==0&&staging.staging_transfers>0);
    base.transport_policy="asymmetric";base.dmabuf_threshold_bytes=0;const auto tiny=RunReplay(prof,"A",2,"Idle",nullptr,-1,{},base);CHECK(tiny.dmabuf_transfers>0);
    base.dmabuf_threshold_bytes=2*MiB;CHECK(RunReplay(prof,"A",2,"Idle",nullptr,-1,{},base).dmabuf_transfers==0);
}
void timing_policies(){
    auto prof=profile();
    for(auto mode:{"immediate","on_demand","periodic","demand_aware","fixed_lag"}){
        PolicyConfig p=PolicyConfig::Ablation(5);p.timing_policy=mode;
        CHECK(p.TimingReady(0,1,false,true,false));
        if(p.timing_policy=="on_demand")CHECK(!p.TimingReady(0,16,true,false,true));
        for(auto trace:{"A","B","C"})for(auto load:{"Idle","Steady-FG","Burst-FG"})CHECK(RunReplay(prof,trace,5,load,nullptr,-1,{},p).strict_pass);
    }
    auto p=PolicyConfig::Ablation(5);p.timing_policy="immediate";const auto immediate=RunReplay(prof,"A",5,"Idle",nullptr,-1,{},p);CHECK(immediate.waste>0);
    p.timing_policy="on_demand";CHECK(RunReplay(prof,"A",5,"Idle",nullptr,-1,{},p).waste==0);const auto lazy=RunReplay(prof,"B",5,"Idle",nullptr,400,{},p);
    p.timing_policy="demand_aware";const auto eager=RunReplay(prof,"B",5,"Idle",nullptr,400,{},p);CHECK(eager.resume_stall_ms<lazy.resume_stall_ms);
    CHECK(RunReplay(prof,"B",5,"Idle",nullptr,0,{},p).resume_stall_ms>eager.resume_stall_ms);CHECK(RunReplay(prof,"B",5,"Idle",nullptr,1000,{},p).resume_stall_ms<eager.resume_stall_ms);
    p.timing_policy="periodic";p.periodic_lag=4;CHECK(!p.TimingReady(0,3,false,false,true));CHECK(p.TimingReady(0,4,false,false,true));const auto lag4=RunReplay(prof,"A",5,"Idle",nullptr,-1,{},p);p.periodic_lag=64;const auto lag64=RunReplay(prof,"A",5,"Idle",nullptr,-1,{},p);CHECK(lag4.repairs>lag64.repairs);
    p.periodic_lag=16;p.span_coalescing=true;const auto merged=RunReplay(prof,"A",5,"Idle",nullptr,-1,{},p);p.span_coalescing=false;const auto fragmented=RunReplay(prof,"A",5,"Idle",nullptr,-1,{},p);CHECK(merged.debt_spans<fragmented.debt_spans);
    p=PolicyConfig::Ablation(5);p.timing_policy="on_demand";p.strict_escalation_ms=0;const auto early=RunReplay(prof,"B",5,"Idle",nullptr,0,{},p);p.strict_escalation_ms=37;CHECK(std::abs(RunReplay(prof,"B",5,"Idle",nullptr,0,{},p).resume_stall_ms-early.resume_stall_ms-37)<1e-6);
    p=PolicyConfig::Ablation(5);p.timing_policy="immediate";p.yellow_batch_gap_ms=0;const auto gap0=RunReplay(prof,"A",5,"Steady-FG",nullptr,-1,{},p);p.yellow_batch_gap_ms=15;const auto gap15=RunReplay(prof,"A",5,"Steady-FG",nullptr,-1,{},p);CHECK(gap15.completion_ms>gap0.completion_ms);
}
void runtime_policy(){
    auto prof=profile();
    for(double threshold:{0.1,0.5}){
        RuntimeConfig c;c.capacity=16;c.hidden_pool_bytes=16*4096;c.policy=fast();c.policy.future_demand_threshold=threshold;
        auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();HeteroLoopRuntime rt(prof,std::make_unique<MockHTPBackend>(prof,hp),std::make_unique<MockAdrenoBackend>(prof,gp),c);
        rt.SubmitAgentEvent({"future","",1,1,0,AgentStage::FINAL_RESPONSE,AgentEventKind::StartRequest});
        auto in=safe();in.future_demand_probability=0.25;CHECK(rt.AdvanceStep(1,in).status==StepStatus::Produced);
        for(unsigned i=0;i<10;++i){rt.Tick(20+i*20,true);std::this_thread::sleep_for(std::chrono::milliseconds(1));}
        CHECK((gp->graph_builds>0)==(threshold==0.1));
    }
    for(auto mode:{"immediate","on_demand","periodic","demand_aware"}){
        RuntimeConfig c;c.capacity=64;c.hidden_pool_bytes=64*4096;c.policy=fast();c.policy.timing_policy=mode;c.policy.periodic_lag=4;c.policy.affinity_mode="gpu_only";
        auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();std::ostringstream stream;TelemetryEmitter emitter(stream);c.telemetry=&emitter;
        HeteroLoopRuntime rt(prof,std::make_unique<MockHTPBackend>(prof,hp),std::make_unique<MockAdrenoBackend>(prof,gp),c);
        CHECK(rt.policy().timing_policy==mode);CHECK(stream.str().find("policy_config")!=std::string::npos);
        rt.SubmitAgentEvent({"test","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest});
        for(unsigned i=0;i<3;++i)CHECK(rt.AdvanceStep(int32_t(i),safe(i)).status==StepStatus::Produced);
        // Tick is coordinator-driven; a small local wait only drains mock worker completion.
        for(unsigned i=0;i<10;++i){rt.Tick(20+i*20,true);std::this_thread::sleep_for(std::chrono::milliseconds(1));}
        if(std::string(mode)=="periodic"||std::string(mode)=="on_demand")CHECK(gp->graph_builds==0);
        else CHECK(gp->graph_builds>0);
        if(std::string(mode)=="periodic"){
            CHECK(rt.AdvanceStep(3,safe(3)).status==StepStatus::Produced);
            for(unsigned i=0;i<10&&gp->graph_builds==0;++i){rt.Tick(300+i*20,true);std::this_thread::sleep_for(std::chrono::milliseconds(1));}
            CHECK(gp->graph_builds>0);
        }
        if(std::string(mode)=="on_demand"){
            ReadContract contract;contract.end=3;rt.EnsureRead(contract,0);CHECK(rt.EnsureRead(contract,120).action==BarrierAction::Pass);CHECK(hp->order.size()>3);
        }
    }
    // The dispatch boundary rechecks the configured cap even for an injected request.
    {
        KvStore kv(8);auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();HtpOwner owner(std::make_unique<MockHTPBackend>(prof,hp),kv);HiddenStatePool pool(16384,4096);PolicyConfig p;p.max_gpu_batch=1;AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(prof,gp),owner,pool,8,p);
        GraphRequest r;r.end=4;r.tokens={1,2,3,4};r=kv.Freeze(r);auto lease=pool.Reserve(1);CHECK(gpu.Submit(r,*lease).get().preempted);CHECK(gp->graph_builds==0);
    }
    for(double gap:{0.0,20.0}){
        KvStore kv(8);auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();HtpOwner owner(std::make_unique<MockHTPBackend>(prof,hp),kv);HiddenStatePool pool(16384,4096);PolicyConfig p;p.yellow_batch_gap_ms=gap;
        AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(prof,gp),owner,pool,8,p);gpu.SetQoS(QoS::YELLOW,false);
        std::vector<std::chrono::steady_clock::time_point> starts;gp->on_execute=[&]{starts.push_back(std::chrono::steady_clock::now());};
        for(unsigned i=0;i<2;++i){GraphRequest r;r.id=i+1;r.tokens={1};r.device_generation=owner.generation();auto lease=pool.Reserve(1);CHECK(gpu.Submit(kv.Freeze(r),*lease).get().commit==CommitStatus::Committed);}
        CHECK(starts.size()==2);
        if(gap)CHECK((std::chrono::duration<double,std::milli>(starts[1]-starts[0]).count()>=gap-1));
    }
}
int main(int argc,char ** argv){
    try{
        if(argc!=2)throw std::invalid_argument("test name required");
        const std::map<std::string,std::function<void()>> cases={{"ablation_knobs",config_schema},{"router_policy",router_policy},{"debt_policy",debt_policy},{"barrier_policy",barrier_policy},{"qos_policy",qos_policy},{"admission_policy",admission_policy},{"data_plane_policy",data_plane_policy},{"timing_policies",timing_policies},{"runtime_policy",runtime_policy}};
        cases.at(argv[1])();std::cout<<argv[1]<<": PASS\n";return 0;
    }catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
