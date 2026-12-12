#include "runtime/kv_store.h"
#include "runtime/adreno_worker.h"
#include "runtime/session.h"
#include "runtime/replay.h"
#include "runtime/engine.h"
#include "runtime/fp16.h"
#include "backends/mock/mock_backend.h"
#include "backends/llama_cpp/adapter.h"
#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>

using namespace heteroloop;
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::string(__FILE__)+":"+std::to_string(__LINE__)+" CHECK(" #x ")");}while(false)
template<class F> void Throws(F f){bool threw=false;try{f();}catch(const std::exception &){threw=true;}CHECK(threw);}
Profile profile(){return Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/plk110_sm8850_ouro14_q4.json");}
struct Rig {
    Profile p=profile();KvStore kv{64};std::shared_ptr<MockProbe> probe=std::make_shared<MockProbe>();
    HtpOwner owner{std::make_unique<MockHTPBackend>(p,probe),kv};
    StagedResult decode(unsigned pos,unsigned depth=4,uint64_t id=0){
        GraphRequest r;r.id=id?id:pos+1;r.begin=pos;r.end=pos+1;r.r_end=depth;r.tokens={int32_t(10+pos)};r.device_generation=owner.generation();
        auto x=owner.Submit(kv.Freeze(r)).get();CHECK(x.status==BackendStatus::OK);return x;
    }
    StagedResult append(unsigned depth=4){auto x=decode(kv.AcquireSnapshot().length,depth);CHECK(owner.Commit(x).get()==CommitStatus::Committed);return x;}
    GraphRequest recover(unsigned b,unsigned e,unsigned from=2){
        GraphRequest r;r.id=999;r.begin=b;r.end=e;r.r_begin=from;r.r_end=4;r.recovery=true;r.skip_tok_embd=true;r.skip_lm_head=true;r.device_generation=owner.generation();
        for(unsigned i=b;i<e;++i){auto h=MockBackend::MathHidden(int32_t(10+i),i,from);r.hidden.insert(r.hidden.end(),h.begin(),h.end());}
        return kv.Freeze(r);
    }
    void materialize(unsigned b,unsigned e){owner.Control([=](KvStore & s){CHECK(s.Materialize(b,e,3));CHECK(s.Materialize(b,e,4));}).get();}
};
void owner_test(){
    Rig r;std::vector<std::future<StagedResult>> futures;
    Throws([&]{KvStore other(4);HtpOwner second(std::make_unique<MockHTPBackend>(r.p,std::make_shared<MockProbe>()),other);});
    for(unsigned i=0;i<20;++i){GraphRequest q;q.id=i+1;q.tokens={10};futures.push_back(r.owner.Submit(r.kv.Freeze(q)));}
    for(auto & f:futures)CHECK(f.get().status==BackendStatus::OK);
    CHECK(r.probe->max_active==1);CHECK(r.probe->threads.size()==20);
    CHECK(std::all_of(r.probe->threads.begin(),r.probe->threads.end(),[&](auto id){return id==r.owner.thread_id();}));
    for(unsigned i=0;i<20;++i)CHECK(r.probe->order[i]==i+1);
    Throws([&]{r.kv.InvalidatePrefix(0);});
}
void ordering_test(){
    Rig r;std::vector<std::thread> producers;std::mutex m;std::vector<std::future<StagedResult>> fs;
    for(unsigned t=0;t<4;++t)producers.emplace_back([&,t]{for(unsigned i=0;i<6;++i){GraphRequest q;q.id=t*100+i;q.tokens={1};auto f=r.owner.Submit(r.kv.Freeze(q));std::lock_guard<std::mutex> lock(m);fs.push_back(std::move(f));}});
    for(auto & t:producers)t.join();
    for(auto & f:fs)CHECK(f.get().status==BackendStatus::OK);
    CHECK(r.probe->max_active==1);
    for(unsigned t=0;t<4;++t){uint64_t previous=0;bool first=true;for(auto id:r.probe->order)if(id/100==t){CHECK(first||id>previous);first=false;previous=id;}}
}
void backpressure_test(){
    KvStore kv(8);auto p=std::make_shared<MockProbe>();p->wall_delay_ms=15;HtpOwner owner(std::make_unique<MockHTPBackend>(profile(),p),kv,1);
    GraphRequest q;q.tokens={1};q=kv.Freeze(q);std::vector<std::future<StagedResult>> fs;
    for(unsigned i=0;i<30;++i)fs.push_back(owner.Submit(q));
    auto control=owner.Control([](KvStore &){});CHECK(control.wait_for(std::chrono::seconds(1))==std::future_status::ready);CHECK(control.get());
    unsigned rejected=0;for(auto & f:fs)if(f.get().status==BackendStatus::BACKPRESSURE)++rejected;CHECK(rejected>0);
}
void breaker_test(){
    Rig r;GraphRequest q;q.tokens={1};q=r.kv.Freeze(q);
    r.probe->next_fault=MockFault::SyncFail;CHECK(r.owner.Submit(q).get().status==BackendStatus::SYNC_FAIL);CHECK(r.owner.Stats().sync_fail==1);CHECK(r.owner.Stats().timeout==0);
    CHECK(r.owner.Submit(q).get().status==BackendStatus::UNAVAILABLE);CHECK(r.owner.Reset().get());CHECK(r.owner.generation()==2);
    CHECK(r.owner.Submit(q).get().status==BackendStatus::STALE_GENERATION);
    q.device_generation=2;q=r.kv.Freeze(q);r.probe->next_fault=MockFault::Timeout;CHECK(r.owner.Submit(q).get().status==BackendStatus::TIMEOUT);
    CHECK(r.owner.Stats().sync_fail==1&&r.owner.Stats().timeout==1);CHECK(r.owner.Reset().get());CHECK(r.owner.generation()==3);
}
void generation_test(){Rig r;auto x=r.decode(0);CHECK(r.owner.Reset().get());CHECK(r.owner.Commit(x).get()==CommitStatus::StaleGeneration);CHECK(r.kv.AcquireSnapshot().length==0);}
RouterInput safe(unsigned pos){RouterInput i;i.position=pos;i.stage=AgentStage::TOOL_CALL;i.features.observed_position=pos;i.features.valid=true;i.features.calibrated_low_risk=true;i.overlap=1;return i;}
void router_test(){
    DebtAwareChunkRouter router;for(unsigned i=0;i<16;++i)CHECK(router.Decide(safe(i)).target_out_depth==4);
    CHECK(router.Decide(safe(16)).target_out_depth==2);
    auto danger=safe(17);danger.features.top1_top2_margin=0.01;CHECK(router.Decide(danger).target_out_depth==4);
    danger=safe(18);danger.features.logits_entropy=9;CHECK(router.Decide(danger).chunk_lock);
    for(unsigned i=19;i<32;++i)CHECK(router.Decide(safe(i)).target_out_depth==4);
    CHECK(router.Decide(safe(32)).target_out_depth==2);
    auto protected_token=safe(33);protected_token.features.protected_slot=true;CHECK(router.Decide(protected_token).target_out_depth==4);
    auto wait=safe(34);wait.stage=AgentStage::TOOL_WAIT;CHECK(!router.Decide(wait).decode_allowed);
    auto cost=safe(0);cost.overlap=0;cost.pending_debt=128;CHECK(router.Cost(2,cost)>router.Cost(4,cost));
}
void causality_test(){
    DebtAwareChunkRouter a,b;for(unsigned i=0;i<48;++i){auto in=safe(i);CHECK(a.Decide(in).target_out_depth==b.Decide(in).target_out_depth);}
    auto future=safe(50);future.features.observed_position=51;Throws([&]{a.Decide(future);});
    future=safe(50);future.features.observed_position=0;CHECK(a.Decide(future).target_out_depth==4);
    Throws([&]{a.Decide(future);});
    auto in=safe(0);in.stage=AgentStage::RESULT_REASONING;DebtAwareChunkRouter c;CHECK(c.Decide(in).target_out_depth==4);
}
void kv_test(){
    Rig r;auto x=r.append(2);r.materialize(0,1);auto s=r.kv.AcquireSnapshot();CHECK(s.slots[0][3].materialized_from==2);CHECK(!s.slots[0][3].computed);CHECK(s.exact_prefix[1]==1&&s.exact_prefix[3]==0);
    CHECK(r.kv.ReadSlice(0,4)==r.kv.ReadSlice(0,2));
    CHECK(r.kv.SpanVersion(0,1).completed_depth==2);CHECK(r.kv.SpanVersion(0,1).quality_class==ApproxQualityClass::REUSE_APPROX);
    auto recovery=r.owner.Submit(r.recover(0,1)).get();CHECK(r.owner.Commit(recovery).get()==CommitStatus::Committed);
    CHECK(r.owner.Commit(recovery).get()==CommitStatus::Conflict);CHECK(r.kv.AcquireSnapshot().exact_prefix[3]==1);
    auto full=r.decode(0,4);CHECK(full.slices[3].data==r.kv.ReadSlice(0,4));
    CHECK(full.hidden==recovery.hidden);CHECK(recovery.logits.empty());CHECK(!x.logits.empty());
    auto bad=recovery;bad.request=r.recover(0,1);bad.slices[0].data.pop_back();auto seq=r.kv.published_seq();CHECK(r.owner.Commit(bad).get()==CommitStatus::Invalid);CHECK(seq==r.kv.published_seq());
    for(unsigned depth=1;depth<4;++depth){
        const auto p=r.kv.AcquireSnapshot().length;r.append(depth);const auto native=r.decode(p,4);
        auto restored=r.owner.Submit(r.recover(p,p+1,depth)).get();CHECK(r.owner.Commit(restored).get()==CommitStatus::Committed);
        CHECK(restored.hidden==native.hidden);CHECK(r.kv.ReadSlice(p,4)==native.slices[3].data);
    }
}
void provenance_test(){
    Rig r;r.append(2);auto gp=std::make_shared<MockProbe>();HiddenStatePool pool(16384,4096);
    AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(r.p,gp),r.owner,pool);
    auto lease=pool.Reserve(1);CHECK(lease);auto x=gpu.Submit(r.recover(0,1),*lease).get();CHECK(x.commit==CommitStatus::Committed);
    const auto s=r.kv.AcquireSnapshot();CHECK(s.slots[0][3].exact_dependency);CHECK(s.slots[0][3].numeric==NumericClass::CROSS_BACKEND_FP16);CHECK(s.exact_prefix[3]==0);
    ReadContract c;c.end=1;CHECK(DemandDrivenCausalBarrier{}.Check(s,c).action==BarrierAction::Blocked);
    auto y=r.owner.Submit(r.recover(0,1)).get();CHECK(r.owner.Commit(y).get()==CommitStatus::Committed);CHECK(r.kv.AcquireSnapshot().exact_prefix[3]==1);
}
void closure_test(){
    Rig r;for(unsigned i=0;i<4;++i)r.append(2);
    auto frozen=r.recover(0,1);r.append(2);auto x=r.owner.Submit(frozen).get();CHECK(r.owner.Commit(x).get()==CommitStatus::Committed); // unrelated append
    auto late=r.owner.Submit(r.recover(3,4)).get();CHECK(r.owner.Commit(late).get()==CommitStatus::Committed);CHECK(!strict_slot(r.kv.AcquireSnapshot().slots[3][3]));
    for(unsigned p=1;p<5;++p){auto out=r.owner.Submit(r.recover(p,p+1)).get();CHECK(r.owner.Commit(out).get()==CommitStatus::Committed);}
    CHECK(r.kv.AcquireSnapshot().exact_prefix[3]==5);
    auto stale=r.owner.Submit(r.recover(1,2)).get();r.owner.Control([](KvStore & kv){kv.InvalidatePrefix(1);}).get();CHECK(r.owner.Commit(stale).get()==CommitStatus::Conflict);CHECK(r.kv.AcquireSnapshot().exact_prefix[3]==1);
}
void barrier_test(){
    Rig r;for(unsigned i=0;i<5;++i)r.append(2);r.materialize(0,5);
    ReadContract c;c.end=5;DemandDrivenCausalBarrier b;auto s=r.kv.AcquireSnapshot();
    CHECK(b.Check(s,c).action==BarrierAction::Blocked);CHECK(b.Check(s,c,120).action==BarrierAction::HtpCatchUp);CHECK(b.Check(s,c,1000).action==BarrierAction::StrictTimeout);
    c.mode=ReadMode::BEST_AVAILABLE;c.low_risk_calibrated=true;CHECK(b.Check(s,c).action==BarrierAction::Pass);
    c.mode=ReadMode::BOUNDED_APPROX;CHECK(b.Check(s,c).action==BarrierAction::Blocked);
    auto x=r.owner.Submit(r.recover(0,1)).get();CHECK(r.owner.Commit(x).get()==CommitStatus::Committed);r.materialize(1,5);s=r.kv.AcquireSnapshot();
    CHECK(b.Check(s,c).action==BarrierAction::Pass);c.min_commit_seq=s.commit_seq+1;CHECK(b.Check(s,c).action==BarrierAction::Conflict);
    c.min_commit_seq=0;++c.prefix_epoch;CHECK(b.Check(s,c).action==BarrierAction::Conflict);
    // A blocked barrier returns immediately; the same owner can execute its catch-up.
    auto start=std::chrono::steady_clock::now();for(unsigned p=1;p<5;++p){auto y=r.owner.Submit(r.recover(p,p+1)).get();CHECK(r.owner.Commit(y).get()==CommitStatus::Committed);}
    CHECK(std::chrono::steady_clock::now()-start<std::chrono::seconds(1));c.prefix_epoch=1;c.mode=ReadMode::STRICT_RECOVERY;CHECK(b.Check(r.kv.AcquireSnapshot(),c).action==BarrierAction::Pass);
    s=r.kv.AcquireSnapshot();s.slots[4][3].quality=ApproxQualityClass::BOUNDED_WINDOW;s.slots[4][3].oldest_approx=0;s.slots[4][3].exact_dependency=false;c.mode=ReadMode::BOUNDED_APPROX;CHECK(b.Check(s,c).action==BarrierAction::Blocked);
}
void leases_test(){
    HiddenStatePool p(8192,4096);auto a=p.Reserve(1),b=p.Reserve(1);CHECK(a&&b);CHECK(!p.Reserve(1));
    p.Write(*a,{1,2,3});CHECK(p.Read(*a)[1]==2);p.MarkInFlight(*a);Throws([&]{p.Write(*a,{3});});p.Release(*a);CHECK(p.State(*a)==LeaseState::Fenced);CHECK(!p.Reserve(1));
    p.CompleteFence(*a);auto c=p.Reserve(2);CHECK(c&&c->slot==a->slot&&c->generation>a->generation);Throws([&]{p.Read(*a);});
    p.Release(*b);p.Release(*c);CHECK(p.Counts()[0]==2);
    CHECK(FromHalf(ToHalf(1.5f))==1.5f);CHECK(FromHalf(ToHalf(-2.0f))==-2.0f);
    CHECK(ToHalf(0.0f)==0);CHECK(ToHalf(65504.0f)==0x7bff);
    // Values outside the FP16 lattice must survive a real pool round trip.
    auto full=p.Reserve(3);const std::vector<float> original(1024,1.000123f);
    p.Write(*full,original);CHECK(p.Read(*full)==original);p.Release(*full);
    HiddenStatePool device_pool;auto device=device_pool.Reserve(3);CHECK(device);
    device_pool.Write(*device,std::vector<float>(2048,1.000123f));CHECK(device_pool.Read(*device)==std::vector<float>(2048,1.000123f));
}
void memory_test(){
    CHECK(PhysicalMemoryLedger::KVBytes(2048)==1536*MiB);Throws([]{PhysicalMemoryLedger::KVBytes(8192);});
    PhysicalMemoryLedger m(2048*MiB);auto a=m.Reserve("shared",256*MiB);CHECK(a);auto b=m.Reserve("shared",256*MiB);CHECK(b);CHECK(m.reserved()==256*MiB);
    CHECK(a->id!=b->id);CHECK(!m.Reserve("large",300*MiB));m.Release(*a,true);Throws([&]{m.Release(*a,true);});CHECK(m.reserved()==256*MiB);m.Release(*b,false);CHECK(!m.Reserve("shared",256*MiB));CHECK(m.reserved()==256*MiB);m.Release(*b,true);CHECK(m.reserved()==0);
    m.SetAvailable(1500*MiB);CHECK(m.urgent());CHECK(!m.Reserve("small",1));CHECK(m.peak()==256*MiB);
    // Live MemAvailable already excludes the model/KV allocation. Repeated
    // samples must retain the startup ceiling and charge new growth once.
    PhysicalMemoryLedger live(8192*MiB,8192*MiB);
    auto resident=live.Reserve("resident",4608*MiB);CHECK(resident);
    live.ObserveMemAvailable(5120*MiB);CHECK(!live.urgent());
    CHECK(live.Reserve("workspace",512*MiB));
    live.ObserveMemAvailable(1800*MiB);CHECK(!live.urgent());
    auto delta=live.Reserve("delta",200*MiB);CHECK(delta);
    CHECK(!live.Reserve("exceeds.live.headroom",100*MiB));
    const auto before=live.reserved();
    CHECK(!live.Reconcile({*delta},{{"larger",300*MiB}}));CHECK(live.reserved()==before);
    live.ObserveMemAvailable(8192*MiB);CHECK(!live.Reserve("exceeds.startup.ceiling",1400*MiB));
    live.ObserveMemAvailable(1500*MiB);CHECK(live.urgent());CHECK(!live.Reserve("unsafe",1));
}
void transport_test(){
    CHECK(AsymmetricTransport::Select(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,2*MiB)==TransportMode::DMABUF_ZERO_COPY);
    CHECK(AsymmetricTransport::Select(TransferDirection::GPU_TO_HTP_WRITEBACK,786432)==TransportMode::STAGING_COPY);
    CHECK(AsymmetricTransport::Select(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,4*MiB,false)==TransportMode::STAGING_COPY);
    CHECK(!PolicyGuard::AllowOpenCL(2048,4));CHECK(PolicyGuard::AllowOpenCL(2048,16));CHECK(!PolicyGuard::AllowBatch(8,QoS::GREEN,false,true));CHECK(PolicyGuard::AllowBatch(8,QoS::GREEN,true,true));
    StagedResult x;CHECK(!AsymmetricTransport::PublishVisible(x,[]{return false;}));CHECK(!x.staging_visible);
}
void qos_test(){
    QoSMonitor q;ResourceSample s;CHECK(q.Update(s)==QoS::GREEN);s.now_ms=1;s.foreground_active=true;CHECK(q.Update(s)==QoS::YELLOW);
    s.now_ms=2;s.scroll_p95_ms=22.14;CHECK(q.Update(s)==QoS::RED);s.now_ms=3;s.scroll_p95_ms=11.07;s.foreground_active=false;CHECK(q.Update(s)==QoS::RED);s.now_ms=402;CHECK(q.Update(s)==QoS::RED);s.now_ms=403;CHECK(q.Update(s)==QoS::GREEN);
    s.now_ms=404;s.mem_available=1500*MiB;CHECK(q.Update(s)==QoS::URGENT);s.now_ms=405;s.mem_available=1900*MiB;CHECK(q.Update(s)==QoS::URGENT);s.now_ms=406;s.mem_available=2100*MiB;CHECK(q.Update(s)==QoS::URGENT);s.now_ms=806;CHECK(q.Update(s)==QoS::GREEN);
    s.now_ms=807;s.probe_known=false;CHECK(q.Update(s)==QoS::YELLOW);s.now_ms=808;s.probe_known=true;CHECK(q.Update(s)==QoS::YELLOW);s.now_ms=1058;CHECK(q.Update(s)==QoS::GREEN);
}
void preemption_test(){
    Rig r;for(unsigned i=0;i<4;++i)r.append(2);HiddenStatePool pool(32768,4096);auto probe=std::make_shared<MockProbe>();
    AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(r.p,probe),r.owner,pool);
    // Worker sees RED during the current dispatch; only that batch may finish.
    probe->on_execute=[&]{gpu.SetQoS(QoS::RED);};
    auto a=pool.Reserve(1);auto x=gpu.Submit(r.recover(0,1),*a).get();CHECK(x.commit==CommitStatus::Committed);
    auto b=pool.Reserve(1);auto y=gpu.Submit(r.recover(1,2),*b).get();CHECK(y.preempted);CHECK(probe->order.size()==1);CHECK(gpu.staged_seq()==1);
    gpu.SetQoS(QoS::URGENT);auto c=pool.Reserve(1);CHECK(gpu.Submit(r.recover(2,3),*c).get().preempted);CHECK(probe->workspace_releases>=1);CHECK(pool.Counts()[0]==8);
}
void agent_test(){
    AgentRuntimeAdapter a;AgentEvent e{"s","",1,1,100,AgentStage::PLANNING,AgentEventKind::StartRequest};CHECK(a.SubmitAgentEvent(e)==EventDisposition::Accepted);CHECK(a.SubmitAgentEvent(e)==EventDisposition::Duplicate);
    CHECK(a.SubmitAgentEvent({"s","call",1,2,200,AgentStage::TOOL_CALL,AgentEventKind::ToolIssued})==EventDisposition::Stale);
    CHECK(a.SubmitAgentEvent({"s","",1,2,200,AgentStage::TOOL_WAIT,AgentEventKind::StageChanged})==EventDisposition::Stale);
    e={"s","call",1,2,200,AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued};CHECK(a.SubmitAgentEvent(e)==EventDisposition::Accepted);a.PredictToolWindow(1200);
    for(const auto kind:{AgentEventKind::StageChanged,AgentEventKind::ToolReturned})
        CHECK(a.SubmitAgentEvent({"s","call",1,3,250,AgentStage::FINAL_RESPONSE,kind})==EventDisposition::Stale);
    CHECK(a.SubmitAgentEvent({"s","other",1,3,250,AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued})==EventDisposition::Stale);
    CHECK(a.SubmitAgentEvent({"s","",2,1,250,AgentStage::PLANNING,AgentEventKind::StartRequest})==EventDisposition::Stale);
    CHECK(a.stage()==AgentStage::TOOL_WAIT&&a.tool_deadline_known());
    e={"s","call",1,3,250,AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned};CHECK(a.SubmitAgentEvent(e)==EventDisposition::Accepted);CHECK(a.early_tool_return());CHECK(a.SubmitAgentEvent(e)==EventDisposition::Duplicate);
    e.revision=2;e.monotonic_us=210;CHECK(a.SubmitAgentEvent(e)==EventDisposition::Stale);e.turn_id=0;e.revision=8;CHECK(a.SubmitAgentEvent(e)==EventDisposition::Stale);
    e={"s","missing",1,4,300,AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned};CHECK(a.SubmitAgentEvent(e)==EventDisposition::Stale);
    CHECK(a.SubmitAgentEvent({"s","other",1,4,300,AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued,500})==EventDisposition::Accepted);
    CHECK(a.SubmitAgentEvent({"s","call",1,5,350,AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned})==EventDisposition::Stale);
    CHECK(a.SubmitAgentEvent({"s","",1,5,350,AgentStage::TOOL_WAIT,AgentEventKind::Cancel})==EventDisposition::Accepted);
    CHECK(!a.tool_deadline_known());
}
void debt_test(){
    SpanDebtQueue q;uint64_t id=0;for(unsigned i=0;i<20;++i)id=q.Register(i,2,4,1,ReadMode::STRICT_RECOVERY,0,400);
    CHECK(q.jobs().size()==2&&q.jobs()[0].end==16&&q.jobs()[1].end==20);q.SetDemand(false);CHECK(q.jobs()[0].state==DebtState::REUSE_DORMANT);CHECK(!q.Next(0,0));q.SetDemand(true);
    CHECK(q.Next(0,10)->begin==0);Throws([&]{q.Transition(id,DebtState::COMPLETED_EXACT);});
    const auto first=q.jobs()[0].id;q.Transition(first,DebtState::DISPATCHED_GPU);q.Transition(first,DebtState::READY_COALESCED);q.Transition(first,DebtState::DISPATCHED_HTP);q.Advance(first,4,true);CHECK(q.jobs()[0].begin==4);
    CHECK(!q.Next(0,1000));CHECK(q.Next(4,1000)->begin==4);q.Transition(first,DebtState::DISPATCHED_HTP);q.Advance(first,16,false);q.SetDemand(true);CHECK(q.jobs()[0].state==DebtState::READY_COALESCED);
    q.InvalidatePrefix(2);CHECK(q.pending_rounds()==0);
    SpanDebtQueue optional;auto old=optional.Register(0,2,4,1,ReadMode::BEST_AVAILABLE,0,1000);auto urgent=optional.Register(4,2,4,1,ReadMode::BEST_AVAILABLE,10,20);optional.SetDemand(true);CHECK(optional.Next(0,25)->id==urgent);optional.SetPriority(old,2000);CHECK(optional.Next(0,25)->id==old);
}
void session_test(){
    Rig r;InferenceSession s(r.owner,r.kv);auto out=s.AdvanceStep({"s",1,0},5,4,ReadMode::STRICT_RECOVERY);CHECK(out.status==StepStatus::Produced);
    auto repeated=s.AdvanceStep({"s",1,0},5,4,ReadMode::STRICT_RECOVERY);CHECK(repeated.commit_seq==out.commit_seq);CHECK(r.probe->order.size()==1&&s.committed_steps()==1);
    s.Cancel();CHECK(s.AdvanceStep({"s",1,1},5,4,ReadMode::STRICT_RECOVERY).status==StepStatus::Cancelled);
}
void replay_test(){auto p=profile();for(const auto & l:{"Idle","Steady-FG","Burst-FG"}) {
    auto a=RunReplay(p,"A",2,l),b=RunReplay(p,"A",5,l);CHECK(a.waste>b.waste);
    auto c=RunReplay(p,"B",2,l),d=RunReplay(p,"B",5,l),e=RunReplay(p,"C",5,l);CHECK(d.resume_stall_ms<c.resume_stall_ms);CHECK(e.resume_stall_ms>d.resume_stall_ms);CHECK(c.strict_pass&&d.strict_pass&&e.strict_pass);
}}
void faults_test(){
    {Rig r;r.append(2);
    for(auto fault:{MockFault::StaleGeneration,MockFault::PrefixMutation,MockFault::EarlyToolReturn,MockFault::EarlyVisibility}) {
        auto q=r.recover(0,1);r.probe->next_fault=fault;auto x=r.owner.Submit(q).get();CHECK(r.owner.Commit(x).get()!=CommitStatus::Committed);
        if(r.owner.Stats().circuit_open)CHECK(r.owner.Reset().get());
    }
    auto gp=std::make_shared<MockProbe>();HiddenStatePool pool(16384);AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(r.p,gp),r.owner,pool);
    for(auto fault:{MockFault::SyncFail,MockFault::Timeout}){gp->next_fault=fault;auto lease=pool.Reserve(r.kv.AcquireSnapshot().prefix_epoch);CHECK(gpu.Submit(r.recover(0,1),*lease).get().commit!=CommitStatus::Committed);}
    CHECK(gpu.circuit_open());auto lease=pool.Reserve(r.kv.AcquireSnapshot().prefix_epoch);CHECK(gpu.Submit(r.recover(0,1),*lease).get().preempted);
    }
    auto p=profile();CHECK(RunReplay(p,"B",5,"Idle",nullptr,0).strict_pass);CHECK(RunReplay(p,"B",5,"Idle",nullptr,1000).strict_pass);
}
void json_test(){
    auto j=Json::Parse("{\"text\":\"line\\n\\u4e2d\\ud83d\\ude00\",\"array\":[1,true,null]}");CHECK(Json::Parse(j.Dump()).at("text").string()==j.at("text").string());
    for(const char * bad:{"{\"a\":1,\"a\":2}","[01]","1 trailing","\"\\ud800\"","[NaN]","{\"a\":}"})Throws([&]{Json::Parse(bad);});
    std::ostringstream stream;TelemetryEmitter e(stream);e.Emit("quote\"",1,{{"value","a\nb"}});CHECK(Json::Parse(stream.str()).at("event_seq").number()==1);
}
void adapter_test(){
    {KvStore kv(4);std::thread::id called;LlamaCppHooks h;h.run=[&](const GraphRequest & r){called=std::this_thread::get_id();StagedResult x;x.request=r;x.staging_visible=true;return x;};h.reset=[](uint64_t){return true;};
    HtpOwner owner(std::make_unique<LlamaCppAdapter>(h),kv);GraphRequest r;r.tokens={1};CHECK(owner.Submit(kv.Freeze(r)).get().status==BackendStatus::OK);CHECK(called==owner.thread_id());
    r.recovery=true;r.r_begin=2;r.skip_tok_embd=true;r.skip_lm_head=false;r.hidden={1};CHECK(owner.Submit(kv.Freeze(r)).get().status==BackendStatus::SYNC_FAIL);
    }
    KvStore kv(4);LlamaCppHooks bad;bad.initialize=[]{throw std::runtime_error("init fault");};bad.run=[](const GraphRequest &){return StagedResult{};};bad.reset=[](uint64_t){return true;};
    Throws([&]{HtpOwner failed(std::make_unique<LlamaCppAdapter>(bad),kv);});
    auto p=profile();HtpOwner recovered(std::make_unique<MockHTPBackend>(p,std::make_shared<MockProbe>()),kv);
    HiddenStatePool pool(4096,4096);Throws([&]{AdrenoWorker failed(std::make_unique<LlamaCppAdapter>(bad,true),recovered,pool);});
}
void budgets_test(){
    Coordinator c(profile());RecoveryJob j;j.end=16;j.current_depth=2;j.expected_gain=100;AdmissionContext x;x.strict=true;CHECK(c.PlanRecovery(j,x).action==Affinity::HTP_REPAIR);
    x.strict=false;x.deep_demand=false;CHECK(c.PlanRecovery(j,x).action==Affinity::DROP_TO_REUSE);
    x.deep_demand=true;x.qos=QoS::RED;CHECK(c.PlanRecovery(j,x).action==Affinity::DEFER_HOLD);
    x.tool_wait=true;x.strict=true;x.need=RecoveryNeed::ToolDeadline;
    CHECK(c.PlanRecovery(j,x).action==Affinity::DEFER_HOLD);
    x.need=RecoveryNeed::BlockedRead;CHECK(c.PlanRecovery(j,x).action==Affinity::HTP_REPAIR);
    x.qos=QoS::URGENT;CHECK(c.PlanRecovery(j,x).action==Affinity::DEFER_HOLD);
    x.qos=QoS::GREEN;x.strict=false;x.need=RecoveryNeed::ToolDeadline;
    CHECK(c.PlanRecovery(j,x).batch==1);
    x.remaining_window_ms=10000;CHECK(c.PlanRecovery(j,x).batch>1);
    PolicyConfig shallow;shallow.fixed_output_depth=2;
    RouterInput protected_field;protected_field.stage=AgentStage::TOOL_CALL;protected_field.protect_output=true;
    CHECK(Coordinator(profile(),shallow).PlanStep(protected_field).target_out_depth==4);
    CHECK(c.EpochDue(0,false));CHECK(!c.EpochDue(19,false));CHECK(c.EpochDue(20,false));CHECK(c.EpochDue(21,true));
    CHECK(!FeatureFlags::Ablation(2).demand_admission&&!FeatureFlags::Ablation(2).resource_admission);CHECK(FeatureFlags::Ablation(3).demand_admission);CHECK(FeatureFlags::Ablation(4).resource_admission);
    DebtAwareChunkRouter router;const auto start=std::chrono::steady_clock::now();for(unsigned i=0;i<10000;++i)router.Decide(safe(i));auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();CHECK(elapsed/10000<0.5);
    const auto epoch_start=std::chrono::steady_clock::now();for(unsigned i=0;i<10000;++i)c.PlanRecovery(j,x);CHECK((std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-epoch_start).count()/10000<1.0));
}
void engine_test(){
    auto p=profile();RuntimeConfig config;config.capacity=64;config.hidden_pool_bytes=64*4096;
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    HeteroLoopRuntime runtime(p,std::make_unique<MockHTPBackend>(p,hp),std::make_unique<MockAdrenoBackend>(p,gp),config);
    CHECK(runtime.SubmitAgentEvent({"s","",1,1,0,AgentStage::PLANNING,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    CHECK(runtime.SubmitAgentEvent({"s","",1,2,1,AgentStage::FINAL_RESPONSE,AgentEventKind::StageChanged})==EventDisposition::Accepted);
    for(unsigned i=0;i<32;++i){auto in=safe(i);in.stage=AgentStage::FINAL_RESPONSE;CHECK(runtime.AdvanceStep(int32_t(20+i),in).status==StepStatus::Produced);}
    CHECK(runtime.committed_steps()==32);CHECK(runtime.pending_debt()>0);
    ReadContract c;c.end=32;CHECK(runtime.EnsureRead(c,0).action==BarrierAction::Blocked);CHECK(runtime.EnsureRead(c,120).action==BarrierAction::Pass);CHECK(runtime.committed_steps()==32);CHECK(runtime.pending_debt()==0); // replay never emits again
    ResourceSample s;s.mem_available=1500*MiB;s.now_ms=10;runtime.ObserveResources(s);CHECK(runtime.qos()==QoS::URGENT);CHECK(runtime.AdvanceStep(1,safe(32)).status==StepStatus::Blocked);
    runtime.Cancel();CHECK(runtime.AdvanceStep(1,safe(32)).status==StepStatus::Cancelled);
    CHECK(runtime.reserved_bytes()>0);
}
void length_batch_test(){
    CHECK(!PolicyGuard::AllowBatch(4,QoS::YELLOW,false,false,true));
    CHECK(PolicyGuard::AllowBatch(2,QoS::YELLOW,false,false,true));
    CHECK(!PolicyGuard::AllowBatch(2,QoS::YELLOW,false,false));
    CHECK(!PolicyGuard::AllowBatch(4,QoS::RED,true,false));
    CHECK(PolicyGuard::AllowBatch(8,QoS::GREEN,true,true));
    CHECK(!PolicyGuard::AllowBatch(8,QoS::YELLOW,true,true));
    Coordinator c(profile());
    RecoveryJob j;j.begin=0;j.end=8;j.current_depth=2;j.target_depth=4;j.expected_gain=20;
    AdmissionContext s_ctx;s_ctx.qos=QoS::GREEN;s_ctx.context_length=256;s_ctx.idle=true;s_ctx.allow_b8=false;
    AdmissionContext l_ctx=s_ctx;l_ctx.context_length=1536;
    const auto p_short=c.PlanRecovery(j,s_ctx),p_long=c.PlanRecovery(j,l_ctx);
    CHECK(p_short.action==Affinity::GPU_BACKFILL&&p_short.batch==4);
    CHECK(p_long.action==Affinity::GPU_BACKFILL&&p_long.batch<=4);
    CHECK(p_short.utility!=p_long.utility);
    AdmissionContext y_ctx=s_ctx;y_ctx.qos=QoS::YELLOW;y_ctx.idle=false;y_ctx.allow_b8=true;
    const auto p_yellow=c.PlanRecovery(j,y_ctx);
    CHECK(p_yellow.batch==1);
    AdmissionContext b8_ctx=s_ctx;b8_ctx.qos=QoS::GREEN;b8_ctx.idle=true;b8_ctx.allow_b8=true;
    const auto p_b8=c.PlanRecovery(j,b8_ctx);
    CHECK(p_b8.action==Affinity::GPU_BACKFILL&&p_b8.batch==8);
}
void router_r1_test(){
    auto make_in=[](unsigned pos,bool r1){
        RouterInput i=safe(pos);i.stage=AgentStage::TOOL_CALL;i.allow_r1_exit=r1;i.exit_risk={0.0,0.0,0.0,0.0};return i;
    };
    DebtAwareChunkRouter r2_only;
    for(unsigned i=0;i<16;++i)CHECK(r2_only.Decide(make_in(i,false)).target_out_depth==4);
    CHECK(r2_only.Decide(make_in(16,false)).target_out_depth==2);
    DebtAwareChunkRouter r1_enabled;
    for(unsigned i=0;i<16;++i)CHECK(r1_enabled.Decide(make_in(i,true)).target_out_depth==4);
    CHECK(r1_enabled.Decide(make_in(16,true)).target_out_depth==1);
    RouterInput final_zero=safe(16);final_zero.stage=AgentStage::FINAL_RESPONSE;final_zero.future_demand_probability=0.0;final_zero.exit_risk={0.0,0.0,0.0,0.0};
    DebtAwareChunkRouter fin;
    for(unsigned i=0;i<16;++i){auto in=safe(i);in.stage=AgentStage::FINAL_RESPONSE;in.future_demand_probability=0.0;fin.Decide(in);}
    const auto d_fin=fin.Decide(final_zero);
    CHECK(d_fin.target_out_depth==2&&d_fin.target_kv_depth==2);
    RuntimeConfig cfg;cfg.capacity=64;cfg.hidden_pool_bytes=64*4096;
    HeteroLoopRuntime rt(profile(),std::make_unique<MockHTPBackend>(profile(),std::make_shared<MockProbe>()),std::make_unique<MockAdrenoBackend>(profile(),std::make_shared<MockProbe>()),cfg);
    CHECK(rt.SubmitAgentEvent({"r1","",1,1,0,AgentStage::FINAL_RESPONSE,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    for(unsigned i=0;i<=16;++i){
        RouterInput in=safe(i);in.stage=AgentStage::FINAL_RESPONSE;in.future_demand_probability=0.0;in.exit_risk={0.0,0.0,0.0,0.0};
        CHECK(rt.AdvanceStep(int32_t(50+i),in).status==StepStatus::Produced);
    }
    CHECK(rt.pending_debt()==0);
    ReadContract rc;rc.end=17;rc.round=4;rc.mode=ReadMode::BEST_AVAILABLE;rc.low_risk_calibrated=true;
    CHECK(rt.EnsureRead(rc,0).action==BarrierAction::Pass);
}
void design_e2e_test(){
    auto p=profile();RuntimeConfig cfg;cfg.capacity=64;cfg.hidden_pool_bytes=64*4096;
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    HeteroLoopRuntime rt(p,std::make_unique<MockHTPBackend>(p,hp),std::make_unique<MockAdrenoBackend>(p,gp),cfg);
    CHECK(rt.SubmitAgentEvent({"e2e","",1,1,0,AgentStage::PLANNING,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    CHECK(rt.SubmitAgentEvent({"e2e","",1,2,1000,AgentStage::TOOL_CALL,AgentEventKind::StageChanged})==EventDisposition::Accepted);
    for(unsigned i=0;i<24;++i){
        RouterInput in=safe(i);in.stage=AgentStage::TOOL_CALL;in.allow_r1_exit=true;in.exit_risk={0.0,0.0,0.0,0.0};
        CHECK(rt.AdvanceStep(int32_t(100+i),in).status==StepStatus::Produced);
    }
    CHECK(rt.pending_debt()>0);
    ResourceSample rs;rs.now_ms=25;rs.foreground_active=false;rs.probe_known=true;
    rt.ObserveResources(rs);
    for(int attempt=0;attempt<50&&gp->order.empty();++attempt){
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        rt.Tick(30.0+attempt*20.0,true);
    }
    CHECK(!gp->order.empty());
    const auto snap=rt.snapshot();
    bool saw_gpu_fp16=false;
    for(unsigned i=0;i<24;++i)if(snap.slots[i][3].valid&&snap.slots[i][3].numeric==NumericClass::CROSS_BACKEND_FP16)saw_gpu_fp16=true;
    CHECK(saw_gpu_fp16);
    ResourceSample red=rs;red.now_ms=1200;red.foreground_active=true;red.scroll_p95_ms=22.14;
    rt.ObserveResources(red);CHECK(rt.qos()==QoS::RED);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    rt.Tick(1225,true);
    const size_t gpu_settled=gp->order.size();
    for(unsigned i=24;i<32;++i){
        RouterInput in=safe(i);in.stage=AgentStage::TOOL_CALL;in.allow_r1_exit=true;in.exit_risk={0.0,0.0,0.0,0.0};
        CHECK(rt.AdvanceStep(int32_t(100+i),in).status==StepStatus::Produced);
    }
    rt.Tick(1260,true);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    rt.Tick(1290,true);
    CHECK(gp->order.size()==gpu_settled);
    CHECK(rt.pending_debt()>0);
    CHECK(rt.SubmitAgentEvent({"e2e","t1",1,3,1295000,AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued})==EventDisposition::Accepted);
    CHECK(rt.SubmitAgentEvent({"e2e","t1",1,4,1300000,AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned})==EventDisposition::Accepted);
    ReadContract strict_rc;strict_rc.end=32;strict_rc.round=4;strict_rc.mode=ReadMode::STRICT_RECOVERY;
    CHECK(rt.EnsureRead(strict_rc,0).action==BarrierAction::Blocked);
    CHECK(rt.EnsureRead(strict_rc,120).action==BarrierAction::Pass);
    CHECK(rt.snapshot().exact_prefix[3]==32);
    CHECK(rt.pending_debt()==0);
    ResourceSample urg=red;urg.now_ms=1400;urg.mem_available=1500*MiB;
    rt.ObserveResources(urg);CHECK(rt.qos()==QoS::URGENT);
    CHECK(rt.AdvanceStep(999,safe(32)).status==StepStatus::Blocked);
    rt.Cancel();CHECK(rt.AdvanceStep(999,safe(32)).status==StepStatus::Cancelled);
}
int main(int argc,char ** argv){
    const std::map<std::string,std::function<void()>> tests={{"owner",owner_test},{"ordering",ordering_test},{"backpressure",backpressure_test},{"breaker",breaker_test},{"generation",generation_test},{"router",router_test},{"causality",causality_test},{"kv",kv_test},{"provenance",provenance_test},{"closure",closure_test},{"barrier",barrier_test},{"leases",leases_test},{"memory",memory_test},{"transport",transport_test},{"qos",qos_test},{"preemption",preemption_test},{"agent",agent_test},{"debt",debt_test},{"session",session_test},{"replay",replay_test},{"faults",faults_test},{"json",json_test},{"adapter",adapter_test},{"budgets",budgets_test},{"length_batch",length_batch_test},{"router_r1",router_r1_test},{"design_e2e",design_e2e_test}};
    try{if(argc!=2)throw std::invalid_argument("supply test name");if(std::string(argv[1])=="engine")engine_test();else tests.at(argv[1])();std::cout<<argv[1]<<": PASS\n";return 0;}catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
