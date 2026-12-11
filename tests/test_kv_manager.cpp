#include "runtime/kv_manager.h"
#include "runtime/adreno_worker.h"
#include "runtime/engine.h"
#include "platform/android/probes.h"
#include "backends/mock/mock_backend.h"
#include <chrono>
#include <functional>
#include <iostream>
#include <fstream>

using namespace heteroloop;
#define CHECK(x) do { if(!(x))throw std::runtime_error(std::string(__FILE__)+":"+std::to_string(__LINE__)+" " #x); } while(false)
template<class F> void Throws(F f){bool threw=false;try{f();}catch(const std::exception &){threw=true;}CHECK(threw);}
GraphRequest Decode(unsigned position=0,unsigned depth=4,uint64_t id=1) {
    GraphRequest r;r.id=id;r.begin=position;r.end=position+1;r.r_end=depth;r.tokens={int32_t(position+10)};return r;
}
StagedResult Result(const GraphRequest & r,unsigned width=4) {
    StagedResult x;x.request=r;x.staging_visible=true;
    for(const auto & s:r.target_set)x.slices.push_back({s.position,s.round,std::vector<uint16_t>(24*width,uint16_t(s.position*4+s.round))});
    return x;
}
void transactions() {
    KvManager kv(8);kv.BindWriter(std::this_thread::get_id());
    auto q=kv.Prepare(Decode());auto result=Result(q);
    CHECK(kv.Commit(result,1)==CommitStatus::Committed);
    CHECK(kv.Receipt(q)&&kv.Receipt(q)->commit_seq==1);
    const auto seq=kv.published_seq();CHECK(kv.Commit(result,1)==CommitStatus::Conflict);CHECK(kv.published_seq()==seq);
    KvManager other(8);other.BindWriter(std::this_thread::get_id());CHECK(other.Commit(result,1)==CommitStatus::Invalid);
    auto bad=Result(kv.Prepare(Decode(1)));bad.request.tokens[0]++;
    CHECK(kv.Commit(bad,1)==CommitStatus::Invalid);CHECK(kv.AcquireSnapshot().length==1);
    bad=Result(kv.Prepare(Decode(1)));bad.request.read_set.clear();CHECK(kv.Commit(bad,1)==CommitStatus::Invalid);
    bad=Result(kv.Prepare(Decode(1)));bad.slices.back().data.pop_back();CHECK(kv.Commit(bad,1)==CommitStatus::Invalid);
    bad=Result(kv.Prepare(Decode(1)));bad.staging_visible=false;CHECK(kv.Commit(bad,1)==CommitStatus::Conflict);
    CHECK(kv.Stats().pending==0);
    // Old global sequence numbers are legal when every actual dependency/target still matches.
    auto earlier=kv.Prepare(Decode(0));CHECK(kv.Commit(Result(kv.Prepare(Decode(1))),1)==CommitStatus::Committed);
    CHECK(kv.Commit(Result(earlier),1)==CommitStatus::Committed);
    CHECK(kv.Receipt(q)->commit_seq==1&&kv.published_seq()==3);
    auto stale=kv.Prepare(Decode(2));kv.InvalidatePrefix(1);CHECK(kv.Commit(Result(stale),1)==CommitStatus::Conflict);
    auto old_generation=kv.Prepare(Decode());CHECK(kv.Commit(Result(old_generation),2)==CommitStatus::StaleGeneration);
    CHECK(kv.Stats().committed==3);
    CHECK(kv.Commit(Result(Decode()),1)==CommitStatus::Invalid);
}
void read_contract() {
    KvManager kv(8);kv.BindWriter(std::this_thread::get_id());
    ReadContract c;c.round=2;auto view=kv.AcquireRead(Decode(0,2),c);CHECK(view.request);
    CHECK(kv.Commit(Result(*view.request),1)==CommitStatus::Committed);
    c.end=1;c.round=4;auto blocked=kv.AcquireRead(Decode(1),c);CHECK(!blocked.request&&blocked.decision.action==BarrierAction::Blocked);
    CHECK(kv.Stats().pending==0);
    CHECK(kv.Materialize(0,1,3));CHECK(kv.Materialize(0,1,4));
    c.mode=ReadMode::BEST_AVAILABLE;c.low_risk_calibrated=true;
    view=kv.AcquireRead(Decode(1),c);CHECK(view.request);
    // A source change after acquiring a read view must reject the entire result.
    CHECK(kv.Commit(Result(kv.Prepare(Decode(0,2))),1)==CommitStatus::Committed);
    CHECK(kv.Commit(Result(*view.request),1)==CommitStatus::Conflict);
    CHECK(kv.AcquireSnapshot().length==1);
    Throws([&]{kv.AcquireRead(Decode(1),ReadContract{});});
    c.prefix_epoch=2;CHECK(kv.CheckRead(c).action==BarrierAction::Conflict);
    kv.Close();CHECK(kv.CheckRead(c).action==BarrierAction::Blocked);CHECK(!kv.AcquireRead(Decode(),ReadContract{}).request);
    Throws([&]{kv.Prepare(Decode());});
}
void checkpoints() {
    KvManager kv(8);kv.BindWriter(std::this_thread::get_id());
    CHECK(kv.Commit(Result(kv.Prepare(Decode(0,2))),1)==CommitStatus::Committed);
    const auto slot=kv.AcquireSnapshot().slots[0][1];
    GraphRequest r;r.r_begin=2;r.recovery=true;r.skip_tok_embd=true;r.skip_lm_head=true;r.hidden={10,0,2,12};
    const std::vector<KvResumeBoundary> boundaries{{0,2,slot.version,slot.epoch}};
    Throws([&]{kv.Prepare(r);});
    Throws([&]{kv.PrepareRecovery(r,{});});
    CHECK(kv.Commit(Result(kv.Prepare(Decode(0,2))),1)==CommitStatus::Committed);
    // A still-valid R2 slot is insufficient: hidden was produced by an older R2 version.
    CHECK(strict_slot(kv.AcquireSnapshot().slots[0][1]));Throws([&]{kv.PrepareRecovery(r,boundaries);});
    auto fresh=boundaries;fresh[0].version=kv.AcquireSnapshot().slots[0][1].version;
    auto q=kv.PrepareRecovery(r,fresh);kv.InvalidatePrefix(0);
    CHECK(kv.Commit(Result(q),1)==CommitStatus::Conflict);Throws([&]{kv.PrepareRecovery(r,fresh);});
    r.r_begin=0;Throws([&]{kv.PrepareRecovery(r,fresh);});
}
void lifetime() {
    auto memory=std::make_shared<PhysicalMemoryLedger>();
    std::shared_ptr<const std::vector<KVSlice>> payload;
    {
        KvManager kv(8,4,memory,2);kv.BindWriter(std::this_thread::get_id());
        CHECK(kv.Commit(Result(kv.Prepare(Decode())),1)==CommitStatus::Committed);
        auto a=kv.Prepare(Decode(1)),b=kv.Prepare(Decode(1,4,2));
        CHECK(kv.Stats().pending==2);Throws([&]{kv.Prepare(Decode(1));});
        const auto charged=4*24*4*2;CHECK(memory->reserved()==2*charged);
        payload=a.snapshot_slices;const auto frozen=payload->front().data;
        CHECK(kv.Cancel(a));CHECK(!kv.Cancel(a));CHECK(kv.Commit(Result(a),1)==CommitStatus::Cancelled);
        b={};CHECK(kv.Stats().pending==0);CHECK(memory->reserved()==charged);
        auto replacement=kv.Prepare(Decode());auto result=Result(replacement);result.slices[0].data[0]=123;
        CHECK(kv.Commit(result,1)==CommitStatus::Committed);CHECK(payload->front().data==frozen);
        a={};CHECK(memory->reserved()==charged);
    }
    CHECK(memory->reserved()>0);payload.reset();CHECK(memory->reserved()==0);
    auto small=std::make_shared<PhysicalMemoryLedger>(8*1024*MiB,512);
    KvManager limited(8,4,small);limited.BindWriter(std::this_thread::get_id());
    CHECK(limited.Commit(Result(limited.Prepare(Decode())),1)==CommitStatus::Committed);
    Throws([&]{limited.Prepare(Decode(1));});CHECK(small->reserved()==0&&limited.Stats().pending==0);
    // Batch lease acquisition is atomic, including duplicate/previously in-flight inputs.
    HiddenStatePool pool(8192,4096);auto a=pool.Reserve(1),b=pool.Reserve(1);CHECK(a&&b);
    Throws([&]{pool.MarkInFlight(std::vector<HiddenLease>{*a,*a});});pool.Write(*a,{1});
    pool.MarkInFlight(*b);Throws([&]{pool.MarkInFlight(std::vector<HiddenLease>{*a,*b});});pool.Write(*a,{2});
    pool.Release(*a);pool.Release(*b);pool.CompleteFence(*b);CHECK(pool.Counts()[0]==2);
}
void cancel_race() {
    for(unsigned i=0;i<100;++i) {
        KvManager kv(2);kv.BindWriter(std::this_thread::get_id());auto q=kv.Prepare(Decode());auto result=Result(q);
        std::atomic<bool> start{false};bool cancelled=false;
        std::thread cancel([&]{while(!start.load(std::memory_order_acquire))std::this_thread::yield();cancelled=kv.Cancel(q);});
        start.store(true,std::memory_order_release);const auto status=kv.Commit(result,1);cancel.join();
        CHECK(status==(cancelled?CommitStatus::Cancelled:CommitStatus::Committed));
        CHECK(kv.AcquireSnapshot().length==(cancelled?0u:1u));CHECK(kv.Stats().pending==0);
    }
}
struct Gate {
    std::mutex mutex;std::condition_variable cv;bool entered=false,released=false;
    void Enter(){std::unique_lock<std::mutex> lock(mutex);entered=true;cv.notify_all();cv.wait(lock,[this]{return released;});}
    bool Wait(){std::unique_lock<std::mutex> lock(mutex);return cv.wait_for(lock,std::chrono::seconds(3),[this]{return entered;});}
    void Release(){std::lock_guard<std::mutex> lock(mutex);released=true;cv.notify_all();}
};
struct ReleaseGate {Gate & gate;~ReleaseGate(){gate.Release();}};
Profile GetProfile(){return Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/plk110_sm8850_ouro14_q4.json");}
void queued_cancel() {
    const auto profile=GetProfile();
    KvManager kv(8);auto probe=std::make_shared<MockProbe>();Gate gate;probe->on_execute=[&]{gate.Enter();};
    HtpOwner owner(std::make_unique<MockHTPBackend>(profile,probe),kv);ReleaseGate release{gate};
    auto blocking=Decode();blocking.device_generation=owner.generation();auto running=owner.Submit(kv.Prepare(blocking));
    CHECK(gate.Wait());auto q=Decode(0,4,99);q.device_generation=owner.generation();q=kv.Prepare(q);
    auto result=Result(q);auto queued=owner.Commit(result);
    CHECK(queued.wait_for(std::chrono::milliseconds(0))!=std::future_status::ready);
    CHECK(owner.CancelJob(99)==1);gate.Release();CHECK(running.get().status==BackendStatus::OK);
    CHECK(queued.get()==CommitStatus::Cancelled);CHECK(kv.AcquireSnapshot().length==0);
}
void gpu_cancel() {
    const auto profile=GetProfile();
    auto memory=std::make_shared<PhysicalMemoryLedger>();KvManager kv(8,4,memory);
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    HtpOwner owner(std::make_unique<MockHTPBackend>(profile,hp),kv);HiddenStatePool pool(4096,4096);Gate gate;
    auto seed=Decode(0,2);seed.device_generation=owner.generation();auto first=owner.Submit(kv.Prepare(seed)).get();
    CHECK(owner.Commit(first).get()==CommitStatus::Committed);const auto s=kv.AcquireSnapshot();
    GraphRequest r;r.id=77;r.device_generation=owner.generation();r.r_begin=2;r.recovery=true;r.skip_tok_embd=true;r.skip_lm_head=true;r.hidden=first.hidden;
    auto q=kv.PrepareRecovery(r,{{0,2,s.slots[0][1].version,s.prefix_epoch}});
    gp->on_execute=[&]{gate.Enter();};
    {
        AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(profile,gp),owner,pool);ReleaseGate release{gate};
        auto lease=pool.Reserve(1);CHECK(lease);pool.Write(*lease,r.hidden);auto future=gpu.Submit(std::move(q),*lease);
        CHECK(gate.Wait());gpu.Cancel(77);CHECK(kv.Stats().pending==0);
        CHECK(memory->reserved()>0);CHECK(!pool.Reserve(1));
        gate.Release();auto done=future.get();CHECK(done.commit==CommitStatus::Cancelled);CHECK(pool.Counts()[0]==1);
        CHECK(kv.AcquireSnapshot().exact_prefix[3]==0);
    }
    CHECK(memory->reserved()==0);
}
void gpu_backpressure() {
    const auto profile=GetProfile();
    KvManager kv(8);auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    HtpOwner owner(std::make_unique<MockHTPBackend>(profile,hp),kv);HiddenStatePool pool(4*4096,4096);Gate gate;
    gp->on_execute=[&]{gate.Enter();};
    AdrenoWorker gpu(std::make_unique<MockAdrenoBackend>(profile,gp),owner,pool,1);ReleaseGate release{gate};
    auto submit=[&](uint64_t id,unsigned count){auto q=Decode(0,4,id);q.device_generation=owner.generation();std::vector<HiddenLease> leases;
        for(unsigned i=0;i<count;++i){auto l=pool.Reserve(1);CHECK(l);leases.push_back(*l);}return gpu.Submit(kv.Prepare(q),std::move(leases));};
    auto first=submit(1,2);CHECK(gate.Wait());auto second=submit(2,1);auto rejected=submit(3,1);
    auto refusal=rejected.get();CHECK(refusal.staged.status==BackendStatus::BACKPRESSURE);CHECK(kv.IsCancelled(refusal.staged.request));
    CHECK(pool.Counts()[0]==1);gpu.Cancel(1);gpu.Cancel(2);gate.Release();
    CHECK(first.get().commit==CommitStatus::Cancelled);CHECK(second.get().commit==CommitStatus::Cancelled);CHECK(pool.Counts()[0]==4);
}
void thermal_stop() {
    const auto fixture=std::filesystem::u8path(HL_SOURCE_DIR)/"build/thermal-admission-fixture";
    for(const auto & zone:std::vector<std::pair<std::string,int>>{{"battery",32000},{"skin",32000},{"nsp0",40000}}){
        const auto path=fixture/("thermal_zone"+zone.first);std::filesystem::create_directories(path);
        std::ofstream(path/"type")<<zone.first;std::ofstream(path/"temp")<<zone.second;
    }
    {
        ThermalMonitor monitor{ThermalZoneReader(fixture)};const auto after=MonotonicMs();
        const auto fresh=monitor.WaitAfter(after);CHECK(fresh.sensor_complete&&fresh.monotonic_ms>after);
        CHECK(!monitor.WaitAfter(fresh.monotonic_ms,10).known);
        CHECK(monitor.WaitAfter(fresh.monotonic_ms).monotonic_ms>fresh.monotonic_ms);
    }
    ThermalAdmissionGuard gate;ThermalSample sample;sample.known=true;sample.sensor_complete=true;
    sample.android_status=0;sample.monotonic_ms=101;sample.celsius={{"battery",32},{"skin",32},{"NSPHMX0",40}};
    CHECK(gate.Allow(sample,102,100));CHECK(!gate.Allow(sample,102,101));
    sample.celsius["NSPHMX0"]=50;CHECK(!gate.Allow(sample,102,100)); // stale observation latched a pause
    sample.celsius["NSPHMX0"]=45;CHECK(gate.Allow(sample,102,100));
    sample.celsius["NSPHMX0"]=52;CHECK(!gate.Allow(sample,102,100));
    sample.celsius["NSPHMX0"]=48;CHECK(!gate.Allow(sample,102,100));
    sample.celsius["NSPHMX0"]=44;CHECK(gate.Allow(sample,102,100));
    sample.celsius.erase("battery");CHECK(!gate.Allow(sample,102,100));
    sample.celsius["battery"]=32;sample.android_status=2;CHECK(!gate.Allow(sample,102,100));
    const auto profile=GetProfile();auto hp=std::make_shared<MockProbe>();RuntimeConfig config;
    config.capacity=8;config.policy=PolicyConfig::Ablation(5);config.policy.fixed_output_depth=2;
    HeteroLoopRuntime rt(profile,std::make_unique<MockHTPBackend>(profile,hp),std::make_unique<MockAdrenoBackend>(profile,std::make_shared<MockProbe>()),config);
    CHECK(rt.AdvanceStep(1,{}).status==StepStatus::Produced);const auto submitted=hp->order.size();
    ResourceSample hot;hot.thermal=4;hot.now_ms=1;rt.ObserveResources(hot);
    CHECK(rt.qos()==QoS::URGENT);CHECK(rt.AdvanceStep(2,{}).status==StepStatus::Blocked);
    ReadContract read;read.end=1;CHECK(rt.EnsureRead(read,120).action==BarrierAction::Blocked);rt.Tick(2,true);
    CHECK(hp->order.size()==submitted);
    ResourceSample cool;cool.now_ms=1000;rt.ObserveResources(cool);cool.now_ms=1500;rt.ObserveResources(cool);
    rt.SetDeviceAdmission(false);CHECK(rt.AdvanceStep(2,{}).status==StepStatus::Blocked);
    rt.SetDeviceAdmission(true);CHECK(rt.EnsureRead(read,120).action==BarrierAction::Pass);
    Coordinator c(profile,PolicyConfig::Ablation(0));RouterInput in;in.qos=QoS::URGENT;CHECK(!c.PlanStep(in).decode_allowed);
    RecoveryJob job;job.end=1;AdmissionContext ctx;ctx.strict=true;ctx.qos=QoS::URGENT;CHECK(c.PlanRecovery(job,ctx).action==Affinity::DEFER_HOLD);
}
int main(int argc,char ** argv) {
    try{if(argc!=2)throw std::invalid_argument("test name");const std::string name=argv[1];
#define RUN(n) if(name==#n){n();std::cout<<name<<": PASS\n";return 0;}
        RUN(transactions) RUN(read_contract) RUN(checkpoints) RUN(lifetime) RUN(cancel_race) RUN(queued_cancel) RUN(gpu_cancel) RUN(gpu_backpressure) RUN(thermal_stop)
        throw std::invalid_argument("unknown test");
    }catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
