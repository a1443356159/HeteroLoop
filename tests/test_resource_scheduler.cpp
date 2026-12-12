#include "runtime/engine.h"
#include "runtime/cli_config.h"
#include "platform/android/frame_publisher.h"
#include "platform/android/probes.h"
#include "backends/mock/mock_backend.h"
#include <cmath>
#include <iostream>
#include <sstream>

using namespace heteroloop;
namespace {
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::to_string(__LINE__)+" " #x);}while(false)
template<class F> void rejects(F f){
    try{f();}catch(const std::exception &){return;}
    throw std::runtime_error("accepted invalid input");
}
Profile profile(){return Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/plk110_sm8850_ouro14_q4.json");}
void candidates(){
    PolicyConfig p;p.affinity_mode="gpu_only";p.yellow_gpu_penalty=0;
    RecoveryJob j;j.begin=1;j.end=5;j.current_depth=2;j.target_depth=4;j.expected_gain=100;
    AdmissionContext c;c.qos=QoS::GREEN;c.capture_snapshot=true;
    const uint64_t slice=4096*24*2;
    auto plan=[&]{return Coordinator(profile(),p,true).PlanRecovery(j,c);};
    CHECK(plan().batch==4);
    c.headroom_bytes=10*slice;
    auto a=plan();CHECK(a.batch==2&&a.memory_rejections==1&&a.snapshot_bytes==6*slice&&a.staging_bytes==4*slice);
    c.headroom_bytes=7*slice-1;
    CHECK(plan().action==Affinity::DEFER_HOLD&&plan().memory_rejections==3);
    c.headroom_bytes=1024*MiB;c.qos=QoS::YELLOW;
    CHECK(plan().batch==1);
    c.probe_known=true;CHECK(plan().batch==2);
    p.yellow_max_kv_mib=1.5;
    CHECK(plan().batch==1&&plan().traffic_rejections==1);
    p.yellow_max_kv_mib=0;p.yellow_max_batch_ms=45;
    CHECK(plan().batch==1&&plan().occupancy_rejections==1);
    c.resumable_tokens=0;
    CHECK(plan().action==Affinity::DEFER_HOLD&&plan().occupancy_rejections==2);
    c.need=RecoveryNeed::BlockedRead;
    CHECK(plan().action==Affinity::GPU_BACKFILL);
    c.secondary_available=false;CHECK(plan().action==Affinity::HTP_REPAIR&&plan().batch==1);
    c.headroom_bytes=0;CHECK(plan().action==Affinity::DEFER_HOLD);
    c.headroom_bytes=1024*MiB;c.qos=QoS::URGENT;CHECK(plan().action==Affinity::DEFER_HOLD);
    c.qos=QoS::RED;CHECK(plan().action==Affinity::HTP_REPAIR);
    c.need=RecoveryNeed::ToolDeadline;CHECK(plan().action==Affinity::DEFER_HOLD);
    c.qos=QoS::GREEN;c.secondary_available=true;c.remaining_window_ms=75;
    p.affinity_mode="bidirectional";c.htp_busy=true;
    CHECK(plan().action==Affinity::HTP_REPAIR&&plan().predicted_ms<=75);
    c.rho_htp=1.5;CHECK(plan().action==Affinity::GPU_BACKFILL&&plan().batch==1);
    c.qos=QoS::YELLOW;c.strict=true;c.rho_htp=1;
    CHECK(Coordinator(profile(),p).PlanRecovery(j,c).action==Affinity::DEFER_HOLD);
    p.resource_admission=false;CHECK(Coordinator(profile(),p).PlanRecovery(j,c).action==Affinity::HTP_REPAIR);
}
void memory(){
    PhysicalMemoryLedger m(1000,600,100);
    CHECK(m.headroom()==600);
    auto a=m.Reserve("a",100);CHECK(a&&m.headroom()==500);
    auto b=m.Reserve("b",200);CHECK(b&&m.headroom()==300);
    m.ObserveMemAvailable(150);CHECK(m.headroom()==50);
    m.Fence(*a);CHECK(m.headroom()==50);
    m.Release(*a,true);CHECK(m.headroom()==150);
    CHECK(!m.Reserve("large",151));
    auto c=m.Reserve("c",150);CHECK(c&&m.headroom()==0&&!m.urgent());
    m.ObserveMemAvailable(99);CHECK(m.urgent()&&m.headroom()==0);
    m.Release(*b,true);m.Release(*c,true);CHECK(m.headroom()==0);
}
void tail(){
    auto p=PolicyConfig::Load(std::string(HL_SOURCE_DIR)+"/configs/resource_slo_example.json");
    ResourceSample s;QoSMonitor monitor(p);
    CHECK(monitor.Update(s)==QoS::YELLOW);
    s.tail_known=true;s.frame_count=100;s.scroll_p99_ms=35;s.webgl_p99_ms=23;
    CHECK(monitor.Update(s)==QoS::RED&&std::string(monitor.reason())=="frame_p99");
    s.scroll_p99_ms=12;s.jank_ratio=0.1;
    CHECK(monitor.Update(s)==QoS::RED&&std::string(monitor.reason())=="frame_jank");
    s.low_memory=true;CHECK(monitor.Update(s)==QoS::URGENT);
    s.low_memory=false;s.jank_ratio=0;s.now_ms=1;CHECK(monitor.Update(s)==QoS::URGENT);
    s.now_ms+=p.cooldown_red_ms;CHECK(monitor.Update(s)==QoS::GREEN);
    s.now_ms=NAN;rejects([&]{monitor.Update(s);});
    s.now_ms=402;s.rho_htp=-1;CHECK(monitor.Update(s)==QoS::YELLOW);
}
void publisher(){
    FramePublisher pub(16,1000);ForegroundFrameProbe receiver(100);HtpInflationTracker h(profile());
    ProcMemSample m;m.mem_known=true;m.mem_available=8*1024*MiB;
    ThermalSample t;t.known=true;t.sensor_complete=true;
    CHECK(pub.Packet(10,true).empty());
    for(unsigned i=0;i<100;++i)CHECK(pub.OnFrame(FrameSource::Scroll,i*9));
    CHECK(!pub.OnFrame(FrameSource::Scroll,891));
    CHECK(pub.OnFrame(FrameSource::Scroll,931)); // 99 short intervals + one long
    CHECK(pub.OnFrame(FrameSource::WebGL,909)&&pub.OnFrame(FrameSource::WebGL,930));
    const auto packet=pub.Packet(932,true);
    CHECK(receiver.Receive(packet,932));
    const auto s=receiver.Sample(933,m,t,h);
    CHECK(s.tail_known&&s.frame_count==101&&s.scroll_p95_ms==9&&s.scroll_p99_ms==9);
    CHECK(s.webgl_p99_ms==21&&std::abs(s.jank_ratio-2.0/101)<1e-9);
    CHECK(!receiver.Sample(1032,m,t,h).tail_known);
    for(const auto & key:{"scroll_p99_ms","jank_count","frame_count","jank_threshold_ms"}){
        auto bad=Json::Parse(packet).object();bad[key]=-1;
        CHECK(!receiver.Receive(Json(bad).Dump(),933));
    }
#if defined(__unix__) || defined(__ANDROID__)
    const std::string path="hl-frame-test.sock";std::string error;
    CHECK(receiver.Open(path,error));CHECK(pub.Publish(path,933,true));receiver.Poll(934);
    CHECK(receiver.Sample(934,m,t,h).frame_count==101);
#endif
    pub.Pause(FrameSource::WebGL);pub.Pause(FrameSource::Scroll);
    CHECK(pub.Packet(940,true).empty()&&receiver.Receive(pub.Packet(940,false),940));
    CHECK(!receiver.Sample(940,m,t,h).foreground_active);
}
void coverage(){
    FrameCoverage stats;ResourceSample s;
    stats.Observe(s);CHECK(stats.Summary().at("paired_tail_fraction").is_null());
    s.now_ms=100;s.foreground_active=true;s.foreground_timestamp_ms=90;s.probe_known=false;
    stats.Observe(s);stats.Observe(s);
    CHECK(stats.Summary().at("evidence").string()=="no_matched_feedback");
    s.probe_known=true;stats.Observe(s);
    CHECK(stats.Summary().at("evidence").string()=="paired_p95_only");
    s.foreground_timestamp_ms=100;s.tail_known=true;s.frame_count=100;
    stats.Observe(s);stats.Observe(s);
    auto summary=stats.Summary();
    CHECK(summary.at("active_windows").number()==2&&summary.at("paired_windows").number()==2);
    CHECK(summary.at("paired_tail_windows").number()==1&&summary.at("paired_tail_fraction").number()==0.5);
    CHECK(!summary.at("slo_acceptance_signed").boolean());
}
const Json::Object hashes={{"ouro-q4.gguf",std::string(64,'a')},{"heteroloop_android_cli",std::string(64,'b')},
    {"lib/libggml-htp-v81.so",std::string(64,'c')}};
const Json manifest=Json::Object{{"status","pass"},{"package_sha256",hashes}};
Json::Object baseline(){
    Json::Object shape={{"padded_length",32},{"first_depth",2},{"depth",3},{"features","current"},
        {"samples_ms",Json::Array{1,9,10,11,100}}};
    return {{"schema_version",1},{"device","PLK110"},{"capacity",512},{"graph_cache_enabled",true},
        {"uncontended",true},{"metric","graph_compute_ms"},{"sha256",hashes},{"shapes",Json::Array{shape}}};
}
void inflation(){
    HtpInflationTracker h(profile());
    for(const auto & key:{"uncontended","capacity","metric","sha256","shapes"}){
        auto bad=baseline();bad[key]=false;
        rejects([&]{h.LoadClean(bad,manifest,512,true);});
    }
    auto bad=baseline();auto wrong=hashes;wrong["ouro-q4.gguf"]=std::string(64,'d');bad["sha256"]=wrong;
    rejects([&]{h.LoadClean(bad,manifest,512,true);});
    h.LoadClean(baseline(),manifest,512,true);
    StagedResult x;x.request.r_end=3;x.request.export_features=x.request.current_round_features=true;
    x.request.export_attention_probe=false;x.graph_compute_ms=13;x.elapsed_ms=200;
    CHECK(h.ObserveDecode(x,2,50,100)&&std::abs(h.RecentRho(60,100)-1.3)<1e-9);
    CHECK(std::isnan(h.RecentRho(151,100)));
    CHECK(!h.ObserveDecode(x,1,152,100)&&!h.known());
    x.reference_domain=ReferenceDomain::CUDA;CHECK(!h.ObserveDecode(x,2,160,100));
    const std::vector<std::string> args={"cli","--model","ouro-q4.gguf","--prompt-file","p","--htp-baseline","base.json"};
    CHECK(ParseCli(args,CliTarget::Android).htp_baseline=="base.json");
    rejects([&]{ParseCli(args,CliTarget::Cuda);});
}
void feedback(){
    HtpInflationTracker h(profile());h.LoadClean(baseline(),manifest,512,true);
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    hp->transform_result=[](const GraphRequest & r,StagedResult & x){
        x.graph_compute_ms=r.r_end==2?9:5;x.features.logits_entropy=r.r_end==2?10:0.1;
    };
    RuntimeConfig c;c.capacity=512;c.token_exit.enabled=true;c.token_exit.min_depth=2;c.token_exit.signals="logits";
    unsigned seen=0;c.observe_decode=[&](const StagedResult & x,unsigned first){
        CHECK(h.ObserveDecode(x,first,50,100));++seen;
    };
    HeteroLoopRuntime rt(profile(),std::make_unique<MockHTPBackend>(profile(),hp),std::make_unique<MockAdrenoBackend>(profile(),gp),c);
    rt.SubmitAgentEvent({"fg","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest});
    CHECK(rt.AdvanceStep(3,{}).status==StepStatus::Produced&&seen==1);
    CHECK(std::abs(h.rho()-1.4)<1e-9);
    ResourceSample s;s.now_ms=51;s.rho_htp=h.rho();rt.ObserveResources(s);
    CHECK(rt.qos()==QoS::RED&&rt.FinishMeasurements().background_primary==0);
}
void runtime(){
    RuntimeConfig c;c.capacity=32;c.words_per_layer=4;c.hidden_pool_bytes=8192;
    c.capture_device_snapshots=true;c.policy.fixed_output_depth=2;c.policy.timing_policy="on_demand";
    auto memory=std::make_shared<PhysicalMemoryLedger>();c.physical_memory=memory;
    std::ostringstream log;TelemetryEmitter telemetry(log);c.telemetry=&telemetry;
    HeteroLoopRuntime rt(profile(),std::make_unique<MockHTPBackend>(profile(),std::make_shared<MockProbe>()),
        std::make_unique<MockAdrenoBackend>(profile(),std::make_shared<MockProbe>()),c);
    rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest});
    CHECK(rt.AdvanceStep(12,{}).status==StepStatus::Produced);
    const auto initial=memory->reserved();
    ResourceSample s;s.now_ms=1;s.mem_available=1536*MiB+575;rt.ObserveResources(s);
    CHECK(rt.QueueTargets({{0,4}},1));CHECK(rt.FinishMeasurements().background_primary==0);
    CHECK(log.str().find("memory_budget")!=std::string::npos);
    CHECK(!rt.EnsureTargets({{0,4}},1)&&rt.pending_debt()==2);
    s.now_ms=2;s.mem_available=8192*MiB;rt.ObserveResources(s);
    CHECK(rt.FinishMeasurements().background_primary==2&&rt.snapshot().exact_prefix[3]==1);
    CHECK(memory->reserved()==initial&&memory->peak()>=initial+576);
}
void boundaries(){
    for(auto mode:{"best_available","bounded","fixed_lag"}){
        RuntimeConfig c;c.capacity=2;c.policy.barrier_mode_override=mode;
        c.policy.chunk_size=1;c.policy.hysteresis_calm_window=0;c.policy.hetero_repair=false;
        auto hp=std::make_shared<MockProbe>();
        HeteroLoopRuntime rt(profile(),std::make_unique<MockHTPBackend>(profile(),hp),
            std::make_unique<MockAdrenoBackend>(profile(),std::make_shared<MockProbe>()),c);
        AgentEvent start{"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest};
        CHECK(rt.SubmitAgentEvent(start)==EventDisposition::Accepted);
        RouterInput in;in.features.valid=in.features.calibrated_low_risk=true;in.overlap=1;in.exit_risk={0,0,0,0};
        CHECK(rt.AdvanceStep(1,in).result.request.r_end==2);
        rt.Tick(2.0005,true);
        CHECK(rt.SubmitAgentEvent(start)==EventDisposition::Duplicate);
        AgentEvent issued{"r","c",1,2,1000,AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued};
        CHECK(rt.SubmitAgentEvent(issued)==EventDisposition::Stale);
        issued.monotonic_us=2000;CHECK(rt.SubmitAgentEvent(issued)==EventDisposition::Accepted);
        rejects([&]{rt.Tick(NAN,true);});rejects([&]{rt.Tick(1,true);});
        ResourceSample old;old.now_ms=1;old.low_memory=true;rejects([&]{rt.ObserveResources(old);});
        CHECK(rt.qos()!=QoS::URGENT);
        CHECK(rt.SubmitAgentEvent({"r","",1,3,3000,AgentStage::FINAL_RESPONSE,AgentEventKind::StageChanged})==EventDisposition::Stale);
        CHECK(rt.AdvanceStep(2,in).status==StepStatus::Blocked&&hp->order.size()==1);
        CHECK(rt.SubmitAgentEvent({"r","c",1,3,3000,AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned})==EventDisposition::Accepted);
        // A previous low-risk observation cannot authorize shallow copies
        // for the tool result, even under an approximate diagnostic policy.
        CHECK(rt.AdvanceStep(2,in).status==StepStatus::Blocked&&hp->order.size()==1);
        ReadContract read;read.end=1;read.mode=ReadMode::BEST_AVAILABLE;read.low_risk_calibrated=true;
        CHECK(rt.EnsureRead(read,0).action==BarrierAction::Blocked);
        CHECK(rt.EnsureRead(read,120).action==BarrierAction::Pass&&rt.snapshot().exact_prefix[3]==1);
        CHECK(rt.AdvanceStep(2,in).result.request.r_end==4&&rt.committed_steps()==2);
        CHECK(rt.AdvanceStep(3,in).status==StepStatus::Blocked&&hp->order.size()==3);
    }
}
void expiry(){
    for(bool timeout:{false,true}){
        RuntimeConfig c;c.capacity=8;c.policy.fixed_output_depth=2;c.policy.timing_policy="on_demand";
        auto hp=std::make_shared<MockProbe>();
        auto primary=std::make_unique<MockHTPBackend>(profile(),hp);
        std::promise<void> started,release;
        auto ready=started.get_future(),resume=release.get_future();
        std::atomic<bool> hold{false};std::atomic<unsigned> clock{0};
        primary->ConfigureAdmission(std::make_shared<DeviceAdmission>([&](double after){
            if(hold.exchange(false)){
                started.set_value();
                if(resume.wait_for(std::chrono::seconds(3))!=std::future_status::ready)throw std::runtime_error("probe hold timeout");
            }
            DeviceSafetySample s;s.complete=true;s.status=0;s.timestamp_ms=after+0.5;
            s.battery=32;s.skin=33;s.nsp=40;s.mem_available=8*1024*MiB;return s;
        },[&]{return double(++clock);}),"test");
        HeteroLoopRuntime rt(profile(),std::move(primary),std::make_unique<MockAdrenoBackend>(profile(),std::make_shared<MockProbe>()),c);
        CHECK(rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
        CHECK(rt.AdvanceStep(1,{}).status==StepStatus::Produced);
        ResourceSample red;red.now_ms=1;red.scroll_p95_ms=55;rt.ObserveResources(red);
        CHECK(rt.qos()==QoS::RED);const auto initial=rt.reserved_bytes();
        hold=true;ReadContract read;read.end=1;
        CHECK(rt.EnsureRead(read,0).action==BarrierAction::Blocked);
        CHECK(ready.wait_for(std::chrono::seconds(2))==std::future_status::ready);
        if(timeout){
            rt.SetDeviceAdmission(false);
            CHECK(rt.EnsureRead(read,1000).action==BarrierAction::StrictTimeout);
            rt.SetDeviceAdmission(true);
        }else CHECK(rt.SubmitAgentEvent({"r","c",1,2,2000,AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued})==EventDisposition::Accepted);
        release.set_value();rt.FinishMeasurements();rt.Tick(3,true);
        CHECK(rt.FinishMeasurements().background_primary==0&&hp->order.size()==1&&rt.reserved_bytes()==initial);
        CHECK(rt.EnsureRead(read,120).action==BarrierAction::Pass&&rt.snapshot().exact_prefix[3]==1);
    }
}
void revocation(){
    // Hold the selected worker inside the device probe, then change QoS.
    // After the hold clears the old optional graph must never start.
    for(const bool secondary:{false,true})for(const bool red:{false,true}){
        RuntimeConfig c;c.capacity=32;c.hidden_pool_bytes=8192;
        std::ostringstream events;TelemetryEmitter telemetry(events);c.telemetry=&telemetry;
        c.policy.fixed_output_depth=2;c.policy.timing_policy="on_demand";
        c.policy.affinity_mode=secondary?"gpu_only":"htp_only";
        c.policy.yellow_max_batch_ms=1;c.policy.cooldown_red_ms=c.policy.cooldown_yellow_ms=0;
        auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
        auto primary=std::make_unique<MockBackend>(profile(),false,hp,4,ReferenceDomain::CUDA,true);
        auto background=std::make_unique<MockBackend>(profile(),true,gp,4,ReferenceDomain::CUDA,true);
        std::promise<void> started,release;
        auto ready=started.get_future(),resume=release.get_future();
        std::atomic<bool> hold{false};
        std::atomic<unsigned> clock{0};
        auto gate=std::make_shared<DeviceAdmission>([&](double after){
            if(hold.exchange(false)){
                started.set_value();
                if(resume.wait_for(std::chrono::seconds(3))!=std::future_status::ready)throw std::runtime_error("probe hold timeout");
            }
            DeviceSafetySample s;s.complete=true;s.status=0;s.timestamp_ms=after+0.5;
            s.battery=32;s.skin=33;s.nsp=40;s.mem_available=8*1024*MiB;return s;
        },[&]{return double(++clock);});
        (secondary?background:primary)->ConfigureAdmission(gate,"test");
        HeteroLoopRuntime rt(profile(),std::move(primary),std::move(background),c);
        rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest});
        CHECK(rt.AdvanceStep(5,{}).status==StepStatus::Produced);
        const auto initial=rt.reserved_bytes();hold=true;
        CHECK(rt.QueueTargets({{0,4}},1));
        CHECK(ready.wait_for(std::chrono::seconds(2))==std::future_status::ready);
        ResourceSample busy;busy.now_ms=1;busy.foreground_active=true;
        if(red)busy.scroll_p95_ms=50;
        rt.ObserveResources(busy);release.set_value();
        const auto work=rt.FinishMeasurements();
        if(red){
            CHECK(events.str().find("stop_dispatch_ms")!=std::string::npos);
            CHECK(events.str().find("drain_observed_ms")!=std::string::npos);
        }
        CHECK(work.background_primary==0&&work.background_secondary==0);
        CHECK(hp->order.size()==1&&gp->order.empty()&&rt.reserved_bytes()==initial);
        CHECK(rt.pending_debt()==2&&rt.checkpoint_count()==1);
        ResourceSample idle;idle.now_ms=2;rt.ObserveResources(idle);rt.FinishMeasurements();
        CHECK(rt.snapshot().exact_prefix[3]==1&&rt.pending_debt()==0&&rt.checkpoint_count()==0);
    }
}
void unknown(){
    for(bool secondary:{false,true}){
        RuntimeConfig c;c.capacity=32;c.policy.fixed_output_depth=2;c.policy.timing_policy="on_demand";
        c.policy.affinity_mode=secondary?"gpu_only":"htp_only";
        auto primary=std::make_unique<MockBackend>(profile(),false,std::make_shared<MockProbe>(),4,ReferenceDomain::CUDA,true);
        auto background=std::make_unique<MockBackend>(profile(),true,std::make_shared<MockProbe>(),4,ReferenceDomain::CUDA,true);
        HeteroLoopRuntime rt(profile(),std::move(primary),std::move(background),c);
        rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest});
        for(int token:{11,12,13,14})CHECK(rt.AdvanceStep(token,{}).status==StepStatus::Produced);
        ResourceSample s;s.now_ms=1;s.probe_known=false;rt.ObserveResources(s);
        CHECK(rt.QueueTargets({{3,4}},1));rt.FinishMeasurements();
        CHECK(rt.qos()==QoS::YELLOW&&rt.snapshot().exact_prefix[3]==1);
        rt.Tick(2,true);rt.FinishMeasurements();CHECK(rt.snapshot().exact_prefix[3]==1);
        rt.Tick(1+c.policy.yellow_batch_gap_ms,true);rt.FinishMeasurements();
        CHECK(rt.snapshot().exact_prefix[3]==2);
    }
}
}
int main(int argc,char ** argv){
    try{
        if(argc!=2)throw std::invalid_argument("test name");
        const std::map<std::string,void(*)()> tests={{"candidates",candidates},{"memory",memory},{"tail",tail},
            {"publisher",publisher},{"inflation",inflation},{"feedback",feedback},{"runtime",runtime},{"revocation",revocation},
            {"coverage",coverage},{"unknown",unknown},{"boundaries",boundaries},{"expiry",expiry}};
        tests.at(argv[1])();return 0;
    }catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
