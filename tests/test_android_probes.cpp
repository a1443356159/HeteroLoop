#include "runtime/kv_store.h"
#include "platform/android/probes.h"
#include "platform/sm8850/device_factory.h"
#include "platform/sm8850/asymmetric_transfer_driver.h"
#include "runtime/cli_config.h"
#include "runtime/kv_store.h"
#include "runtime/htp_owner.h"
#include "runtime/engine.h"
#include "runtime/generation.h"
#include "backends/mock/mock_backend.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <atomic>
#include <algorithm>
using namespace heteroloop;
namespace {
unsigned assertions=0;
void check(bool ok){++assertions;if(!ok)throw std::runtime_error("assertion "+std::to_string(assertions)+" failed");}
template<class F> void rejects(F f){bool threw=false;try{f();}catch(const std::exception &){threw=true;}check(threw);}
Profile profile(){return Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/plk110_sm8850_ouro14_q4.json");}
struct Fixture {
    std::filesystem::path root;
    explicit Fixture(const std::string & name){root=std::filesystem::u8path(HL_SOURCE_DIR)/"build"/("android-fixture-"+name);std::filesystem::create_directories(root);}
    void write(const std::string & name,const std::string & text){const auto p=root/name;std::filesystem::create_directories(p.parent_path());std::ofstream f(p);f<<text;if(!f)throw std::runtime_error("fixture write failed");}
};
std::string packet(double ts,bool active=false,double scroll=10,double webgl=20){return Json(Json::Object{{"v",1},{"monotonic_ms",ts},{"foreground_active",active},{"scroll_p95_ms",scroll},{"webgl_p95_ms",webgl}}).Dump();}
void proc_mem(){Fixture f("proc");f.write("meminfo","MemTotal: 1234567 kB\nMemAvailable: 8388608 kB\n");f.write("self/smaps_rollup","004000-008000 [rollup]\nRss: 1024 kB\nPss: 512 kB\nPrivate_Dirty: 256 kB\n");
    auto s=ProcMemReader(f.root).Read();check(s.mem_known&&s.smaps_known);check(s.mem_available==8192*MiB);check(s.rss==MiB&&s.pss==MiB/2&&s.private_dirty==MiB/4);
    f.write("meminfo","MemAvailable: -1 kB\nMemAvailable: 18446744073709551616 kB\n");f.write("self/smaps_rollup","Pss: 12 bytes\nRss: 1 kB\n");s=ProcMemReader(f.root).Read();check(!s.mem_known&&!s.smaps_known);check(!ProcMemReader(f.root/"absent").Read().mem_known);
    f.write("meminfo","MemAvailable: 0 kB\n");check(ProcMemReader(f.root).Read().mem_known);
}
void thermal_zones(){Fixture f("thermal");f.write("thermal_zone7/type","skin-therm\n");f.write("thermal_zone7/temp","47000\n");f.write("thermal_zone20/type","battery\n");f.write("thermal_zone20/temp","39000\n");f.write("thermal_zone89/type","NSP0\n");f.write("thermal_zone89/temp","82000\n");
    ThermalZoneReader reader(f.root);auto t=reader.Read();check(t.known&&t.sensor_complete&&t.level==4&&t.celsius.size()==3);check(t.celsius.at("NSP0")==82);
    check(reader.Read(5).level==5);check(reader.Read(7).level==4);
    f.write("thermal_zone7/temp","nan\n");f.write("thermal_zone20/temp","-90000\n");f.write("thermal_zone89/temp","bad\n");check(!reader.Read().known);check(reader.Read(0).known&&!reader.Read(0).sensor_complete);
    f.write("thermal_zone20/temp","420\n");ThermalZoneReader custom(f.root,{{"battery",35,38,40,42,10}});check(custom.Read().level==4);
    rejects([&]{ThermalZoneReader bad(f.root,{{"skin",40,30,20,10,1000}});});
}
void thermal_hal(){
    ThermalZoneReader reader;
    const auto dump=std::string("Thermal Status: 0\nCached temperatures:\nTemperature{mValue=99, mType=9, mName=skin}\nCurrent temperatures from HAL:\n")+
        "Temperature{mValue=32, mType=2, mName=battery}\nTemperature{mValue=30, mType=3, mName=skin}\n"+
        "Temperature{mValue=61, mType=9, mName=nsp7}\nCurrent cooling devices from HAL:\nTemperature{mValue=100, mType=9, mName=skin}";
    const auto t=reader.FromHalDump(dump);check(t.known&&t.sensor_complete&&t.android_status==0&&t.level==4);
    ResourceSample pressure;pressure.thermal=t.level;pressure.probe_known=false;check(QoSMonitor{}.Update(pressure)==QoS::URGENT);
    check(t.celsius.at("skin")==30&&t.celsius.at("nsp7")==61&&t.source=="thermalservice");
    check(reader.FromHalDump("Thermal Status: 0\nCached temperatures:\nTemperature{mValue=30, mType=3, mName=skin}").celsius.empty());
    const auto partial=reader.FromHalDump("Thermal Status: 0\nCurrent temperatures from HAL:\nTemperature{mValue=30, mType=3, mName=skin}");
    check(partial.known&&!partial.sensor_complete);
    check(!reader.FromHalDump("unreadable").known);
}
void htp_inflation(){HtpInflationTracker h(profile());check(!h.known()&&std::isnan(h.rho()));check(!h.Observe(512,20));check(h.Calibrate(512,profile().HtpRound(512)));check(std::isnan(h.rho()));
    for(double r:{1.0,1.1,1.2,1.3,1.4}){check(h.Observe(512,profile().HtpRound(512)*r));}
    check(std::abs(h.rho()-1.2)<1e-9);
    check(h.Observe(512,profile().HtpRound(512)*2));check(std::abs(h.rho()-1.3)<1e-9);
    check(!h.Observe(2048,30)&&!h.known());check(h.Calibrate(2048,profile().HtpRound(2048)));check(h.Observe(2048,profile().HtpRound(2048)*4,4));check(std::abs(h.rho()-1)<1e-9);
    check(!h.Calibrate(0,1)&&!h.Calibrate(2049,1)&&!h.Calibrate(512,0));check(!h.Observe(512,-1)&&!h.Observe(512,1,0));
}
void frame_packets(){ForegroundFrameProbe f(100);HtpInflationTracker h(profile());h.Calibrate(512,20);h.Observe(512,20);ProcMemSample m;m.mem_known=true;m.mem_available=8192*MiB;ThermalSample t;t.known=true;t.sensor_complete=true;
    check(!f.Sample(0,m,t,h).probe_known);check(f.Receive(packet(100),100));check(f.Sample(150,m,t,h).probe_known);check(f.Sample(150,m,t,h).foreground_timestamp_ms==100);check(!f.Sample(201,m,t,h).probe_known);
    for(const auto & p:{std::string("{"),std::string("{}"),std::string(4097,'x'),packet(300),packet(100,false,-1),packet(100,false,1,60001),std::string("{\"v\":1,\"monotonic_ms\":100,\"foreground_active\":1,\"scroll_p95_ms\":1,\"webgl_p95_ms\":1}")}){check(!f.Receive(p,200));check(!f.Sample(200,m,t,h).probe_known);}
    check(f.Receive(packet(210,true),210));check(f.Sample(210,m,t,h).foreground_active);check(!f.Receive(packet(209),210));check(!f.Sample(210,m,t,h).probe_known);
    check(!f.Receive(packet(10),-1));rejects([]{ForegroundFrameProbe f(0);});
}
void frame_qos(){ForegroundFrameProbe f(100);HtpInflationTracker h(profile());ProcMemSample m;m.mem_known=true;m.mem_available=8192*MiB;ThermalSample t;t.known=true;t.sensor_complete=true;
    f.Receive(packet(0),0);check(QoSMonitor{}.Update(f.Sample(0,m,t,h))==QoS::YELLOW);
    h.Calibrate(512,20);h.Observe(512,20);check(QoSMonitor{}.Update(f.Sample(0,m,t,h))==QoS::GREEN);
    check(QoSMonitor{}.Update(f.Sample(101,m,t,h))==QoS::YELLOW);
    f.Receive("malformed",102);check(QoSMonitor{}.Update(f.Sample(102,m,t,h))==QoS::YELLOW);
    f.Receive(packet(103,true,30),103);check(QoSMonitor{}.Update(f.Sample(103,m,t,h))==QoS::RED);
    t.level=4;check(QoSMonitor{}.Update(f.Sample(103,m,t,h))==QoS::URGENT);
    t.level=0;m.mem_known=false;check(QoSMonitor{}.Update(f.Sample(103,m,t,h))==QoS::URGENT);
}
void probe_sampler(){std::atomic<unsigned> count{0};ProbeSamplerThread sampler(1,[&]{ResourceSample s;s.now_ms=++count;s.probe_known=false;return s;});ResourceSample s;
    const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(2);bool got=false;
    while(std::chrono::steady_clock::now()<end&&!got){got=sampler.TakeLatest(s);std::this_thread::yield();}
    check(got&&!s.probe_known&&s.now_ms>0);rejects([]{ProbeSamplerThread bad(0,[] {return ResourceSample{};});});
}
void weight_audit(){check(!WeightSharingAuditor::Inspect().scheme_b());std::array<WeightSharingAuditor::Query,4> q;
    for(auto & query:q){query=[] {return WeightAuditCheck{true,true,"read-only capability evidence"};};}
    check(WeightSharingAuditor::Inspect(q).scheme_b());
    for(unsigned i=0;i<4;++i){auto partial=q;partial[i]=[]{return WeightAuditCheck{true,false,"unsupported"};};check(!WeightSharingAuditor::Inspect(partial).scheme_b());partial[i]={};check(!WeightSharingAuditor::Inspect(partial).scheme_b());}
    q[2]=[]()->WeightAuditCheck{throw std::runtime_error("no layout accessor");};const auto r=WeightSharingAuditor::Inspect(q);check(!r.scheme_b());check(r.ToJson().at("scheme").string()=="A");check(r.ToJson().at("checks").array().size()==4);check(Sm8850DeviceFactory::AuditWeights().ToJson().at("read_only").boolean());
}
void device_contract(){Sm8850Options o;o.model="fixture.gguf";o.Validate();check(o.plane_bytes()==1536*MiB);o.capacity=512;check(o.plane_bytes()==384*MiB);o.capacity=2049;rejects([&]{o.Validate();});o.capacity=31;rejects([&]{o.Validate();});o.capacity=32;
    rejects([&]{Sm8850DeviceFactory f(o,{});});auto memory=std::make_shared<PhysicalMemoryLedger>(2000*MiB,2000*MiB);check(!memory->Reserve("planes",o.plane_bytes()+512*MiB));
    auto one=memory->Reserve("physical",100*MiB);check(bool(one));auto alias=memory->Reserve("physical",100*MiB);check(alias&&memory->reserved()==100*MiB);memory->Release(*alias,true);memory->Fence(*one);check(!memory->Reserve("physical",100*MiB));memory->Release(*one,true);check(memory->reserved()==0);
    auto provisional=memory->Reserve("workspace.provisional",200*MiB);check(bool(provisional));
    auto mapped=memory->Reconcile({*provisional},{{"actual.buffer",100*MiB},{"workspace.remaining",100*MiB}});check(mapped&&mapped->size()==2&&memory->reserved()==200*MiB);
    auto failed=memory->Reconcile(*mapped,{{"oversized",600*MiB}});check(!failed&&memory->reserved()==200*MiB);
    check(!memory->Reconcile({mapped->front(),mapped->front()},{}));
    for(auto l:*mapped){memory->Release(l,true);}
    check(memory->reserved()==0);

    const auto reference=profile();RuntimeConfig invalid;invalid.physical_memory=memory;invalid.capacity=32;invalid.hidden_pool_bytes=1;
    rejects([&]{HeteroLoopRuntime runtime(reference,std::make_unique<MockBackend>(reference,false,std::make_shared<MockProbe>()),std::make_unique<MockBackend>(reference,true,std::make_shared<MockProbe>()),invalid);});
    check(memory->reserved()==0); // startup failure returns both master/ring reservations

}
void dma_transport(){auto dma=std::make_shared<DmaBufHeapTransport>();check(!dma->Allocate(0));check(!dma->Allocate(4096));check(!dma->error().empty()&&!dma->verified());check(!dma->Sync({},true,true));
    unsigned imports=0,dmabufs=0;bool fence=true;
    AsymmetricTransferDriver driver({[&]{return fence;},[&](const GraphRequest &){++imports;return true;},[&](const GraphRequest &,DmaBufHeapTransport &){++dmabufs;return false;}},dma);
    GraphRequest r;check(driver.Transfer(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,TransportMode::STAGING_COPY,r));check(imports==1);
    check(!driver.Transfer(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,TransportMode::DMABUF_ZERO_COPY,r));dma->RecordImportVerification(true);check(driver.verified());
    check(driver.Transfer(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,TransportMode::DMABUF_ZERO_COPY,r));check(imports==2&&dmabufs==1);
    r.transport_policy="dmabuf_only";check(!driver.Transfer(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,TransportMode::DMABUF_ZERO_COPY,r));check(imports==2);
    StagedResult result;check(driver.Publish(result)&&result.staging_visible);fence=false;check(!driver.Publish(result)&&!result.staging_visible&&result.status==BackendStatus::SYNC_FAIL);check(!driver.Transfer(TransferDirection::GPU_TO_HTP_WRITEBACK,TransportMode::STAGING_COPY,r));
    PolicyConfig p;p.transport_policy="dmabuf_only";rejects([&]{AsymmetricTransport::Select(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,2097152,false,p);});p.transport_policy="asymmetric";check(AsymmetricTransport::Select(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,2097152,false,p)==TransportMode::STAGING_COPY);
}
void cli_parity(){const auto schema=PolicyConfig{}.ToJson();check(schema.object().size()==64);
    rejects([]{ParseCli({"r","--strict-batch","33"},CliTarget::Replay);});
    rejects([]{ParseCli({"r","--strict-batch","0"},CliTarget::Replay);});
    check(schema.at("bounded_max_round_gap").number()==3);
    rejects([]{ParseCli({"r","--bounded-max-round-gap","4"},CliTarget::Replay);});
    for(const auto & field:schema.object()){
        std::string key=field.first;std::replace(key.begin(),key.end(),'_','-');const auto dump=field.second.Dump();const auto val=dump.front()=='"'?field.second.string():dump;
        std::vector<std::string> args={"runner","--experiment","custom","--"+key,val};
        const auto expected=ParseCli(args,CliTarget::Replay).Effective(5).ToJson().Dump();
        args.insert(args.end(),{"--model","m.gguf","--prompt-file","p.txt"});
        for(auto target:{CliTarget::Android,CliTarget::Cuda})
            check(expected==ParseCli(args,target).Effective(5).ToJson().Dump());
    }
    Fixture f("cli");f.write("config.json","{\"chunk_size\":8}");auto c=ParseCli({"r","--chunk-size","32","--config",(f.root/"config.json").u8string()},CliTarget::Replay);check(c.Effective(5).chunk_size==32);
    rejects([]{ParseCli({"r","--matrix","--htp-full","1"},CliTarget::Replay);});rejects([]{ParseCli({"r","--adaptive-depth","yes"},CliTarget::Replay);});rejects([]{ParseCli({"r","--chunk-size","0"},CliTarget::Replay);});
    check(CliHelp(CliTarget::Android).find("--graph-cache-enabled")!=std::string::npos);
}
void cli_dispatch(){for(const auto * name:{"unit","e1_equiv","e4_qos","e52_toolwait","e6_matrix","weight_audit"}){auto args=std::vector<std::string>{"r","--model","m","--prompt-file","p","--foreground-socket","s","--mode",name};const auto c=ParseCli(args,CliTarget::Android);check(std::string(DeviceModeName(c.mode))==name);}
    for(const auto & args:std::vector<std::vector<std::string>>{{"r","--mode","bad"},{"r","--model","m"},{"r","--model","m","--prompt-file","p","--mode","e4_qos"},{"r","--model","m","--prompt-file","p","--ablation","B6"},{"r","--unknown","0"},{"r","--mode"},{"r","--model","m","--prompt-file","p","--capacity","2.5"}})rejects([&]{ParseCli(args,CliTarget::Android);});
    check(ParseCli({"r","--help"},CliTarget::Android).help);rejects([]{ParseCli({"r","--mode","unit"},CliTarget::Replay);});
}
void feature_feedback(){
    const auto reference=profile();
    check(!Features{}.valid);
    RuntimeConfig cfg;cfg.capacity=32;cfg.policy.stage_prior_enabled=false;cfg.policy.hysteresis_calm_window=0;cfg.policy.hysteresis_danger_lock=0;cfg.policy.chunk_size=1;
    HeteroLoopRuntime rt(reference,std::make_unique<MockHTPBackend>(reference,std::make_shared<MockProbe>()),std::make_unique<MockAdrenoBackend>(reference,std::make_shared<MockProbe>()),cfg);
    check(rt.SubmitAgentEvent({"features","",1,1,0,AgentStage::FINAL_RESPONSE,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    const auto first=rt.AdvanceStep(4,{});check(first.status==StepStatus::Produced&&first.result.request.r_end==4);
    check(rt.LatestFeatures().valid&&rt.LatestFeatures().observed_position==0&&!rt.LatestFeatures().calibrated_low_risk);
    RouterInput cached;cached.future_demand_probability=0;
    const auto second=rt.AdvanceStep(5,cached);check(second.status==StepStatus::Produced&&second.result.request.r_end==2);
    RouterInput danger;danger.features=rt.LatestFeatures();danger.features.logits_entropy=100;danger.features.calibrated_low_risk=true;
    check(rt.AdvanceStep(6,danger).status==StepStatus::Blocked);
    ReadContract read;read.end=2;read.round=4;read.prefix_epoch=rt.snapshot().prefix_epoch;
    check(rt.EnsureRead(read,120).action==BarrierAction::Pass);
    const auto retry=rt.AdvanceStep(6,danger);check(retry.status==StepStatus::Produced&&retry.result.request.r_end==4);
    check(rt.ResetBackend()&&!rt.LatestFeatures().valid);
}
void generation(){
    const auto reference=profile();
    {
        RuntimeConfig cfg;cfg.capacity=8;
        auto trace=std::make_shared<MockProbe>();
        HeteroLoopRuntime rt(reference,std::make_unique<MockHTPBackend>(reference,trace),std::make_unique<MockAdrenoBackend>(reference,std::make_shared<MockProbe>()),cfg);
        double clock=0;GenerationHooks h;h.now_ms=[&]{return ++clock;};h.is_eog=[](int32_t){return false;};
        const auto result=Generate(rt,{4,7},{},3,0,h);check(result.tokens==std::vector<int32_t>({0,0,0}));
        check(rt.snapshot().length==4&&result.stop_reason=="max_new_tokens");
        const auto slice=rt.snapshot();check(slice.slots[2][3].computed);
        check(rt.LatestFeatures().observed_position==3); // sampled output 0 was fed back twice
        check(trace->token_batches==std::vector<std::vector<int32_t>>({{4},{7},{0},{0}}));
    }
    {
        RuntimeConfig cfg;cfg.capacity=8;cfg.policy.fixed_output_depth=2;
        HeteroLoopRuntime rt(reference,std::make_unique<MockHTPBackend>(reference,std::make_shared<MockProbe>()),std::make_unique<MockAdrenoBackend>(reference,std::make_shared<MockProbe>()),cfg);
        double clock=0;std::vector<AgentEventKind> events;GenerationHooks h;h.now_ms=[&]{return ++clock;};
        h.is_eog=[](int32_t){return false;};h.tool_wait=[&](double window){check(window==400);clock+=window;rt.Tick(clock,true);};
        h.event=[&](const AgentEvent & e){events.push_back(e.kind);};
        const auto result=Generate(rt,{4},{8,9},2,400,h);
        check(result.tool_prefill_tokens==2&&result.tokens.size()==2&&rt.snapshot().length==4);
        check(events==std::vector<AgentEventKind>({AgentEventKind::StartRequest,AgentEventKind::ToolIssued,AgentEventKind::ToolReturned,AgentEventKind::StageChanged,AgentEventKind::Close}));
    }
    for(bool eos:{true,false}) {
        RuntimeConfig cfg;cfg.capacity=2;
        HeteroLoopRuntime rt(reference,std::make_unique<MockHTPBackend>(reference,std::make_shared<MockProbe>()),std::make_unique<MockAdrenoBackend>(reference,std::make_shared<MockProbe>()),cfg);
        double clock=0;GenerationHooks h;h.now_ms=[&]{return ++clock;};h.is_eog=[eos](int32_t){return eos;};
        rejects([&]{Generate(rt,{}, {},3,0,h);});
        const auto result=Generate(rt,{4,7},{},3,0,h);
        check(result.stop_reason==(eos?"eog":"capacity")&&result.tokens.size()==(eos?0u:1u));
    }
    check(Utf8Display("hello\n")=="hello\n");check(Utf8Display("\xe4\xbd\xa0")=="\xe4\xbd\xa0");
    check(Utf8Display("\xe4")=="\xef\xbf\xbd");check(Utf8Display("\xed\xa0\x80")!="\xed\xa0\x80");
    const auto parsed=ParseCli({"r","--model","m","--prompt-file","p","--mode","generate","--max-new-tokens","8","--tool-result-file","t"},CliTarget::Android);
    check(parsed.mode==DeviceMode::Generate&&parsed.max_new_tokens==8&&parsed.tool_result_file=="t");
    rejects([]{ParseCli({"r","--model","m","--prompt-file","p","--max-new-tokens","1.5"},CliTarget::Android);});
    rejects([]{ParseCli({"r","--model","m","--prompt-file","p","--tool-result-file","t"},CliTarget::Android);});
}
void device_snapshots(){auto memory=std::make_shared<PhysicalMemoryLedger>();KvStore kv(32,4,memory);auto pair=std::make_unique<MockBackend>(profile(),false,std::make_shared<MockProbe>());HtpOwner owner(std::move(pair),kv);GraphRequest r;r.id=1;r.tokens={1};r.device_generation=owner.generation();auto result=owner.Submit(kv.Freeze(r)).get();check(owner.Commit(result).get()==CommitStatus::Committed);
    r.id=2;r.begin=1;r.end=2;r.tokens={2};auto frozen=kv.Freeze(r);check(frozen.snapshot_slices&&frozen.snapshot_slices->size()==4);check(memory->reserved()==4*24*4*2);const auto payload=frozen.snapshot_slices->at(0).data;
    owner.Control([](KvStore & store){store.InvalidatePrefix(0);}).get();check(frozen.snapshot_slices->at(0).data==payload);auto alias=frozen;frozen.snapshot_slices.reset();frozen.snapshot_reservation.reset();check(memory->reserved()>0);alias.snapshot_slices.reset();alias.snapshot_reservation.reset();check(memory->reserved()==0);
    // Holding only a payload alias must retain its physical charge.
    GraphRequest next;next.id=3;next.tokens={3};next.device_generation=owner.generation();
    result=owner.Submit(kv.Freeze(next)).get();check(owner.Commit(result).get()==CommitStatus::Committed);
    next.begin=1;next.end=2;auto captured=kv.Freeze(next);auto payload_alias=captured.snapshot_slices;
    captured.snapshot_slices.reset();captured.snapshot_reservation.reset();check(memory->reserved()>0);
    payload_alias.reset();check(memory->reserved()==0);
}
}
int main(int argc,char ** argv){try{if(argc!=2)throw std::invalid_argument("test name");const std::string name=argv[1];
#define RUN(n) if(name==#n){n();std::cout<<name<<": "<<assertions<<" assertions passed\n";return 0;}
    RUN(proc_mem) RUN(thermal_zones) RUN(thermal_hal) RUN(htp_inflation) RUN(frame_packets) RUN(frame_qos) RUN(probe_sampler) RUN(weight_audit) RUN(device_contract) RUN(dma_transport) RUN(cli_parity) RUN(cli_dispatch) RUN(device_snapshots) RUN(feature_feedback) RUN(generation)
#undef RUN
    throw std::invalid_argument("unknown test");}catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}}
