#include "runtime/device_admission.h"
#include "runtime/cli_config.h"
#include "runtime/adreno_worker.h"
#include "backends/mock/mock_backend.h"
#include <chrono>
#include <iostream>
#include <thread>
using namespace heteroloop;
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::string(__FILE__)+":"+std::to_string(__LINE__)+" " #x);}while(false)
template<class F> void Throws(F f){bool failed=false;try{f();}catch(const std::exception &){failed=true;}CHECK(failed);}
double Clock(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
DeviceSafetySample Sample(double after){
    while(Clock()<=after)std::this_thread::yield();
    DeviceSafetySample s;s.complete=true;s.status=0;s.timestamp_ms=Clock();s.battery=32;s.skin=32;s.nsp=40;s.mem_available=8*1024*MiB;return s;
}
void limits(){
    DeviceAdmission gate(Sample,Clock);auto s=Sample(Clock());
    CHECK(gate.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    CHECK(!gate.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1)); // sample cannot admit two graphs
    s.timestamp_ms+=10;s.nsp=52;CHECK(!gate.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    s.timestamp_ms+=10;s.nsp=48;CHECK(!gate.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    s.timestamp_ms+=10;s.nsp=45;CHECK(gate.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    s.timestamp_ms+=10;s.mem_available=1536*MiB-1;CHECK(!gate.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    s.timestamp_ms+=10;s.mem_available=2048*MiB;CHECK(gate.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    s.timestamp_ms+=10;s.status=2;CHECK(!gate.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    for(auto key:{"mem_floor_mib","mem_reopen_mib"}){PolicyConfig p;p.Set(key,0);Throws([&]{p.Validate();});}
    PolicyConfig p;p.thermal_urgent_level=100;Throws([&]{p.Validate();});
    Throws([]{DeviceAdmission weak(Sample,Clock,{},MiB);});
    Throws([]{DeviceAdmission weak(Sample,Clock,{},1536*MiB,MiB);});
    DeviceAdmission stronger(Sample,Clock,{},1536*MiB,3072*MiB);
    s=Sample(Clock());s.mem_available=1024*MiB;CHECK(!stronger.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    s.timestamp_ms+=10;s.mem_available=2048*MiB;CHECK(!stronger.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
    s.timestamp_ms+=10;s.mem_available=3072*MiB;CHECK(stronger.Evaluate(s,s.timestamp_ms+1,s.timestamp_ms-1));
}
void owners(){
    const auto profile=Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/plk110_sm8850_ouro14_q4.json");
    std::atomic<unsigned> native{0},gpu_count{0};
    auto gate=std::make_shared<DeviceAdmission>(Sample,Clock,[&](const GraphRequest &,const std::string & backend,const DeviceAdmissionResult & a){CHECK(a.allowed);if(backend=="htp")++native;else ++gpu_count;});
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    auto h=std::make_unique<MockHTPBackend>(profile,hp);h->ConfigureAdmission(gate,"htp");
    auto g=std::make_unique<MockAdrenoBackend>(profile,gp);g->ConfigureAdmission(gate,"gpu");
    KvManager kv(8);HiddenStatePool pool;HtpOwner owner(std::move(h),kv);AdrenoWorker gpu(std::move(g),owner,pool);
    GraphRequest r;r.tokens={10};r.r_end=2;r.device_generation=owner.generation();auto x=owner.Submit(kv.Prepare(r)).get();
    CHECK(owner.Commit(x).get()==CommitStatus::Committed);
    const auto source=kv.AcquireSnapshot().slots[0][1];r.tokens.clear();r.r_begin=2;r.r_end=4;r.recovery=true;r.skip_tok_embd=true;r.skip_lm_head=true;r.hidden=x.hidden;
    auto resume=[&]{return kv.PrepareRecovery(r,{{0,2,source.version,source.epoch}});};
    CHECK(owner.Commit(owner.Submit(resume()).get()).get()==CommitStatus::Committed);
    auto lease=pool.Reserve(1);CHECK(lease);CHECK(gpu.Submit(resume(),*lease).get().commit==CommitStatus::Committed);
    CHECK(native==2&&gpu_count==1&&hp->graph_builds>0&&gp->graph_builds>0);
}
void cancel(){
    const auto profile=Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/plk110_sm8850_ouro14_q4.json");
    std::promise<void> seen;std::atomic<bool> first{true};
    auto gate=std::make_shared<DeviceAdmission>([&](double after){auto s=Sample(after);s.nsp=70;if(first.exchange(false))seen.set_value();return s;},Clock);
    auto probe=std::make_shared<MockProbe>();auto backend=std::make_unique<MockHTPBackend>(profile,probe);backend->ConfigureAdmission(gate,"htp");
    KvManager kv(8);HtpOwner owner(std::move(backend),kv);GraphRequest r;r.tokens={1};r.device_generation=owner.generation();r=kv.Prepare(r);
    auto started=seen.get_future();auto future=owner.Submit(r);const bool blocked=started.wait_for(std::chrono::seconds(2))==std::future_status::ready;
    owner.Cancel(r);const auto x=future.get();CHECK(blocked&&x.status==BackendStatus::CANCELLED&&probe->graph_builds==0);
}
void configuration(){
    auto parse=[](std::vector<std::string> args){return ParseCli(args,CliTarget::Replay);};
    CHECK(parse({"r","--ablation","B0"}).Effective(0).fixed_output_depth==4);
    CHECK(parse({"r","--ablation","B5"}).Effective(5).fixed_output_depth==2);
    Throws([&]{parse({"r","--ablation","B0","--fixed-output-depth","2"});});
    Throws([&]{parse({"r","--ablation","B0","--config",std::string(HL_SOURCE_DIR)+"/configs/v1_full.json"});});
    Throws([&]{parse({"r","--ablation","B5","--adaptive-depth","1"});});
    Throws([&]{parse({"r","--experiment","custom","--ablation","B5"});});
    CHECK(parse({"r","--experiment","custom","--config",std::string(HL_SOURCE_DIR)+"/configs/v1_full.json"}).Effective(5).adaptive_depth);
    Throws([&]{parse({"r","--matrix","--fixed-output-depth","2"});});
}
int main(int argc,char ** argv){try{if(argc!=2)throw std::invalid_argument("test name");const std::string name=argv[1];
    if(name=="limits")limits();else if(name=="owners")owners();else if(name=="cancel")cancel();else if(name=="configuration")configuration();else throw std::invalid_argument("unknown test");
    std::cout<<name<<": PASS\n";return 0;}catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}}
