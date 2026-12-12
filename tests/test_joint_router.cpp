#include "backends/mock/mock_backend.h"
#include "runtime/generation.h"
#include <cmath>
#include <iostream>
#include <sstream>

using namespace heteroloop;
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::string(__FILE__)+":"+std::to_string(__LINE__)+" " #x);}while(false)
namespace {
template<class F> void invalid(F f){
    try{f();}catch(const std::invalid_argument &){return;}
    throw std::runtime_error("expected invalid input");
}
const std::string root=HL_SOURCE_DIR;
Profile profile(){return Profile::Load(root+"/profiles/cuda_accuracy.json");}
RuntimeConfig config(){
    RuntimeConfig c;c.capacity=16;c.hidden_pool_bytes=8*8192;
    c.policy=PolicyConfig::Load(root+"/configs/token_adaptive.json");
    c.token_exit=TokenExitPolicy::Load(root+"/experiments/token_exit/joint_chunk.json");
    return c;
}
auto backend(bool secondary,std::shared_ptr<MockProbe> probe=std::make_shared<MockProbe>()){
    return std::make_unique<MockBackend>(profile(),secondary,probe,4,ReferenceDomain::CUDA,true);
}
std::vector<Json> events(const std::ostringstream & log,const std::string & event){
    std::vector<Json> rows;std::istringstream lines(log.str());std::string line;
    while(std::getline(lines,line)){
        auto j=Json::Parse(line);
        if(j.at("event").string()==event)rows.push_back(std::move(j));
    }
    return rows;
}
void start(HeteroLoopRuntime & rt){
    CHECK(rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    rt.ObserveResources(ResourceSample{});
}
Snapshot prefix(unsigned n){
    Snapshot s;s.length=n;s.slots.resize(n);s.exact_prefix={n,n,0,0};return s;
}
ChunkContext hint(unsigned n,double window){
    ChunkContext x;x.resources.probe_known=true;x.stage=AgentStage::TOOL_CALL;
    x.resume_depth.assign(n,2);x.free_checkpoints=8;x.forecast.predicted_tool_window_ms=window;
    return x;
}
void validation(){
    auto p=config().token_exit;
    CHECK(p.enabled&&p.joint_scheduling&&p.chunk_router&&p.ToJson().at("predicted_tool_window_ms").number()==40);
    p.chunk_router=false;invalid([&]{p.Validate();});
    p.joint_scheduling=false;invalid([&]{p.Validate();});
    p=TokenExitPolicy::Load(root+"/experiments/token_exit/stage_chunk.json");
    CHECK(!p.joint_scheduling&&p.predicted_tool_window_ms==0);
    auto f=ChunkForecast{};
    for(double v:{-1.,1000001.,std::numeric_limits<double>::quiet_NaN()}){
        f.predicted_tool_window_ms=v;invalid([&]{f.Validate();});
    }
    f={};f.future_demand_probability=1.01;invalid([&]{f.Validate();});
    f={};f.exit_risk=std::array<double,4>{0,0,-1,0};invalid([&]{f.Validate();});
}
void closure(){
    Coordinator c(profile(),PolicyConfig{});
    auto s=prefix(4);s.exact_prefix={4,4,2,1};
    auto x=hint(4,0);x.resume_depth={0,3,2,0};x.free_checkpoints=0;
    const auto a=c.EstimateChunk(s,x);
    CHECK(a.closure_rounds==5);
    const auto & d2=a.costs[1];const auto & d3=a.costs[2];const auto & d4=a.costs[3];
    CHECK(d2.mandatory_rounds==0&&d2.future_rounds==11&&d2.replay_rounds==4);
    CHECK(d3.mandatory_rounds==4&&d3.future_rounds==10&&d3.replay_rounds==8);
    CHECK(d4.mandatory_rounds==7&&d4.future_rounds==0&&d4.replay_rounds==2);
    for(unsigned d=1;d<=4;++d){
        const auto & k=a.costs[d-1];
        CHECK(k.mandatory_rounds+k.future_rounds==a.closure_rounds+4-d+k.replay_rounds);
    }
    x.free_checkpoints=2;
    const auto more=c.EstimateChunk(s,x).costs[2];
    CHECK(more.mandatory_rounds==4&&more.future_rounds==4&&more.replay_rounds==2);
    x.full_history_on_gap=true;
    CHECK(c.EstimateChunk(s,x).costs[2].mandatory_rounds==7);
    CHECK(c.debt.pending_rounds()==0&&s.exact_prefix[3]==1);
}
void overlap(){
    auto x=hint(2,3);x.forecast.future_demand_probability=0.5;
    PolicyConfig p;Coordinator c(profile(),p);
    const auto a=c.EstimateChunk(prefix(2),x);
    const auto & k=a.costs[1];
    CHECK(k.future_ms==6&&k.masked_ms==3&&k.expected_stall_ms==1.5&&k.score_ms==3.5);
    CHECK(a.costs[2].mandatory_ms==2&&a.costs[2].masked_ms==3);
    CHECK(a.costs[3].mandatory_ms==4&&a.costs[3].masked_ms==0);
    x.forecast.exit_risk=std::array<double,4>{1,0.5,0.1,0};
    const auto risk=c.EstimateChunk(prefix(2),x);
    CHECK(risk.costs[1].risk_ms==5&&risk.costs[1].score_ms==8.5);
    GuardedChunkRouter router;CHECK(router.Plan({},2,p,&risk)==3);
    x.forecast.future_demand_probability=0;
    CHECK(c.EstimateChunk(prefix(2),x).costs[1].expected_stall_ms==0);
    p.debt_aware_router=false;x.forecast.future_demand_probability=1;
    CHECK(Coordinator(profile(),p).EstimateChunk(prefix(2),x).costs[1].score_ms==7);
}
void admission(){
    PolicyConfig p;auto x=hint(2,20);
    auto k=[&]{return Coordinator(profile(),p).EstimateChunk(prefix(2),x).costs[1];};
    CHECK(k().masked_ms==6);
    x.resources.qos=QoS::YELLOW;x.resources.probe_known=false;x.optional_delay_ms=1;
    CHECK(k().masked_ms==4&&k().primary_batches==2); // two B1s, one 10 ms gap between them
    p.yellow_max_batch_ms=1;CHECK(k().masked_ms==0&&std::string(k().window_reason)=="occupancy_budget");
    p.yellow_max_batch_ms=0;x.resources.headroom_bytes=1;
    CHECK(k().masked_ms==0&&std::string(k().window_reason)=="memory_budget");
    x=hint(2,20);x.recovery_busy=true;CHECK(k().masked_ms==0);
    x.recovery_busy=false;x.stage=AgentStage::FINAL_RESPONSE;CHECK(k().masked_ms==0);
    x.stage=AgentStage::TOOL_CALL;p.timing_policy="periodic";CHECK(k().masked_ms==0);
    p.timing_policy="on_demand";CHECK(k().masked_ms==0);
    p.timing_policy="demand_aware";p.hetero_repair=false;CHECK(k().masked_ms==0);
}
void provenance(){
    PolicyConfig p;p.affinity_mode="gpu_only";p.allow_calibrated_gpu_strict=true;
    auto x=hint(3,50);x.resources.calibrated_strict=true;
    auto k=[&](bool native){return Coordinator(profile(),p,native).EstimateChunk(prefix(3),x).costs[1];};
    CHECK(k(false).primary_batches==4&&k(false).secondary_batches==0);
    CHECK(k(true).secondary_batches==1&&std::abs(k(true).future_ms-4.1)<1e-9);
    x.resources.secondary_available=false;
    CHECK(k(true).masked_ms==0&&k(true).future_ms==8);
    x.resources.secondary_available=true;x.resources.qos=QoS::YELLOW;
    CHECK(k(true).secondary_batches==4&&std::abs(k(true).masked_ms-8.4)<1e-9);
    x.forecast.predicted_tool_window_ms=8;
    CHECK(k(true).masked_ms<8&&k(true).secondary_batches==1);
    x.secondary_delay_ms=8;
    CHECK(k(true).masked_ms==0);
}
void pressure(){
    for(bool red:{false,true}){
        auto c=config();std::ostringstream log;TelemetryEmitter out(log);c.telemetry=&out;
        HeteroLoopRuntime rt(Profile::Load(root+"/profiles/plk110_sm8850_ouro14_q4.json"),backend(false),backend(true),c);
        start(rt);
        if(red){ResourceSample s;s.now_ms=1;s.scroll_p95_ms=40;s.rho_htp=1.2;rt.ObserveResources(s);}
        const auto step=rt.AdvanceStep(10,{});
        CHECK(step.status==StepStatus::Produced&&step.result.request.r_end==(red?3u:2u));
        const auto rows=events(log,"chunk_plan");CHECK(rows.size()==1);
        const auto & j=rows.front();
        CHECK(j.at("budget_ms").number()==(red?0:40)&&j.at("primary_inflation").number()==(red?1.2:1));
        CHECK(j.at("candidates").array().front().at("masked_ms").number()==(red?0:34.34));
        CHECK(!j.at("quality_calibrated").boolean()&&!j.at("exit_risk_supplied").boolean());
        CHECK(events(log,"recovery_dispatch").empty()&&rt.committed_steps()==1);
    }
}
void guard(){
    auto c=config();std::ostringstream log;TelemetryEmitter out(log);c.telemetry=&out;
    c.policy.chunk_size=2;c.policy.hysteresis_danger_lock=2;c.policy.hysteresis_calm_window=1;
    unsigned calls=0;
    c.forecast_chunk=[&](const ChunkSignals & s){
        CHECK(s.position==calls*2&&s.stage==AgentStage::TOOL_CALL);
        if(s.position)CHECK(s.previous.observed_position+1==s.position&&s.exact_prefix[2]==s.position);
        else CHECK(!s.previous.valid);
        ++calls;ChunkForecast f;f.predicted_tool_window_ms=10;return f;
    };
    auto probe=std::make_shared<MockProbe>();bool continued=false;
    probe->transform_result=[&](const GraphRequest & r,StagedResult & result){
        if(r.begin==1&&r.r_end==2)result.features.logits_entropy=9;
        if(r.begin==1&&r.r_end==3)continued=r.token_continuation&&r.r_begin==2&&r.skip_tok_embd;
    };
    HeteroLoopRuntime rt(profile(),backend(false,probe),backend(true),c);start(rt);
    for(auto depth:{2u,3u,3u,3u,2u}){
        const auto step=rt.AdvanceStep(10,{});
        CHECK(step.status==StepStatus::Produced&&step.result.request.r_end==depth);
    }
    CHECK(continued&&calls==3&&rt.committed_steps()==5);
    const auto w=rt.FinishMeasurements();CHECK(w.paused==1&&w.resumed==1&&w.catchup==1);
    const auto rows=events(log,"chunk_plan");
    CHECK(rows.size()==3&&!rows[1].at("candidates").array().front().at("eligible").boolean());
    CHECK(events(log,"token_output_commit").size()==5&&events(log,"chunk_commit").at(1).at("guard_escalated").boolean());
}
void retry(){
    auto c=config();std::ostringstream log;TelemetryEmitter out(log);c.telemetry=&out;
    unsigned calls=0;
    c.forecast_chunk=[&](const ChunkSignals & s){
        CHECK(s.position==0);
        ChunkForecast f;if(!calls++)f.predicted_tool_window_ms=-1;return f;
    };
    auto hp=std::make_shared<MockProbe>();
    HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true),c);start(rt);
    rt.SetDeviceAdmission(false);CHECK(rt.AdvanceStep(1,{}).status==StepStatus::Blocked&&calls==0);
    rt.SetDeviceAdmission(true);
    RouterInput bad;bad.has_cost_estimate=true;invalid([&]{rt.AdvanceStep(1,bad);});
    invalid([&]{rt.AdvanceStep(1,{});});
    hp->transform_result=[](const GraphRequest &,StagedResult & x){x.logits.clear();};
    CHECK(rt.AdvanceStep(1,{}).status==StepStatus::Error);
    hp->transform_result={};
    CHECK(rt.committed_steps()==0&&events(log,"chunk_plan").empty()&&rt.joint_tool_window_us()==0);
    CHECK(rt.AdvanceStep(1,{}).status==StepStatus::Produced&&calls==3);
    RouterInput field;field.protect_output=true;
    CHECK(rt.AdvanceStep(2,field).result.request.r_end==4&&calls==3);
    CHECK(events(log,"chunk_plan").size()==1);
}
void generation(){
    auto c=config();std::ostringstream log;TelemetryEmitter out(log);c.telemetry=&out;
    HeteroLoopRuntime rt(profile(),backend(false),backend(true),c);
    GenerationHooks h;double now=0;h.now_ms=[&]{return ++now;};
    h.observe=[&]{ResourceSample s;s.now_ms=++now;rt.ObserveResources(s);};
    h.tool_call_tokens=1;h.is_eog=[](int32_t){return false;};
    h.event=[](const AgentEvent & e){
        if(e.kind==AgentEventKind::ToolIssued)CHECK(e.predicted_window_us==40000);
    };
    h.tool_wait=[&](double ms){
        CHECK(ms==400&&rt.AdvanceStep(11,{}).status==StepStatus::Blocked);
        now+=ms;rt.FinishMeasurements();
    };
    CHECK(Generate(rt,{2},{3},2,400,h).tokens.size()==2);
    const auto rows=events(log,"chunk_plan");CHECK(rows.size()==2);
    CHECK(rows[0].at("position").number()==1&&rows[0].at("predicted_tool_window_ms").number()==40);
    CHECK(rows[1].at("position").number()==3&&rows[1].at("future_demand_probability").number()==0);
    CHECK(rows[1].at("budget_ms").number()==0&&rt.committed_steps()==4);
}
void deadline(){
    for(double predicted:{0.,70.}){
        auto c=config();std::ostringstream log;TelemetryEmitter out(log);c.telemetry=&out;
        c.forecast_chunk=[&](const ChunkSignals & s){
            ChunkForecast f;
            if(s.stage==AgentStage::TOOL_CALL)f.predicted_tool_window_ms=predicted;
            return f;
        };
        HeteroLoopRuntime rt(profile(),backend(false),backend(true),c);
        GenerationHooks h;double now=0;h.now_ms=[&]{return ++now;};
        h.tool_call_tokens=1;h.is_eog=[](int32_t){return false;};
        h.event=[&](const AgentEvent & e){
            if(e.kind==AgentEventKind::ToolIssued)CHECK(e.predicted_window_us==uint64_t(predicted*1000));
        };
        h.tool_wait=[&](double ms){CHECK(ms==5);now+=ms;rt.FinishMeasurements();};
        CHECK(Generate(rt,{2},{3},1,5,h).tokens.size()==1);
        const auto stages=events(log,"stage_budget");
        CHECK(stages.at(2).at("remaining_window_ms").number()==predicted);
        CHECK(stages.at(3).at("early_tool_return").boolean()==(predicted>0));
        CHECK(rt.snapshot().exact_prefix[3]==3&&rt.joint_tool_window_us()==0);
    }
}
}
int main(int argc,char ** argv){
    try{
        CHECK(argc==2);const std::string t=argv[1];
        if(t=="config")validation();else if(t=="closure")closure();else if(t=="overlap")overlap();
        else if(t=="admission")admission();else if(t=="provenance")provenance();else if(t=="pressure")pressure();
        else if(t=="guard")guard();else if(t=="retry")retry();else if(t=="generation")generation();
        else if(t=="deadline")deadline();
        else throw std::invalid_argument("unknown test");
    }catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
