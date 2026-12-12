#include "runtime/generation.h"
#include <cmath>
#include <iostream>
#include <sstream>

using namespace heteroloop;
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::string(__FILE__)+":"+std::to_string(__LINE__)+" " #x);}while(false)
namespace {
template<class F>void rejects(F f){
    try{f();}catch(const std::exception &){return;}throw std::runtime_error("missing rejection");
}
Profile profile(unsigned loops=4,bool shared=false){
    auto data=Json::ReadFile(std::string(HL_SOURCE_DIR)+"/profiles/cuda_accuracy.json").object();
    data["model"]=Json::Object{{"architecture","dory"},{"physical_layers",36},{"loop_count",int(loops)},
        {"block_count",int(16+20*loops)},{"hidden_dim",2560},{"recurrent_kv_cache_mode",shared?"last_loop":"per_loop"}};
    auto times=data.at("measurements_ms").object();
    for(const auto * key:{"prelude_L512","prelude_L2048","coda_L512","coda_L2048"})times[key]=0.5;
    data["measurements_ms"]=std::move(times);
    return Profile::FromJson(data);
}
struct Counts {std::atomic<unsigned> pre{0},core{0},coda{0},head{0};};
// A deterministic data-dependent operator fixture, with no model weights.
// Each layer consumes the history selected by its real attention mask.
class Fixture final:public RecurrentModelAdapter {
public:
    Fixture(ModelLayout l,std::shared_ptr<Counts> counts):RecurrentModelAdapter(l,ReferenceDomain::CUDA),calls_(counts){}
private:
    void BindOwner(std::thread::id id) override {id_=id;}
    bool Reset(uint64_t) override {return true;}
    void ReleaseWorkspace() override {}
    void Shutdown() override {}
    ModuleActivation block(const GraphRequest & r,unsigned start,unsigned layers,unsigned q,unsigned value,bool axis){
        CHECK(std::this_thread::get_id()==id_);
        ModuleActivation a;a.hidden.resize(layout().hidden);
        const auto & m=*r.modules;
        for(unsigned l=0;l<layers;++l){
            for(unsigned i=layout().first_key(start+l,r.begin);i<r.begin;++i){
                const auto & row=m.prefix.at(i);
                const auto & kv=q?row.core.at(layout().last()?0:q-1):start?row.output:row.input;
                value=(value*17+kv.at(l*m.width))%1009;
            }
            for(unsigned k=0;k<m.width;++k)a.kv.push_back(uint16_t(value+l+k));
        }
        a.hidden[axis]=float(1+value%1009);
        return a;
    }
    ModuleActivation RunPrelude(const GraphRequest & r) override {
        ++calls_->pre;return block(r,0,layout().prelude,0,unsigned(r.tokens.at(0))+1,false);
    }
    ModuleActivation RunCore(const GraphRequest & r,unsigned q,const std::vector<float> & x,const std::vector<float> & h) override {
        ++calls_->core;
        // Token 4 stabilizes at R1, token 5 at R2, etc.
        const bool turn=q<=unsigned(r.tokens.at(0))%4;
        return block(r,layout().prelude,layout().core,q,unsigned(x[0]+h[0]+h[1])+q*11,(h[1]>0)!=turn);
    }
    ModuleActivation RunCoda(const GraphRequest & r,const std::vector<float> & h) override {
        ++calls_->coda;return block(r,layout().prelude+layout().core,layout().coda,0,unsigned(h[0]+h[1]),false);
    }
    std::vector<float> RunHead(const std::vector<float> & h) override {++calls_->head;return {h[0],2,3};}
    std::thread::id id_;
    std::shared_ptr<Counts> calls_;
};
RuntimeConfig config(){
    RuntimeConfig c;c.capacity=16;c.words_per_layer=2;c.hidden_pool_bytes=16*5120*sizeof(float);
    c.token_exit.enabled=true;c.token_exit.min_depth=1;c.token_exit.signals="latent";c.token_exit.max_hidden_delta=0.01;
    c.policy.allow_r1_exit=true;c.policy.timing_policy="on_demand";
    return c;
}
struct Rig {
    std::shared_ptr<Counts> primary=std::make_shared<Counts>(),secondary=std::make_shared<Counts>();
    HeteroLoopRuntime rt;
    explicit Rig(Profile p,RuntimeConfig c=config()):rt(p,std::make_unique<Fixture>(p.layout(),primary),
        std::make_unique<Fixture>(p.layout(),secondary),c){}
    void start(){
        CHECK(rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    }
    void step(int token,unsigned d){
        const auto out=rt.AdvanceStep(token,{});
        CHECK(out.status==StepStatus::Produced&&out.result.request.r_end==d);
    }
    void strict(){
        ReadContract r;r.round=rt.max_depth();r.end=rt.snapshot().length;r.prefix_epoch=rt.snapshot().prefix_epoch;
        CHECK(rt.EnsureRead(r,rt.policy().strict_escalation_ms).action==BarrierAction::Pass);
    }
};
void layout_test(){
    rejects([]{profile(0);});rejects([]{profile(5);});
    auto l=profile(3).layout();CHECK(l.loops==3&&l.planes()==76&&l.checkpoint_words()==5120);
    CHECK(l.first_key(0,1024)==1&&l.first_key(3,1024)==0);
    CHECK(profile(3,true).layout().planes()==36);
    auto c=config();c.token_exit.signals="logits";rejects([&]{Rig rig(profile(),c);});
    c=config();c.policy.fixed_output_depth=4;c.token_exit={};rejects([&]{Rig rig(profile(2),c);});
    rejects([&]{KvManager kv(2,1);HtpOwner owner(std::make_unique<Fixture>(l,std::make_shared<Counts>()),kv);});
}
void planes(){
    for(bool shared:{false,true}){
        const auto l=profile(4,shared).layout();
        ContiguousKVPlaneManager kv(3,2,l);
        CHECK(kv.bytes()==uint64_t(shared?36:96)*3*2*2);
        kv.WriteFixed(1,false,std::vector<uint16_t>(16,11));
        kv.WriteFixed(1,true,std::vector<uint16_t>(16,77));
        for(unsigned q=1;q<=4;++q)kv.Write({1,q,std::vector<uint16_t>(40,q)});
        CHECK(kv.Read(1,1).front()==(shared?4:1)&&kv.Read(1,4).back()==4);
        CHECK(kv.ReadFixed(1,false).back()==11&&kv.ReadFixed(1,true).back()==77);
        rejects([&]{kv.WriteFixed(1,true,{1});});
    }
}
void latent(){
    auto p=config().token_exit;
    Features f;f.observed_position=2;f.current_round_observed=true;f.logits_entropy=NAN;f.top1_top2_margin=NAN;
    f.hidden_delta=RecurrentModelAdapter::LatentDistance({1,2},{2,4});
    CHECK(CheckTokenConfidence(p,f,2,1).exit&&!CheckTokenConfidence(p,f,3,1).exit);
    f.hidden_delta=RecurrentModelAdapter::LatentDistance({0,0},{1,0});
    CHECK(!CheckTokenConfidence(p,f,2,1).exit);
    CHECK(RecurrentModelAdapter::LatentDistance({1,0},{-1,0})==2);
    p.max_hidden_delta.reset();rejects([&]{p.Validate();});
}
void continuation(){
    Rig r(profile(3));r.start();r.step(4,1);r.step(7,3);
    CHECK(r.primary->pre==2&&r.primary->head==2&&r.primary->coda==2&&r.primary->core==6);
    auto s=r.rt.snapshot();CHECK(s.exact_prefix[2]==2&&s.full_output_prefix==0&&s.modules[0].output_depth==1);
    const auto w=r.rt.FinishMeasurements();
    CHECK(w.paused==2&&w.resumed==2&&w.catchup==2&&r.rt.committed_steps()==2);
    CHECK(w.prelude_calls==2&&w.head_calls==2&&w.coda_calls==2);
    CHECK(r.rt.ProbeReference(10).status==BackendStatus::UNAVAILABLE);
    r.strict();CHECK(r.rt.snapshot().full_output_prefix==2&&r.primary->head==2);
    CHECK(r.rt.committed_steps()==2);
}
void equivalent(bool shared){
    std::vector<ModuleRow> expected;std::vector<float> logits;
    const auto p=profile(4,shared);
    {
        auto c=config();c.token_exit={};c.policy.fixed_output_depth=4;
        Rig r(p,c);r.start();for(int t:{4,5,4})r.step(t,4);
        const auto probe=r.rt.ProbeReference(11);
        CHECK(probe.status==BackendStatus::OK);expected=probe.request.modules->prefix;logits=probe.logits;
    }
    Rig r(p);r.start();r.step(4,1);r.step(5,2);r.step(4,1);
    auto s=r.rt.snapshot();const auto first_output=s.modules[0].output;
    CHECK(r.rt.EnsureTargets({{0,4}},s.prefix_epoch));
    s=r.rt.snapshot();CHECK(s.modules[0].ready==4&&s.modules[0].output==first_output&&s.full_output_prefix==0);
    CHECK(s.modules[1].ready==(shared?0u:2u)&&bool(s.modules[1].output)==!shared);
    CHECK(r.rt.pending_debt()==(shared?8u:5u));
    CHECK(r.rt.EnsureTargets({{2,4}},s.prefix_epoch));
    s=r.rt.snapshot();CHECK(s.exact_prefix[3]==3&&s.full_output_prefix==0);
    CHECK(r.rt.ProbeReference(11).status==BackendStatus::UNAVAILABLE);
    r.strict();
    const auto probe=r.rt.ProbeReference(11);
    CHECK(probe.status==BackendStatus::OK&&probe.logits==logits&&r.rt.committed_steps()==3);
    const auto & actual=probe.request.modules->prefix;
    CHECK(actual.size()==expected.size());
    for(size_t i=0;i<actual.size();++i){
        CHECK(actual[i].input==expected[i].input&&actual[i].core==expected[i].core&&actual[i].output==expected[i].output);
    }
}
void checkpoint(){
    auto c=config();c.hidden_pool_bytes=5120*sizeof(float);
    Rig r(profile(),c);r.start();r.step(4,1);r.step(4,1);
    CHECK(r.rt.checkpoint_count()==1);
    r.strict();CHECK(r.rt.FinishMeasurements().replay==4&&r.rt.checkpoint_count()==0);
    CHECK(r.primary->head==2&&r.primary->pre==3);
    CHECK(r.rt.ResetBackend());r.strict();
    CHECK(r.rt.snapshot().full_output_prefix==2&&r.primary->head==2);
}
void transactions(){
    const auto l=profile(2,true).layout();KvManager kv(8,2,{},4,ReferenceDomain::CUDA,l);
    HtpOwner owner(std::make_unique<Fixture>(l,std::make_shared<Counts>()),kv);
    GraphRequest r;r.r_end=1;r.tokens={4};r.device_generation=owner.generation();
    auto issue=[&]{auto t=kv.PrepareModule(r,ModuleTask::Decode);CHECK(t);return owner.Submit(*t).get();};
    auto first=issue(),conflict=issue(),bad=issue();
    bad.output_kv.pop_back();CHECK(owner.Commit(bad).get()==CommitStatus::Invalid&&kv.AcquireSnapshot().length==0);
    auto lost=issue();lost.hidden.clear();CHECK(owner.Commit(lost).get()==CommitStatus::Invalid);
    CHECK(owner.Commit(first).get()==CommitStatus::Committed&&owner.Commit(conflict).get()==CommitStatus::Conflict);
    r.tokens.clear();r.r_end=2;
    auto cp=ModuleResume{{0,1,999,1},first.hidden};
    CHECK(!kv.PrepareModule(r,ModuleTask::CoreRepair,{},nullptr,cp));
    auto t=kv.PrepareModule(r,ModuleTask::CoreRepair);CHECK(t);
    auto repair=owner.Submit(*t).get();
    CHECK(owner.Commit(repair).get()==CommitStatus::Committed);
    rejects([&]{kv.ReadSlice(0,1);});CHECK(kv.ReadSlice(0,2).size()==40&&kv.ReadFixed(0,true)==first.output_kv);
    CHECK(kv.AcquireSnapshot().full_output_prefix==0&&kv.Stats().pending==0);
    r.begin=1;r.end=2;r.tokens={5};
    auto cancelled=issue();CHECK(kv.Cancel(cancelled.request));
    CHECK(owner.Commit(cancelled).get()==CommitStatus::Cancelled);
    // A coda rewrite of the history between rounds revokes a staged token.
    auto guard=config().token_exit;r.r_end=1;
    auto paused=kv.PrepareModule(r,ModuleTask::Decode,guard);CHECK(paused);
    auto partial=owner.Submit(*paused).get();CHECK(partial.output_kv.empty()&&partial.logits.empty());
    GraphRequest fixed;fixed.r_end=2;fixed.device_generation=r.device_generation;
    auto rebuild=kv.PrepareModule(fixed,ModuleTask::FullRepair);CHECK(rebuild);
    CHECK(owner.Commit(owner.Submit(*rebuild).get()).get()==CommitStatus::Committed);
    r.r_end=2;CHECK(!kv.PrepareModule(r,ModuleTask::Decode,guard,&partial));
    CHECK(kv.Cancel(partial.request)&&kv.Stats().pending==0&&kv.AcquireSnapshot().length==1);
}
void async_lane(bool secondary){
    auto c=config();c.policy.affinity_mode=secondary?"gpu_only":"htp_only";
    Rig r(profile(3),c);r.start();r.step(4,1);
    const auto base=r.rt.reserved_bytes();
    CHECK(r.rt.QueueTargets({{0,3}},1));auto w=r.rt.FinishMeasurements();
    CHECK(r.rt.snapshot().exact_prefix[2]==1&&r.rt.snapshot().full_output_prefix==0);
    CHECK(w.background_secondary==(secondary?2u:0u)&&w.background_primary==(secondary?0u:2u));
    CHECK(r.rt.checkpoint_count()==1&&r.rt.committed_steps()==1);
    CHECK(r.rt.reserved_bytes()==base);
    r.strict();CHECK(r.primary->head==1&&r.primary->coda==2&&r.secondary->coda==0&&r.rt.checkpoint_count()==0);
}
void guard(){
    auto c=config();c.token_exit.chunk_router=true;c.token_exit.joint_scheduling=true;c.policy.chunk_size=1;
    c.token_exit.predicted_tool_window_ms=10;
    c.forecast_chunk=[](const ChunkSignals &){ChunkForecast f;f.future_demand_probability=0;return f;};
    const auto p=profile(2);
    Coordinator coordinator(p,c.policy,true);Snapshot s;s.layout=p.layout();
    ChunkContext x;x.free_checkpoints=1;x.resources.probe_known=true;x.stage=AgentStage::TOOL_CALL;
    x.forecast.predicted_tool_window_ms=10;
    auto cost=coordinator.EstimateChunk(s,x);
    CHECK(cost.costs[0].decode_ms==2&&cost.costs[0].future_ms==1.5&&cost.costs[1].decode_ms==3);
    s.length=1;s.slots.resize(1);s.modules={{1,1,1,2,1}};s.exact_prefix={1,1,0,0};
    x.resume_depth={0};
    cost=coordinator.EstimateChunk(s,x);
    CHECK(cost.costs[1].mandatory_ms==3&&cost.costs[0].future_ms==4.5);
    x.resume_depth={2};
    CHECK(coordinator.EstimateChunk(s,x).costs[1].mandatory_ms==0.5);
    const auto shared=profile(2,true);s.layout=shared.layout();s.modules[0].ready=1;
    s.exact_prefix={1,0,0,0};x.resume_depth={1};
    cost=Coordinator(shared,c.policy,true).EstimateChunk(s,x);
    CHECK(cost.costs[0].future_rounds==3&&cost.costs[0].replay_rounds==1);
    Rig r(p,c);r.start();r.step(4,1);r.step(5,2);
    ResourceSample sample;sample.low_memory=true;sample.now_ms=1;r.rt.ObserveResources(sample);
    CHECK(r.rt.AdvanceStep(4,{}).status==StepStatus::Blocked&&r.rt.checkpoint_count()==0);
    CHECK(!r.rt.EnsureTargets({{1,2}},1));
}
void reader(){
    for(bool shared:{false,true}){
        Rig r(profile(3,shared));r.start();r.step(4,1);r.step(4,1);
        ReadContract first;first.round=3;first.end=1;
        CHECK(r.rt.EnsureRead(first,0).action==BarrierAction::Blocked);
        r.rt.FinishMeasurements();
        CHECK(r.rt.snapshot().exact_prefix[2]==1&&r.rt.snapshot().full_output_prefix==0);
        // While only coda is outstanding, a queued future hint cannot take
        // the blocked reader's place, or claim that the read already passed.
        CHECK(r.rt.QueueTargets({{1,3}},1));r.rt.FinishMeasurements();
        CHECK(r.rt.snapshot().exact_prefix[2]==1);
        CHECK(r.rt.EnsureRead(first,120).action==BarrierAction::Pass);
        CHECK(r.rt.snapshot().full_output_prefix==1);
        r.rt.Tick(1,true);r.rt.FinishMeasurements();
        CHECK(r.rt.snapshot().exact_prefix[2]==2&&r.rt.snapshot().full_output_prefix==1);
        r.strict();CHECK(r.rt.committed_steps()==2&&r.primary->head==2);
    }
}
void generation(){
    auto c=config();c.token_exit.chunk_router=true;c.token_exit.joint_scheduling=true;
    c.token_exit.predicted_tool_window_ms=5;c.policy.timing_policy="demand_aware";
    Rig r(profile(2,true),c);
    GenerationHooks h;double now=0;h.now_ms=[&]{return ++now;};h.is_eog=[](int32_t){return false;};
    h.tool_call_tokens=1;h.observe=[&]{ResourceSample s;s.now_ms=++now;r.rt.ObserveResources(s);};
    h.tool_wait=[&](double ms){CHECK(ms==7&&r.rt.AdvanceStep(1,{}).status==StepStatus::Blocked);r.rt.FinishMeasurements();now+=ms;};
    const auto out=Generate(r.rt,{4},{5},2,7,h);
    CHECK(out.tokens.size()==2&&out.tool_prefill_tokens==1&&r.rt.committed_steps()==4);
    CHECK(r.rt.snapshot().full_output_prefix>=3&&r.primary->head==4);
}
}
int main(int argc,char ** argv){
    try{
        CHECK(argc==2);const std::string t=argv[1];
        if(t=="layout")layout_test();else if(t=="planes")planes();else if(t=="latent")latent();
        else if(t=="continuation")continuation();else if(t=="per_loop")equivalent(false);else if(t=="last_loop")equivalent(true);
        else if(t=="checkpoint")checkpoint();else if(t=="transactions")transactions();
        else if(t=="primary")async_lane(false);else if(t=="secondary")async_lane(true);
        else if(t=="guard")guard();else if(t=="generation")generation();else if(t=="reader")reader();else throw std::invalid_argument("unknown test");
    }catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
