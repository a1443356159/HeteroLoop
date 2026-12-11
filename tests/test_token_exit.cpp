#include "runtime/engine.h"
#include "backends/mock/mock_backend.h"
#include <cmath>
#include <iostream>
#include <thread>
using namespace heteroloop;
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::string(__FILE__)+":"+std::to_string(__LINE__)+" " #x);}while(false)
template<class F>void Throws(F f){bool threw=false;try{f();}catch(const std::exception &){threw=true;}CHECK(threw);}
Profile profile(){return Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/cuda_accuracy.json");}
auto backend(bool gpu,std::shared_ptr<MockProbe> p){return std::make_unique<MockBackend>(profile(),gpu,std::move(p),4,ReferenceDomain::CUDA,true);}
TokenExitPolicy policy(){TokenExitPolicy p;p.enabled=true;p.min_depth=1;p.signals="logits";return p;}
struct Rig {
    std::shared_ptr<MockProbe> probe=std::make_shared<MockProbe>();
    KvManager kv;
    HtpOwner owner;
    InferenceSession session;
    explicit Rig(size_t pending=64):kv(8,4,{},pending,ReferenceDomain::CUDA),owner(backend(false,probe),kv),session(owner,kv){}
    void seed(int token,unsigned depth=4){GraphRequest r;r.tokens={token};r.r_end=depth;r.device_generation=owner.generation();auto x=owner.Submit(kv.Prepare(r)).get();CHECK(owner.Commit(x).get()==CommitStatus::Committed);}
};
void signals(){
    auto p=policy();Features f;CHECK(!EvaluateTokenExit(p,f,0,1).exit);
    f.current_round_observed=true;CHECK(EvaluateTokenExit(p,f,0,1).exit);
    f.observed_position=1;CHECK(!EvaluateTokenExit(p,f,0,1).exit);f.observed_position=0;
    f.logits_entropy=10;CHECK(!EvaluateTokenExit(p,f,0,1).exit);f.logits_entropy=0.1;
    p.signals="gate_and_logits";f.exit_gate_prob=NAN;CHECK(EvaluateTokenExit(p,f,0,1).reason=="missing_gate");
    p.signals="logits";p.max_hidden_delta=0.2;f.hidden_delta=0.3;CHECK(!EvaluateTokenExit(p,f,0,1).exit);f.hidden_delta=0.1;CHECK(EvaluateTokenExit(p,f,0,1).exit);
    p.max_far_attention=0.5;f.far_attention_mass=NAN;CHECK(!EvaluateTokenExit(p,f,0,1).exit);
    CHECK(EvaluateTokenExit(p,f,0,4).exit);p.min_depth=0;Throws([&]{p.Validate();});
    const auto loaded=TokenExitPolicy::Load(std::string(HL_SOURCE_DIR)+"/experiments/token_exit/experimental_logits.json");CHECK(loaded.enabled&&loaded.min_depth==2&&!loaded.ToJson().at("quality_calibrated").boolean());
}
void staged(){
    Rig r;std::vector<unsigned> begins,depths;
    r.probe->transform_result=[&](const GraphRequest & q,StagedResult & x){CHECK(r.kv.AcquireSnapshot().length==0);begins.push_back(q.r_begin);x.features.logits_entropy=q.r_end==1?10:0.1;};
    auto x=r.session.AdvanceAdaptiveStep({"s",1,0},7,policy(),true,[&](const StagedResult & s,const TokenExitDecision &){depths.push_back(s.request.r_end);CHECK(r.kv.AcquireSnapshot().commit_seq==0);});
    CHECK(x.status==StepStatus::Produced&&x.result.request.r_end==2&&x.result.slices.size()==2);
    CHECK(begins==std::vector<unsigned>({0,1})&&depths==std::vector<unsigned>({1,2}));
    CHECK(r.kv.AcquireSnapshot().length==1&&r.kv.AcquireSnapshot().commit_seq==1&&r.kv.AcquireSnapshot().exact_prefix[1]==1);
    const auto cached=r.session.AdvanceAdaptiveStep({"s",1,0},7,policy(),true);
    CHECK(cached.next_token==x.next_token&&cached.commit_seq==x.commit_seq&&r.probe->order.size()==2&&r.session.committed_steps()==1);
    CHECK(cached.result.hidden.empty()&&cached.result.request.snapshot.slots.empty()&&cached.result.request.read_set.empty());
    Throws([&]{r.session.AdvanceAdaptiveStep({"s",1,0},8,policy(),true);});
}
void full_equivalence(){
    Rig r;GraphRequest q;q.tokens={9};q.device_generation=r.owner.generation();
    auto full=r.owner.Submit(r.kv.Prepare(q)).get();r.kv.Cancel(full.request);
    auto p=policy();p.signals="gate_and_logits";
    r.probe->transform_result=[](const GraphRequest &,StagedResult & x){x.features.exit_gate_prob=NAN;};
    auto x=r.session.AdvanceAdaptiveStep({"s",1,0},9,p,true);
    CHECK(x.status==StepStatus::Produced&&x.result.request.r_end==4&&x.result.logits==full.logits&&x.result.slices.size()==4);
    for(size_t i=0;i<4;++i)CHECK(x.result.slices[i].data==full.slices[i].data);
    CHECK(r.probe->order.size()==5&&r.kv.AcquireSnapshot().commit_seq==1&&r.kv.Stats().pending==0);
}
void conflicts(){
    Rig r;r.seed(10);bool mutated=false;
    r.probe->transform_result=[](const GraphRequest & q,StagedResult & x){x.features.logits_entropy=q.r_end==1?10:0.1;};
    auto x=r.session.AdvanceAdaptiveStep({"s",1,1},11,policy(),true,[&](const StagedResult &,const TokenExitDecision & d){
        if(!mutated&&d.reason!="history_not_ready_or_changed"){mutated=true;GraphRequest replay;replay.tokens={10};replay.device_generation=r.owner.generation();
            auto result=r.owner.Submit(r.kv.Prepare(replay)).get();CHECK(r.owner.Commit(result).get()==CommitStatus::Committed);}
    });
    CHECK(x.status==StepStatus::Blocked&&r.kv.AcquireSnapshot().length==1&&r.session.committed_steps()==0&&r.kv.Stats().pending==0);
    auto retry=r.session.AdvanceAdaptiveStep({"s",1,1},11,policy(),true);
    CHECK(retry.status==StepStatus::Produced&&retry.result.request.r_end==2&&r.kv.AcquireSnapshot().length==2&&r.session.committed_steps()==1);
}
void cancellation(){
    Rig r;bool open=true;r.probe->transform_result=[](const GraphRequest &,StagedResult & x){x.features.logits_entropy=10;};
    auto x=r.session.AdvanceAdaptiveStep({"s",1,0},3,policy(),true,[&](const StagedResult &,const TokenExitDecision &){open=false;},[&]{return open;});
    CHECK(x.status==StepStatus::Blocked&&r.probe->order.size()==1&&r.kv.AcquireSnapshot().length==0&&r.kv.Stats().pending==0);
    r.probe->transform_result=[](const GraphRequest &,StagedResult & x){x.features.logits_entropy=0.1;};
    x=r.session.AdvanceAdaptiveStep({"s",1,0},3,policy(),true,[&](const StagedResult &,const TokenExitDecision &){r.session.Cancel();});
    CHECK(x.status==StepStatus::Cancelled&&r.kv.AcquireSnapshot().length==0&&r.kv.Stats().pending==0);
}
void contracts(){
    Rig r(1);GraphRequest q;q.tokens={4};q.r_end=1;q.export_features=true;q.current_round_features=true;q.device_generation=r.owner.generation();
    auto first=r.owner.Submit(r.kv.Prepare(q)).get();
    GraphRequest next=q;next.id=2;next.r_begin=1;next.r_end=2;next.hidden=first.hidden;next.token_continuation=true;next.skip_tok_embd=true;
    Throws([&]{r.kv.Prepare(next);});Throws([&]{r.kv.Freeze(next);});
    ReadContract c;c.end=0;c.round=2;c.prefix_epoch=1;
    auto forged=next;forged.hidden[0]+=1;Throws([&]{r.kv.ContinueToken(forged,first,c,{},r.owner.generation());});
    auto view=r.kv.ContinueToken(next,first,c,{},r.owner.generation());CHECK(view.request&&r.kv.Stats().pending==1);
    CHECK(r.owner.Commit(first).get()==CommitStatus::Cancelled);
    auto second=r.owner.Submit(*view.request).get();
    CHECK(r.owner.Commit(second).get()!=CommitStatus::Committed); // cannot publish only the final segment
    CHECK(r.kv.AcquireSnapshot().length==0&&r.kv.Stats().pending==0);
}
void mixed_rebuild(){
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();RuntimeConfig c;c.capacity=8;
    c.policy.token_safety_guard=false;c.policy.stage_prior_enabled=false;c.policy.allow_r1_exit=true;c.policy.chunk_size=1;
    c.policy.hysteresis_calm_window=0;c.policy.hysteresis_danger_lock=0;c.policy.affinity_mode="gpu_only";
    HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,gp),c);
    AgentEvent e;e.session_id="mixed";e.turn_id=1;e.revision=1;e.monotonic_us=1000;e.stage=AgentStage::TOOL_CALL;e.kind=AgentEventKind::StartRequest;CHECK(rt.SubmitAgentEvent(e)==EventDisposition::Accepted);
    RouterInput in;in.features.valid=true;in.features.calibrated_low_risk=true;in.overlap=1;in.exit_risk={0,0,0,0};in.decode_ms={1,2,3,4};
    CHECK(rt.AdvanceStep(11,in).result.request.r_end==1);in.decode_ms={10,1,3,4};CHECK(rt.AdvanceStep(12,in).result.request.r_end==2);
    e.revision=2;e.monotonic_us=2000;e.stage=AgentStage::TOOL_WAIT;e.kind=AgentEventKind::ToolIssued;e.call_id="tool";CHECK(rt.SubmitAgentEvent(e)==EventDisposition::Accepted);
    for(unsigned i=0;i<200&&rt.pending_debt();++i){rt.Tick(3+i,true);std::this_thread::sleep_for(std::chrono::milliseconds(1));}
    CHECK(rt.snapshot().exact_prefix[3]==2&&rt.pending_debt()==0&&hp->order.size()==2);
    CHECK(gp->token_batches==std::vector<std::vector<int32_t>>({{}, {12}})); // resume then stale-checkpoint token replay
    ReadContract read;read.end=2;CHECK(rt.EnsureRead(read,120).action==BarrierAction::Pass&&hp->order.size()==2);
}
void runtime(){
    auto hp=std::make_shared<MockProbe>();hp->transform_result=[](const GraphRequest & q,StagedResult & x){x.features.logits_entropy=q.r_end<3?10:0.1;};
    RuntimeConfig c;c.capacity=8;c.token_exit=policy();c.policy.allow_r1_exit=true;
    HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,std::make_shared<MockProbe>()),c);
    CHECK(rt.SubmitAgentEvent({"runtime","",1,1,1000,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    const auto x=rt.AdvanceStep(9,{});CHECK(x.status==StepStatus::Produced&&x.result.request.r_end==3&&rt.pending_debt()==1&&rt.committed_steps()==1);
    CHECK(rt.snapshot().slots[0][2].computed&&!rt.snapshot().slots[0][3].computed);
}
void result_residency(){
    auto memory=std::make_shared<PhysicalMemoryLedger>();KvManager kv(8,4,memory,64,ReferenceDomain::CUDA);
    auto probe=std::make_shared<MockProbe>();HtpOwner owner(backend(false,probe),kv);InferenceSession session(owner,kv,{},memory);
    auto result=session.AdvanceAdaptiveStep({"memory",1,0},7,policy(),true);
    CHECK(result.status==StepStatus::Produced&&memory->reserved()==4*MiB);
    auto repeated=session.AdvanceAdaptiveStep({"memory",1,0},7,policy(),true);
    CHECK(!repeated.result.host_reservation&&repeated.result.slices.empty()&&memory->reserved()==4*MiB);
    result={};CHECK(memory->reserved()==0); // receipt cache does not retain the payload charge
}
int main(int argc,char ** argv){try{if(argc!=2)throw std::invalid_argument("test name");const std::string s=argv[1];
    if(s=="signals")signals();else if(s=="staged")staged();else if(s=="equivalence")full_equivalence();else if(s=="conflicts")conflicts();
    else if(s=="cancellation")cancellation();else if(s=="contracts")contracts();else if(s=="mixed_rebuild")mixed_rebuild();else if(s=="runtime"){runtime();result_residency();}else throw std::invalid_argument("test name");
    std::cout<<s<<": PASS\n";return 0;}catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}}
