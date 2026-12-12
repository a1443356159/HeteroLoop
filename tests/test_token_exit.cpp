#include "runtime/engine.h"
#include "runtime/r2_pipeline.h"
#include "runtime/generation.h"
#include "runtime/cli_config.h"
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
    f.far_attention_mass=-0.01;CHECK(!EvaluateTokenExit(p,f,0,1).exit);
    f.far_attention_mass=0;f.hidden_delta=-0.01;CHECK(!EvaluateTokenExit(p,f,0,1).exit);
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
RuntimeConfig causal_config(){
    RuntimeConfig c;c.capacity=16;c.hidden_pool_bytes=16*8192;c.token_exit=policy();
    c.token_exit.min_depth=2;c.policy.stage_prior_enabled=false;c.policy.timing_policy="on_demand";
    return c;
}
void partial_prefill(){
    for(unsigned cap:{1u,8u,32u}){
        auto c=causal_config();c.capacity=40;c.hidden_pool_bytes=40*8192;
        c.policy.max_span_len=32;c.policy.strict_batch=cap;
        auto hp=std::make_shared<MockProbe>();
        std::vector<unsigned> batches;
        hp->transform_result=[&](const GraphRequest & r,StagedResult & x){
            x.features.logits_entropy=r.begin==29&&r.r_end==2?8:0.1;
            if(!r.recovery)return;
            CHECK(r.skip_tok_embd&&r.skip_lm_head&&r.tokens.empty()&&r.r_end==r.r_begin+1);
            CHECK(r.partial_prefill==(r.end-r.begin>1)&&r.end-r.begin<=cap);
            batches.push_back(r.end-r.begin);
            for(unsigned p=r.begin;p<r.end;++p){
                const auto row=MockBackend::MathHidden(100+p,p,r.r_begin);
                CHECK(std::equal(row.begin(),row.end(),r.hidden.begin()+4*(p-r.begin)));
            }
        };
        HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,std::make_shared<MockProbe>()),c);
        for(int i=0;i<29;++i)CHECK(rt.AdvanceStep(100+i,{}).result.request.r_end==2);
        const auto before=rt.snapshot();
        auto x=rt.AdvanceStep(129,{});
        CHECK(x.status==StepStatus::Produced&&x.result.request.r_end==3);
        const auto middle=rt.snapshot();
        CHECK(middle.exact_prefix[2]==30&&middle.exact_prefix[3]==0&&batches.size()==(29+cap-1)/cap);
        for(unsigned i=0;i<29;++i)CHECK(middle.slots[i][1].version==before.slots[i][1].version);
        ReadContract read;read.end=30;
        CHECK(rt.EnsureRead(read,120).action==BarrierAction::Pass);
        CHECK(batches.size()==(29+cap-1)/cap+(30+cap-1)/cap);
        CHECK(rt.snapshot().exact_prefix[3]==30&&rt.pending_debt()==0);
        const auto w=rt.FinishMeasurements();
        CHECK(!w.replay&&w.catchup==59&&w.strict_rounds==59&&w.paused==1&&w.resumed==1&&rt.committed_steps()==30);
    }
}
void partial_limits(){
    for(unsigned mode=0;mode<6;++mode){
        auto c=causal_config();auto hp=std::make_shared<MockProbe>();
        c.policy.hetero_repair=false; // ObserveResources ticks the optional queue. Isolate Strict.
        if(mode==0)c.policy.span_coalescing=false;
        if(mode==1)c.policy.max_span_len=3;
        if(mode==4)c.hidden_pool_bytes=3*8192;
        std::vector<unsigned> widths;
        hp->transform_result=[&](const GraphRequest & r,StagedResult & x){
            if(!r.recovery)return;
            widths.push_back(r.end-r.begin);
            if(mode==5)x.slices.pop_back();
        };
        HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,std::make_shared<MockProbe>()),c);
        for(int i=0;i<7;++i)CHECK(rt.AdvanceStep(20+i,{}).result.request.r_end==2);
        if(mode==2||mode==3){
            ResourceSample s;s.now_ms=1;s.foreground_active=true;s.probe_known=mode==2;rt.ObserveResources(s);
            CHECK(rt.qos()==QoS::YELLOW);
        }
        const auto before=rt.snapshot();
        const bool ok=rt.EnsureTargets({{6,4}},before.prefix_epoch);
        if(mode==5){
            CHECK(!ok&&rt.snapshot().commit_seq==before.commit_seq&&rt.snapshot().exact_prefix[2]==0);
            CHECK(rt.FinishMeasurements().discarded_repair==14);
            continue;
        }
        CHECK(ok&&rt.snapshot().exact_prefix[3]==7);
        if(mode==0||mode==3)CHECK(widths==std::vector<unsigned>(7,1));
        if(mode==1)CHECK(widths==std::vector<unsigned>({3,3,1}));
        if(mode==2)CHECK(widths==std::vector<unsigned>({2,2,2,1}));
        if(mode==4)CHECK(rt.FinishMeasurements().replay>0);
    }
}
void partial_ticket(){
    Rig r;
    for(unsigned i=0;i<3;++i){
        GraphRequest row;row.begin=i;row.end=i+1;row.tokens={int32_t(10+i)};row.r_end=2;
        row.device_generation=r.owner.generation();
        auto x=r.owner.Submit(r.kv.Prepare(row)).get();
        CHECK(r.owner.Commit(x).get()==CommitStatus::Committed);
    }
    const auto s=r.kv.AcquireSnapshot();
    GraphRequest g;g.begin=0;g.end=3;g.r_begin=2;g.r_end=4;g.device_generation=r.owner.generation();
    g.partial_prefill=g.recovery=g.skip_tok_embd=g.skip_lm_head=true;
    std::vector<KvResumeBoundary> bounds;
    for(unsigned p=0;p<3;++p){
        const auto h=MockBackend::MathHidden(10+p,p,2);
        g.hidden.insert(g.hidden.end(),h.begin(),h.end());bounds.push_back({p,2,s.slots[p][1].version,s.prefix_epoch});
    }
    Throws([&]{validate_graph(g);}); // Hexagon cannot opt in.
    Throws([&]{r.kv.PrepareRecovery(g,bounds,false);});
    auto stale=bounds;--stale[1].version;
    Throws([&]{r.kv.PrepareRecovery(g,stale,true);});
    auto hole=g;hole.begin=1;hole.hidden.erase(hole.hidden.begin(),hole.hidden.begin()+4);
    Throws([&]{r.kv.PrepareRecovery(hole,{bounds[1],bounds[2]},true);});
    auto result=r.owner.Submit(r.kv.PrepareRecovery(g,bounds,true)).get();
    CHECK(result.status==BackendStatus::OK);
    result.hidden[4]=NAN;
    CHECK(r.owner.Commit(result).get()!=CommitStatus::Committed&&r.kv.AcquireSnapshot().commit_seq==s.commit_seq);
    auto good=r.owner.Submit(r.kv.PrepareRecovery(g,bounds,true)).get();
    CHECK(r.owner.Commit(good).get()==CommitStatus::Committed&&r.kv.AcquireSnapshot().exact_prefix[3]==3);
    Throws([&]{r.kv.PrepareRecovery(g,bounds,true);});
}
void demand_resume(){
    for(const std::string mode:{"incremental","continue_full","restart_full"}){
        auto c=causal_config();c.token_exit.history_repair=mode;
        auto hp=std::make_shared<MockProbe>();
        hp->transform_result=[](const GraphRequest & r,StagedResult & x){
            const unsigned target=r.begin<3?2:r.begin==3?3:4;
            x.features.logits_entropy=r.r_end<target?8:0.1;
        };
        HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,std::make_shared<MockProbe>()),c);
        for(int i=0;i<3;++i)CHECK(rt.AdvanceStep(10+i,{}).result.request.r_end==2);
        const auto before=rt.snapshot();
        auto advance=[&](int token){
            auto x=rt.AdvanceStep(token,{});
            if(mode=="restart_full"){
                CHECK(x.status==StepStatus::Blocked);
                ReadContract read;read.end=rt.snapshot().length;
                CHECK(rt.EnsureRead(read,120).action==BarrierAction::Pass);
                x=rt.AdvanceStep(token,{});
            }
            CHECK(x.status==StepStatus::Produced);
            return x.result.request.r_end;
        };
        CHECK(advance(13)==3);
        const auto middle=rt.snapshot();
        CHECK(middle.exact_prefix[2]==4&&middle.exact_prefix[3]==(mode=="incremental"?0u:3u));
        CHECK(rt.pending_debt()==(mode=="incremental"?4u:1u));
        for(unsigned i=0;i<3;++i)CHECK(middle.slots[i][1].version==before.slots[i][1].version);
        CHECK(advance(14)==4&&rt.snapshot().exact_prefix[3]==5&&rt.pending_debt()==0);
        const auto w=rt.FinishMeasurements();
        CHECK(w.replay==0&&w.catchup==7&&w.committed_foreground==13&&rt.committed_steps()==5);
        CHECK(w.foreground==(mode=="restart_full"?18u:13u));
        CHECK(w.paused==w.resumed&&w.resumed==(mode=="restart_full"?0u:2u));
    }
}
RuntimeConfig chunk_config(){
    auto c=causal_config();
    c.token_exit=TokenExitPolicy::Load(std::string(HL_SOURCE_DIR)+"/experiments/token_exit/stage_chunk.json");
    c.policy.stage_prior_enabled=true;
    c.policy.chunk_size=3;c.policy.hysteresis_calm_window=1;c.policy.hysteresis_danger_lock=1;
    return c;
}
void guarded_chunks(){
    auto c=chunk_config();CHECK(c.token_exit.chunk_router);
    auto bad=c.token_exit;bad.final_response_kv_depth=0;Throws([&]{bad.Validate();});
    bad=c.token_exit;bad.tool_call_kv_depth=5;Throws([&]{bad.Validate();});
    CHECK(!CheckTokenConfidence(c.token_exit,Features{},0,4).exit);
    auto hp=std::make_shared<MockProbe>();
    hp->transform_result=[](const GraphRequest & q,StagedResult & x){
        if(q.begin==1&&q.r_end==2)x.features.logits_entropy=8;
    };
    HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,std::make_shared<MockProbe>()),c);
    CHECK(rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    CHECK(rt.AdvanceStep(10,{}).result.request.r_end==2);
    rt.SetDeviceAdmission(false);
    CHECK(rt.AdvanceStep(11,{}).status==StepStatus::Blocked);
    rt.SetDeviceAdmission(true);
    CHECK(rt.AdvanceStep(11,{}).result.request.r_end==3);
    CHECK(rt.AdvanceStep(12,{}).result.request.r_end==3);
    CHECK(rt.AdvanceStep(13,{}).result.request.r_end==2);
    RouterInput field;field.protect_output=true;
    CHECK(rt.AdvanceStep(14,field).result.request.r_end==4);
    CHECK(rt.SubmitAgentEvent({"r","",1,2,1000,AgentStage::FINAL_RESPONSE,AgentEventKind::StageChanged})==EventDisposition::Accepted);
    CHECK(rt.AdvanceStep(15,{}).result.request.r_end==2);
    CHECK(rt.committed_steps()==6&&rt.recovery_depth()==2);
    GuardedChunkRouter router;RouterInput costs;costs.has_cost_estimate=true;costs.decode_ms={100,100,100,1};
    CHECK(router.Plan(costs,2,c.policy)==4);
}
void stage_recovery(){
    auto c=chunk_config();c.policy.timing_policy="demand_aware";c.policy.affinity_mode="gpu_only";c.hidden_pool_bytes=8192;
    HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
    AgentEvent start{"r","",1,1,1000,AgentStage::TOOL_CALL,AgentEventKind::StartRequest};
    CHECK(rt.SubmitAgentEvent(start)==EventDisposition::Accepted);
    CHECK(rt.AdvanceStep(10,{}).result.request.r_end==2&&rt.recovery_depth()==3);
    rt.Tick(2,true);
    CHECK(rt.FinishMeasurements().background_secondary==1);
    CHECK(rt.snapshot().exact_prefix[2]==1&&rt.snapshot().exact_prefix[3]==0&&rt.checkpoint_count()==1&&rt.pending_debt()==1);
    AgentEvent issued{"r","call",1,2,3000,AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued,400000};
    CHECK(rt.SubmitAgentEvent(issued)==EventDisposition::Accepted);
    CHECK(rt.AdvanceStep(11,{}).status==StepStatus::Blocked);
    const auto w=rt.FinishMeasurements();
    CHECK(w.background_secondary==2&&w.catchup==0&&w.replay==0);
    CHECK(rt.snapshot().exact_prefix[3]==1&&rt.checkpoint_count()==0&&rt.pending_debt()==0);
    AgentEvent returned{"r","call",1,3,103000,AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned};
    CHECK(rt.SubmitAgentEvent(returned)==EventDisposition::Accepted);
    CHECK(rt.AdvanceStep(11,{}).result.request.r_end==4);
    AgentRuntimeAdapter agent;
    CHECK(agent.SubmitAgentEvent(start)==EventDisposition::Accepted);
    CHECK(agent.SubmitAgentEvent(issued)==EventDisposition::Accepted&&agent.RemainingWindowMs(103)==300);
    CHECK(agent.SubmitAgentEvent(issued)==EventDisposition::Duplicate);
    ++issued.predicted_window_us;CHECK(agent.SubmitAgentEvent(issued)==EventDisposition::Stale);
    CHECK(agent.SubmitAgentEvent(returned)==EventDisposition::Accepted&&agent.early_tool_return()&&agent.RemainingWindowMs(103)==0);
}
void bounded_priority(){
    auto c=chunk_config();
    HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
    CHECK(rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    for(int t:{10,11,12})CHECK(rt.AdvanceStep(t,{}).result.request.r_end==2);
    ResourceSample s;s.now_ms=1;s.scroll_p95_ms=50;rt.ObserveResources(s);
    CHECK(rt.qos()==QoS::RED&&rt.QueueTargets({{2,4}},1));
    ReadContract read;read.end=2;read.round=3;read.mode=ReadMode::BOUNDED_APPROX;
    read.low_risk_calibrated=true;read.slack=0;
    Throws([&]{rt.EnsureRead(read,NAN);});Throws([&]{rt.EnsureRead(read,0,-1);});
    CHECK(rt.EnsureRead(read,0,5).action==BarrierAction::Blocked);
    CHECK(rt.FinishMeasurements().background_primary==1);
    CHECK(rt.snapshot().exact_prefix[2]==1&&rt.snapshot().exact_prefix[3]==0);
    // No second poll from the application. The expired reader cannot grant
    // RED priority to its remaining work or to the unrelated R4 hint.
    rt.Tick(6,true);CHECK(rt.FinishMeasurements().background_primary==1);
    CHECK(rt.EnsureRead(read,5,5).action==BarrierAction::StrictTimeout);
    CHECK(rt.EnsureRead(read,c.policy.bounded_escalation_ms).action==BarrierAction::Pass);
    CHECK(rt.snapshot().exact_prefix[2]==2&&rt.snapshot().exact_prefix[3]==0);
    rt.Tick(7,true);CHECK(rt.FinishMeasurements().background_primary==1);
}
void reader_priority(){
    auto c=chunk_config();c.policy.affinity_mode="gpu_only";
    HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
    CHECK(rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    for(int t:{10,11,12})CHECK(rt.AdvanceStep(t,{}).result.request.r_end==2);
    // Enqueue a deep future hint before the application requests an earlier R3 read.
    ResourceSample s;s.now_ms=1;s.scroll_p95_ms=50;rt.ObserveResources(s);
    CHECK(rt.qos()==QoS::RED&&rt.QueueTargets({{2,4}},1));
    CHECK(rt.FinishMeasurements().background_primary==0);
    ReadContract read;read.end=1;read.round=3;
    CHECK(rt.EnsureRead(read,0).action==BarrierAction::Blocked);
    CHECK(rt.FinishMeasurements().background_primary==1);
    CHECK(rt.snapshot().exact_prefix[2]==1&&rt.snapshot().exact_prefix[3]==0);
    CHECK(rt.EnsureRead(read,0).action==BarrierAction::Pass);
    rt.Tick(2,true);CHECK(rt.FinishMeasurements().background_primary==1);
    s.now_ms=3;s.scroll_p95_ms=0;rt.ObserveResources(s);
    s.now_ms+=c.policy.cooldown_red_ms+1;rt.ObserveResources(s);
    for(unsigned i=1;i<=4&&rt.snapshot().exact_prefix[3]<3;++i){rt.Tick(s.now_ms+i,true);rt.FinishMeasurements();}
    CHECK(rt.snapshot().exact_prefix[3]==3&&rt.pending_debt()==0);
    const auto w=rt.FinishMeasurements();
    CHECK(w.background_secondary==5&&w.replay==0&&w.catchup==0);
    Coordinator coordinator(profile(),c.policy,true);
    RecoveryJob job;job.end=4;job.current_depth=2;job.expected_gain=10;
    AdmissionContext ctx;ctx.need=RecoveryNeed::ToolDeadline;ctx.remaining_window_ms=3.2;
    ctx.resumable_tokens=4;CHECK(coordinator.PlanRecovery(job,ctx).batch==2);
    ctx.resumable_tokens=1;CHECK(coordinator.PlanRecovery(job,ctx).batch==1);
}
void checkpoint_pressure(){
    auto c=chunk_config();
    HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
    CHECK(rt.SubmitAgentEvent({"r","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    CHECK(rt.AdvanceStep(10,{}).result.request.r_end==2&&rt.checkpoint_count()==1);
    auto before=rt.snapshot();
    ResourceSample s;s.now_ms=1;s.low_memory=true;rt.ObserveResources(s);
    CHECK(rt.qos()==QoS::URGENT&&rt.checkpoint_count()==0&&rt.pending_debt()==2);
    CHECK(!rt.EnsureTargets({{0,4}},1));
    s.low_memory=false;s.now_ms=2;rt.ObserveResources(s);s.now_ms+=c.policy.cooldown_red_ms+1;rt.ObserveResources(s);
    CHECK(rt.EnsureTargets({{0,4}},1)&&rt.snapshot().exact_prefix[3]==1);
    auto w=rt.FinishMeasurements();
    CHECK(w.evicted_checkpoints==1&&w.replay==4&&rt.committed_steps()==1);
    CHECK(rt.snapshot().slots[0][1].version==before.slots[0][1].version);
    CHECK(rt.AdvanceStep(11,{}).result.request.r_end==2&&rt.checkpoint_count()==1);
    rt.Cancel();CHECK(rt.checkpoint_count()==0);
}
void tool_handler(){
    for(const std::string mode:{"complete","incomplete","oversized","failed"}){
        auto c=chunk_config();c.policy.timing_policy="demand_aware";
        HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
        double now=0;unsigned count=0;
        GenerationHooks h;h.now_ms=[&]{return ++now;};h.is_eog=[](int32_t){return false;};
        h.tool_call_tokens=3;
        h.handle_tool_call=[&](const std::vector<int32_t> & tokens,const std::function<void()> & progress){
            ++count;
            CHECK(tokens.size()==2&&rt.committed_steps()==3);
            CHECK(rt.AdvanceStep(9,{}).status==StepStatus::Blocked);
            progress();rt.FinishMeasurements();progress();
            if(mode=="failed")throw std::runtime_error("handler failed");
            return std::vector<int32_t>(mode=="oversized"?16:2,8);
        };
        Throws([&]{Generate(rt,{4},{},2,400,h);}); // no protocol validator
        h.tool_call_complete=[&](const auto & tokens){return mode!="incomplete"&&tokens.size()==2;};
        Throws([&]{Generate(rt,{4},{8},2,400,h);}); // ambiguous result source
        CHECK(!count&&rt.committed_steps()==0);
        if(mode=="failed"||mode=="oversized"){
            Throws([&]{Generate(rt,{4},{},2,400,h);});
            CHECK(count==1&&rt.AdvanceStep(9,{}).status==StepStatus::Cancelled&&rt.checkpoint_count()==0);
        }else{
            const auto out=Generate(rt,{4},{},2,400,h);
            if(mode=="complete"){
                CHECK(out.handler_called&&count==1&&out.tool_call.size()==2&&out.tool_prefill_tokens==2);
                CHECK(rt.committed_steps()==6&&rt.snapshot().exact_prefix[3]>=5);
            }else CHECK(!count&&!out.handler_called&&out.stop_reason=="incomplete_tool_call"&&out.tokens.empty());
        }
    }
}
void agent_generation(){
    for(auto target:{CliTarget::Cuda,CliTarget::Android}){
        std::vector<std::string> args{"cli","--model","m","--prompt-file","p","--mode","generate","--tool-call-tokens","2"};
        Throws([&]{ParseCli(args,target);});
        args.insert(args.end(),{"--tool-result-file","t"});
        CHECK(ParseCli(args,target).tool_call_tokens==2);
    }
    for(bool eog:{false,true}){
        auto c=chunk_config();
        HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
        double now=0;std::vector<int32_t> calls,outputs;std::vector<AgentStage> stages;
        GenerationHooks h;h.now_ms=[&]{return ++now;};h.is_eog=[&](int32_t){return eog;};
        h.tool_call_tokens=2;
        h.tool_call_output=[&](int32_t t,unsigned i){CHECK(i==calls.size());calls.push_back(t);};
        h.output=[&](int32_t t,unsigned i){CHECK(i==outputs.size());outputs.push_back(t);};
        h.event=[&](const AgentEvent & e){stages.push_back(e.stage);if(e.kind==AgentEventKind::ToolIssued)CHECK(e.predicted_window_us==400000);};
        h.tool_wait=[&](double ms){CHECK(ms==400&&rt.committed_steps()==3);now+=100;rt.Tick(now,true);};
        const auto out=Generate(rt,{4},{8,9},2,400,h);
        CHECK(calls==out.tool_call&&outputs==out.tokens&&rt.checkpoint_count()==0);
        if(eog){
            CHECK(stages.size()==3&&out.stop_reason=="eog_before_tool_call"&&rt.committed_steps()==1);
            CHECK(out.tool_prefill_tokens==0&&calls.empty()&&outputs.empty());
        }else{
            CHECK(stages==std::vector<AgentStage>({AgentStage::PLANNING,AgentStage::TOOL_CALL,AgentStage::TOOL_WAIT,
                AgentStage::RESULT_REASONING,AgentStage::FINAL_RESPONSE,AgentStage::FINAL_RESPONSE}));
            CHECK(calls.size()==2&&outputs.size()==2&&out.tool_prefill_tokens==2&&rt.committed_steps()==6);
            CHECK(rt.snapshot().exact_prefix[3]>=5);
        }
    }
}
void sparse_targets(){
    auto c=causal_config();auto hp=std::make_shared<MockProbe>();
    HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,std::make_shared<MockProbe>()),c);
    for(int i=0;i<5;++i)CHECK(rt.AdvanceStep(10+i,{}).result.request.r_end==2);
    const std::vector<KvTarget> targets={{3,3},{1,4},{1,3},{3,3}};
    auto s=rt.snapshot();const auto plan=KvRecoveryPlanner::Plan(s,targets,16);
    CHECK(plan.requested_missing==3&&plan.closure_missing==6&&plan.spans.size()==2);
    CHECK(plan.spans[0].begin==0&&plan.spans[0].end==2&&plan.spans[0].target_depth==4);
    CHECK(plan.spans[1].begin==2&&plan.spans[1].end==4&&plan.spans[1].target_depth==3);
    Throws([&]{rt.EnsureTargets({{5,2}},1);});Throws([&]{rt.EnsureTargets({{4,0}},1);});
    CHECK(!rt.EnsureTargets(targets,2));rt.SetDeviceAdmission(false);CHECK(!rt.EnsureTargets(targets,1));
    rt.SetDeviceAdmission(true);CHECK(rt.EnsureTargets(targets,1));CHECK(rt.EnsureTargets(targets,1));
    CHECK(rt.pending_debt()==4&&rt.snapshot().exact_prefix[2]==4&&rt.snapshot().exact_prefix[3]==2);
    CHECK(rt.FinishMeasurements().catchup==6);
    ReadContract r;r.end=5;r.round=3;
    CHECK(rt.EnsureRead(r,120).action==BarrierAction::Pass&&rt.pending_debt()==3);
    CHECK(rt.snapshot().exact_prefix[3]==2&&rt.FinishMeasurements().catchup==7);
    r.round=4;CHECK(rt.EnsureRead(r,120).action==BarrierAction::Pass&&rt.pending_debt()==0);
    CHECK(rt.FinishMeasurements().catchup==10&&rt.FinishMeasurements().replay==0);
}
void async_targets(){
    for(bool secondary:{false,true}){
        auto c=causal_config();c.policy.affinity_mode=secondary?"gpu_only":"htp_only";
        auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
        HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,gp),c);
        CHECK(rt.SubmitAgentEvent({"async","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
        for(int i=0;i<4;++i)CHECK(rt.AdvanceStep(10+i,{}).result.request.r_end==2);
        CHECK(!rt.QueueTargets({{3,3}},2));
        auto drain=[&](unsigned round){
            for(unsigned i=0;i<16;++i){
                rt.Tick(100*round+i,true);
                rt.FinishMeasurements();
                if(rt.snapshot().exact_prefix[round-1]==4)return;
            }
            throw std::runtime_error("async target stalled");
        };
        ReadContract read;read.end=4;read.round=3;
        CHECK(rt.EnsureRead(read,0).action==BarrierAction::Blocked);
        drain(3);
        CHECK(rt.snapshot().exact_prefix[3]==0&&rt.pending_debt()==4);
        CHECK(rt.EnsureRead(read,0).action==BarrierAction::Pass);
        CHECK(rt.QueueTargets({{3,4}},1));drain(4);
        const auto w=rt.FinishMeasurements();
        CHECK(w.replay==0&&w.catchup==0&&rt.pending_debt()==0);
        CHECK(w.background_secondary==(secondary?8u:0u)&&w.background_primary==(secondary?0u:8u));
        CHECK(rt.committed_steps()==4);
    }
}
void selective(){
    auto c=causal_config();auto hp=std::make_shared<MockProbe>();
    HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,std::make_shared<MockProbe>()),c);
    for(int i=0;i<8;++i)CHECK(rt.AdvanceStep(10+i,{}).result.request.r_end==2);
    const auto policy=KvDependencies::Selected();
    const auto before=rt.snapshot();
    const std::vector<KvTarget> goals={{7,4},{3,4},{3,3},{7,4}};
    const auto plan=KvRecoveryPlanner::Plan(before,goals,16,policy);
    CHECK(plan.full_missing==16&&plan.closure_missing==4&&plan.spans.size()==2);
    CHECK(!rt.EnsureTargets(goals,2,policy));
    rt.SetDeviceAdmission(false);CHECK(!rt.EnsureTargets(goals,1,policy));
    rt.SetDeviceAdmission(true);
    CHECK(rt.EnsureTargets({{7,4}},1,policy));
    auto first=rt.snapshot();CHECK(first.slots[7][3].computed&&!strict_slot(first.slots[7][3]));
    // Repairing 3 invalidates 7, which the original plan thought was done.
    CHECK(rt.EnsureTargets(goals,1,policy));
    const auto s=rt.snapshot();
    CHECK(s.slots[7][3].version>first.slots[7][3].version&&s.exact_prefix==before.exact_prefix);
    for(unsigned p=0;p<8;++p){
        CHECK(s.slots[p][1].version==before.slots[p][1].version);
        for(unsigned q:{2u,3u}){
            const auto & slot=s.slots[p][q];
            CHECK(slot.valid&&!slot.exact_dependency&&slot.computed==(p==3||p==7));
            if(slot.computed)CHECK(slot.oldest_approx==0&&slot.max_round_gap==q-1);
        }
    }
    CHECK(rt.EnsureTargets(goals,1,policy)&&rt.snapshot().commit_seq==s.commit_seq);
    CHECK(rt.checkpoint_count()==8&&rt.pending_debt()==16);
    CHECK(rt.ProbeReference(20).status==BackendStatus::UNAVAILABLE);
    CHECK(rt.PreviewMixed(20,1).status==BackendStatus::OK&&rt.snapshot().commit_seq==s.commit_seq);
    CHECK(rt.PreviewMixed(20,2).status==BackendStatus::UNAVAILABLE);
    const auto w=rt.FinishMeasurements();
    CHECK(w.truncated_rounds==6&&w.approximate_targets==3&&w.fallback_copies==6);
    // A real same-token escalation must ignore the mixed rows and repair
    // exact history before it can extend the unpublished foreground state.
    hp->transform_result=[](const GraphRequest & r,StagedResult & x){
        if(r.begin==8&&r.r_end<4)x.features.logits_entropy=10;
    };
    const auto output=rt.AdvanceStep(30,{});
    CHECK(output.status==StepStatus::Produced&&output.result.request.r_end==4);
    CHECK(rt.snapshot().exact_prefix[3]==9&&rt.committed_steps()==9&&!rt.pending_debt());
    CHECK(rt.FinishMeasurements().replay==0&&rt.FinishMeasurements().resumed==2);
}
void windowed(){
    auto c=causal_config();c.hidden_pool_bytes=8192;
    HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
    for(int i=0;i<8;++i)CHECK(rt.AdvanceStep(10+i,{}).result.request.r_end==2);
    const auto policy=KvDependencies::Window({0,0,2,1});
    const auto s=rt.snapshot();
    const auto plan=KvRecoveryPlanner::Plan(s,{{6,4},{5,3},{6,4}},16,policy);
    CHECK(plan.requested_missing==3&&plan.closure_missing==6&&plan.full_missing==14);
    CHECK(plan.spans.size()==2&&plan.spans[0].begin==3&&plan.spans[0].end==5&&plan.spans[0].target_depth==3);
    CHECK(plan.spans[1].begin==5&&plan.spans[1].end==7&&plan.spans[1].target_depth==4);
    CHECK(KvRecoveryPlanner::Plan(s,{{2,4}},16,KvDependencies::Window({0,0,0,4})).closure_missing==6);
    Throws([&]{KvRecoveryPlanner::Plan(s,{{2,4}},16,KvDependencies::Window({0,0,kContextLimit+1,0}));});
    CHECK(rt.EnsureTargets({{6,4}},1,policy));
    CHECK(rt.PreviewMixed(40,1).status==BackendStatus::UNAVAILABLE);
    CHECK(rt.PrepareFallbacks(8,4,1));
    CHECK(!rt.PrepareFallbacks(8,4,2));
    const auto approx=rt.snapshot();
    CHECK(rt.PrepareFallbacks(8,4,1)&&rt.snapshot().commit_seq==approx.commit_seq);
    for(unsigned i=0;i<8;++i){
        CHECK(approx.slots[i][2].computed==(i>=4&&i<=6));
        CHECK(approx.slots[i][3].computed==(i>=5&&i<=6));
        CHECK(approx.slots[i][1].version==s.slots[i][1].version);
    }
    CHECK(approx.slots[4][3].materialized_from==3&&!approx.slots[4][3].computed);
    CHECK(rt.FinishMeasurements().replay==11);
    CHECK(rt.EnsureTargets({{7,4}},1)&&rt.snapshot().exact_prefix[3]==8);
    CHECK(rt.committed_steps()==8&&!rt.pending_debt());
}
void preview_guard(){
    Rig r;r.seed(1,2);
    GraphRequest g;g.begin=1;g.end=2;g.tokens={2};g.device_generation=r.owner.generation();
    CHECK(!r.kv.PreparePreview(g,1));
    r.owner.Control([](KvManager & kv){CHECK(kv.FillMissing(1,4,1).value()==2);}).get();
    auto ticket=r.kv.PreparePreview(g,1);CHECK(ticket);
    auto seq=r.kv.published_seq();auto x=r.owner.Submit(*ticket).get();
    CHECK(x.status==BackendStatus::OK&&r.owner.Commit(x).get()==CommitStatus::Invalid);
    CHECK(r.kv.published_seq()==seq&&!r.kv.Stats().pending);
    ReadContract read;read.end=1;
    CHECK(r.kv.CheckRead(read).action==BarrierAction::Blocked);
    read.mode=ReadMode::BEST_AVAILABLE;CHECK(r.kv.CheckRead(read).action==BarrierAction::Blocked);
}
void selective_async(){
    for(bool secondary:{false,true}){
        auto c=causal_config();c.policy.affinity_mode=secondary?"gpu_only":"htp_only";
        HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
        CHECK(rt.SubmitAgentEvent({"selective","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
        for(int i=0;i<7;++i)CHECK(rt.AdvanceStep(10+i,{}).result.request.r_end==2);
        const auto policy=KvDependencies::Window({0,0,2,1});
        CHECK(rt.QueueTargets({{6,4}},1,policy));
        for(unsigned i=0;i<8;++i){rt.FinishMeasurements();rt.Tick(100+20*i,true);}
        const auto w=rt.FinishMeasurements();
        CHECK(w.truncated_rounds==5&&w.approximate_targets==3&&rt.pending_debt()==14);
        CHECK((secondary?w.background_secondary:w.background_primary)==5);
        CHECK(rt.snapshot().slots[6][3].computed&&rt.snapshot().exact_prefix[3]==0);
        ReadContract read;read.end=7;
        CHECK(rt.EnsureRead(read,0).action==BarrierAction::Blocked);
        CHECK(rt.EnsureRead(read,120).action==BarrierAction::Pass);
        CHECK(rt.snapshot().exact_prefix[3]==7&&!rt.pending_debt());
    }
}
void consumer(){
    for(unsigned test=0;test<4;++test){
        RuntimeConfig c;c.capacity=16;c.hidden_pool_bytes=16*8192;c.policy.timing_policy="on_demand";
        c.policy.chunk_size=1;c.policy.hysteresis_calm_window=0;
        if(test==3)c.policy.bounded_slack=1;
        HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
        CHECK(rt.SubmitAgentEvent({"read","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
        RouterInput in;in.features.valid=true;in.features.calibrated_low_risk=true;
        in.future_demand_probability=0;in.exit_risk={0,0,0,0};in.decode_ms={10,1,10,10};
        for(unsigned i=0;i<4;++i){
            in.features.observed_position=i;
            CHECK(rt.AdvanceStep(10+i,in).result.request.r_end==2);
        }
        KvConsumerDemand d(rt.snapshot(),{{2,4}},KvDependencies::Selected());
        in.features.observed_position=4;in.decode_ms={10,10,10,1};
        in.protect_output=test==1;in.features.calibrated_low_risk=test!=2;
        auto wrong=d;wrong.owner.reset();CHECK(rt.AdvanceStep(19,in,&wrong).status==StepStatus::Blocked);
        const auto result=rt.AdvanceStep(19,in,&d);
        CHECK(result.status==StepStatus::Produced&&result.result.request.r_end==4);
        CHECK(result.result.exact_dependency==(test!=0));
        CHECK(rt.AdvanceStep(19,in,&d).status==StepStatus::Blocked);
        CHECK(rt.committed_steps()==5);
        if(!test){
            CHECK(rt.pending_debt()==10&&rt.snapshot().exact_prefix[3]==0);
            CHECK(rt.snapshot().slots[4][3].computed&&!strict_slot(rt.snapshot().slots[4][3]));
            CHECK(rt.checkpoint_count()==4&&rt.ProbeReference(20).status==BackendStatus::UNAVAILABLE);
            CHECK(rt.EnsureTargets({{4,4}},1)&&rt.FinishMeasurements().replay==4);
        }
        CHECK(rt.snapshot().exact_prefix[3]==5&&!rt.pending_debt());
        CHECK(rt.FinishMeasurements().truncated_rounds==((test==0||test==3)?2u:0u));
    }
}
KvConsumerPolicy consumer_policy(const std::string & name){
    return KvConsumerPolicy::Parse(Json::ReadFile(std::string(HL_SOURCE_DIR)+"/experiments/consumer/"+name+".json"));
}
void consumer_config(){
    for(const auto * name:{"full","selected","window","no_time","partial","lookahead","lookahead_multi"}){
        const auto policy=consumer_policy(name);
        CHECK(KvConsumerPolicy::Parse(policy.ToJson()).ToJson().Dump()==policy.ToJson().Dump());
    }
    const auto config=std::string(HL_SOURCE_DIR)+"/experiments/consumer/window.json";
    const auto args=std::vector<std::string>{"hl","--mode","agent","--model","a","--prompt-file","p",
        "--experiment","custom","--consumer-config",config};
    for(auto target:{CliTarget::Cuda,CliTarget::Android})CHECK(ParseCli(args,target).consumer->budget.rounds==5);
    for(auto value:{"baseline","throughput","e1_equiv"}){
        auto bad=args;bad[2]=value;Throws([&]{ParseCli(bad,CliTarget::Cuda);});
    }
    auto bad=args;bad.insert(bad.end(),{"--barrier-mode-override","best_available"});
    Throws([&]{ParseCli(bad,CliTarget::Cuda);});
    auto j=consumer_policy("window").ToJson().object();
    for(const auto * key:{"recent","max_target_depth","max_optional_rounds","max_wait_ms","max_optional_ms","lookback","dependency"}){
        auto invalid=j;invalid[key]=-1;Throws([&]{KvConsumerPolicy::Parse(invalid);});
    }
    j["dependency"]="selected";Throws([&]{KvConsumerPolicy::Parse(j);});
    j["typo"]=1;Throws([&]{KvConsumerPolicy::Parse(j);});
    KvRecoveryBudget b{3,8};b.Reserve(2,2);b.Settle(2,7);CHECK(b.rounds==1&&b.service_ms==1);
    Throws([&]{b.Reserve(2,0.5);});b.Settle(0,9);CHECK(!b.service_ms);
}
void lookahead(){
    auto cfg=consumer_policy("lookahead");
    const auto a=*cfg.lookahead;
    CHECK(a.max_paired_rows==1);
    cfg.lookahead->max_paired_rows=4;Throws([&]{cfg.Validate();});
    cfg.lookahead=a;
    for(int i=0;i<5;++i){
        auto bad=cfg;
        if(i==0)bad.lookahead->min_observations=1;
        if(i==1)bad.lookahead->window=33;
        if(i==2)bad.lookahead->min_score=1.1;
        if(i==3)bad.tool_wait_only=true;
        if(i==4)bad.dependencies.mode=KvDependencyMode::Selected;
        Throws([&]{bad.Validate();});
    }
    KvLookahead predictor;
    Snapshot s;s.length=2;s.slots.resize(2);s.exact_prefix={2,2,0,0};
    for(unsigned p=0;p<2;++p)for(unsigned r=0;r<2;++r){
        auto & h=s.slots[p][r];h.valid=h.computed=h.exact_dependency=true;
        h.version=p+1;h.quality=ApproxQualityClass::EXACT_PREFIX;
    }
    std::vector<float> q(256),k(256);
    q[63]=q[191]=10;
    predictor.Observe(a,0,1,1,q,k);
    CHECK(!predictor.Predict(a,s));
    predictor.Observe(a,1,1,2,q,q);
    const auto hit=predictor.Predict(a,s);
    CHECK(hit&&hit->position==1&&hit->score>0.99);
    auto plan=KvRecoveryPlanner::Plan(s,{{hit->position,4}},4);
    CHECK(!plan.spans.empty()&&plan.spans.front().begin==0&&plan.closure_missing==4);
    auto strict=a;strict.min_score=1;CHECK(!predictor.Predict(strict,s));
    for(unsigned p:{0u,1u}){
        auto stale=s;++stale.slots[p][1].version;CHECK(!predictor.Predict(a,stale));
    }
    auto newer=s;++newer.prefix_epoch;CHECK(!predictor.Predict(a,newer));
    auto ready=s;ready.exact_prefix[3]=2;CHECK(!predictor.Predict(a,ready));
    s.reference_domain=ReferenceDomain::CUDA;
    const auto stamp=[](unsigned p){return KvResumeBoundary{p,2,p+1,1};};
    auto span=R2ReadySpan::Inspect(s,2,3,stamp);
    CHECK(span.Width(3)==2&&span.Width(1)==1&&span.Width(3,3,true)==0&&span.Width(3,2,true)==2);
    CHECK(R2ReadySpan::Inspect(s,1,3,stamp).ready==1);
    newer.reference_domain=ReferenceDomain::CUDA;
    CHECK(R2ReadySpan::Inspect(newer,2,3,stamp).ready==0);
    CHECK(!span.Width(3,0,true)&&span.Width(3,0,false)==2&&span.Width(3,1,true)==2);
    ++s.slots[1][1].version;
    CHECK(R2ReadySpan::Inspect(s,2,3,stamp).ready==1);
    s.exact_prefix[2]=1;
    CHECK(!R2ReadySpan::Inspect(s,2,3,stamp).ready);
    s.slots[0][2]=s.slots[0][1];s.slots[1][1].version=2;
    const auto mixed=[](unsigned p){return KvResumeBoundary{p,p?2u:3u,p+1,1};};
    CHECK(R2ReadySpan::LeadingR3(s,2,3,mixed)==1);
    CHECK(!R2ReadySpan::LeadingR3(s,2,2,mixed)&&!R2ReadySpan::LeadingR3(s,1,3,mixed));
    CHECK(!R2ReadySpan::LeadingR3(s,2,3,stamp));
    ++s.slots[0][2].version;CHECK(!R2ReadySpan::LeadingR3(s,2,3,mixed));
    --s.slots[0][2].version;++s.slots[1][1].version;CHECK(!R2ReadySpan::LeadingR3(s,2,3,mixed));
    PolicyConfig policy;
    Coordinator planner(profile(),policy,true);
    AdmissionContext ctx;ctx.strict=ctx.joint_cuda=true;ctx.secondary_available=false;ctx.resumable_tokens=3;
    RecoveryJob job;job.end=3;job.current_depth=2;job.target_depth=4;
    for(unsigned rows=0;rows<=3;++rows){
        ctx.allowance=KvRecoveryBudget{2*rows,1000};
        auto plan=planner.PlanRecovery(job,ctx);
        CHECK(rows?(plan.action==Affinity::HTP_REPAIR&&plan.batch==rows):plan.action==Affinity::DEFER_HOLD);
    }
    ctx.qos=QoS::YELLOW;CHECK(planner.PlanRecovery(job,ctx).batch==1);
    ctx.probe_known=true;CHECK(planner.PlanRecovery(job,ctx).batch==2);
    ctx.qos=QoS::RED;CHECK(planner.PlanRecovery(job,ctx).action==Affinity::DEFER_HOLD);
    k[0]=std::numeric_limits<float>::quiet_NaN();predictor.Observe(a,1,1,2,q,k);
    CHECK(!predictor.Predict(a,s));
}
void wide_joint(){
    auto cfg=consumer_policy("lookahead_multi");
    cfg.lookahead->max_paired_rows=31;
    Throws([&]{cfg.Validate();});
    for(auto mode:{JointProjection::Grouped,JointProjection::Native}){
        cfg.lookahead->projection=mode;cfg.Validate();
        const auto parsed=KvConsumerPolicy::Parse(cfg.ToJson());
        CHECK(parsed.lookahead->max_paired_rows==31&&parsed.lookahead->projection==mode);
        auto bad=cfg;bad.lookahead->max_paired_rows=32;Throws([&]{bad.Validate();});
        GraphRequest r;r.snapshot.reference_domain=ReferenceDomain::CUDA;
        r.end=31;r.r_begin=2;r.recovery=r.skip_tok_embd=r.skip_lm_head=true;
        r.joint_projection=mode;r.hidden.resize(31*2048);
        validate_graph(r,false,true);
        Throws([&]{validate_graph(r);});Throws([&]{validate_graph(r,true,true);});
        r.snapshot.reference_domain=ReferenceDomain::HEXAGON;Throws([&]{validate_graph(r,false,true);});
        r.snapshot.reference_domain=ReferenceDomain::CUDA;r.end=32;r.hidden.resize(32*2048);
        Throws([&]{validate_graph(r,false,true);});
        Coordinator planner(profile(),PolicyConfig{},true);
        AdmissionContext ctx;ctx.strict=ctx.joint_cuda=true;ctx.secondary_available=false;
        ctx.joint_projection=mode;ctx.resumable_tokens=31;
        RecoveryJob job;job.end=31;job.current_depth=2;job.target_depth=4;
        CHECK(planner.PlanRecovery(job,ctx).batch==31);
        ctx.allowance=KvRecoveryBudget{15,2000};CHECK(planner.PlanRecovery(job,ctx).batch==7);
        ctx.qos=QoS::YELLOW;CHECK(planner.PlanRecovery(job,ctx).batch==1);
        ctx.probe_known=true;CHECK(planner.PlanRecovery(job,ctx).batch==2);
        ctx.qos=QoS::RED;CHECK(planner.PlanRecovery(job,ctx).action==Affinity::DEFER_HOLD);
        ctx.qos=QoS::GREEN;ctx.headroom_bytes=1;
        CHECK(planner.PlanRecovery(job,ctx).action==Affinity::DEFER_HOLD);
    }
    std::vector<std::string> args={"cli","--mode","agent","--experiment","custom","--model","m","--prompt-file","p",
        "--joint-rows","16","--consumer-config",std::string(HL_SOURCE_DIR)+"/experiments/consumer/lookahead_two.json","--joint-projection","native"};
    auto p=ParseCli(args,CliTarget::Cuda);CHECK(p.consumer->lookahead->max_paired_rows==16);
    CHECK(p.consumer->lookahead->projection==JointProjection::Native);
    Throws([&]{ParseCli(args,CliTarget::Android);});
    args.back()="unknown";Throws([&]{ParseCli(args,CliTarget::Cuda);});
}
void selected_history(){
    const auto cfg=consumer_policy("selected_r3");
    CHECK(cfg.selected_history()&&cfg.max_target_depth==3);
    std::vector<std::string> args={"cli","--mode","accuracy","--experiment","custom","--model","m",
        "--dataset-file","samples","--config",std::string(HL_SOURCE_DIR)+"/configs/token_adaptive.json",
        "--consumer-config",std::string(HL_SOURCE_DIR)+"/experiments/consumer/selected_r3.json",
        "--token-exit-config",std::string(HL_SOURCE_DIR)+"/experiments/token_exit/experimental_logits.json",
        "--accuracy-kind","selected_dedicated"};
    CHECK(ParseCli(args,CliTarget::Cuda).consumer->selected_history());
    Throws([&]{ParseCli(args,CliTarget::Android);});
    args.back()="selected_history";
    CHECK(ParseCli(args,CliTarget::Cuda).consumer->selected_history());
    args.back()="decode_profile";
    args.insert(args.end(),{"--capacity","512","--decode-control","reuse"});
    Throws([&]{ParseCli(args,CliTarget::Cuda);}); // No optional work in the profiling control.
    args[12]=std::string(HL_SOURCE_DIR)+"/experiments/consumer/selected_reuse.json";
    CHECK(ParseCli(args,CliTarget::Cuda).decode_control=="reuse");
    for(auto arm:{"generic","direct","resident"}){
        args.back()=arm;CHECK(ParseCli(args,CliTarget::Cuda).decode_control==arm);
    }
    args.back()="invalid";Throws([&]{ParseCli(args,CliTarget::Cuda);});
    CHECK(KvConsumerPolicy::Parse(cfg.ToJson()).lookahead->stride==6);
    for(int i=0;i<4;++i){
        auto bad=cfg;
        if(i==0)bad.lookahead->projection=JointProjection::Compact;
        if(i==1)bad.lookahead->stride=0;
        if(i==2)bad.max_target_depth=2;
        if(i==3)bad.lookahead->alpha=0;
        Throws([&]{bad.Validate();});
    }
    Snapshot s;s.reference_domain=ReferenceDomain::CUDA;s.slots.resize(8);s.length=6;s.exact_prefix={6,6,0,0};
    KvLookahead predictor;auto a=*cfg.lookahead;
    std::vector<float> q(256),zero(256);q[63]=q[191]=10;
    for(unsigned p=0;p<s.length;++p){
        for(unsigned r=1;r<=4;++r)
            s.slots[p][r-1]={true,r<=2,r<=2,std::min(r,2u),NumericClass::REFERENCE,
                r<=2?ApproxQualityClass::EXACT_PREFIX:ApproxQualityClass::REUSE_APPROX,p+1,1};
        predictor.Observe(a,p,1,p+1,q,p==1||p==4?q:zero);
    }
    auto hits=predictor.Rank(a,s);
    CHECK(hits.size()==2&&hits[0].position+hits[1].position==5);
    auto stale=s;++stale.slots[1][1].version;
    CHECK(predictor.Rank(a,stale).empty()); // Only five valid observations remain.
    a.min_observations=5;
    auto valid=predictor.Rank(a,stale);
    CHECK(valid.size()==1&&valid.front().position==4);
    ++stale.slots[5][1].version;
    CHECK(predictor.Rank(a,stale).empty());
    ReadContract read;read.end=s.length;read.round=4;
    CHECK(DemandDrivenCausalBarrier{}.Check(s,read).action==BarrierAction::Blocked);
    read.mode=ReadMode::SELECTED_HISTORY;
    CHECK(DemandDrivenCausalBarrier{}.Check(s,read).action==BarrierAction::Pass);
    stale=s;stale.slots[3][2].valid=false;
    CHECK(DemandDrivenCausalBarrier{}.Check(stale,read).action==BarrierAction::Blocked);
    GraphRequest r;r.snapshot=s;r.selected={1,4};r.begin=1;r.end=5;r.r_begin=2;r.r_end=3;
    r.recovery=r.skip_tok_embd=r.skip_lm_head=true;
    r.joint_projection=JointProjection::Native;r.hidden.resize(4096);validate_graph(r,false,true);
    for(const auto & ids:std::vector<std::vector<unsigned>>{{1,1,4},{1,3,2,4},{1,6}}){
        r.selected=ids;Throws([&]{validate_graph(r,false,true);});
    }
}
void lookahead_edge(){
    for(int option=0;option<4;++option){
        auto cfg=causal_config();cfg.consumer=consumer_policy("lookahead");
        cfg.policy.timing_policy="demand_aware";cfg.policy.affinity_mode="gpu_only";
        cfg.policy.max_gpu_batch=1;
        if(option==2)cfg.consumer->budget.rounds=1;
        auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
        hp->transform_result=[&](const GraphRequest & r,StagedResult & x){
            if(!r.preview_r3||option==3)return;
            x.preview_q.assign(256,0);x.preview_k.assign(256,0);
            x.preview_q[63]=x.preview_q[191]=10;
            if(r.begin==1)x.preview_k=x.preview_q;
        };
        HeteroLoopRuntime rt(profile(),std::make_unique<MockBackend>(profile(),false,hp,4,ReferenceDomain::HEXAGON),
            std::make_unique<MockBackend>(profile(),true,gp,4,ReferenceDomain::HEXAGON,option!=1),cfg);
        CHECK(rt.SubmitAgentEvent({"read","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
        for(int i=0;i<2;++i){
            auto step=rt.AdvanceStep(i,{});
            CHECK(step.status==StepStatus::Produced&&step.result.request.r_end==2);
            CHECK(step.result.request.preview_r3==(option==0||option==3));
        }
        const auto w=rt.FinishMeasurements();
        CHECK(!w.background_primary&&w.background_secondary==(option==0?2u:0u));
        CHECK(w.background_secondary==w.optional_reserved&&rt.snapshot().exact_prefix[3]==(option==0?1u:0u));
        ReadContract r;r.end=2;
        CHECK(rt.EnsureRead(r,120).action==BarrierAction::Pass&&rt.snapshot().exact_prefix[3]==2);
    }
}
void consumer_auto(){
    for(unsigned test=0;test<6;++test){
        RuntimeConfig c;c.capacity=16;c.hidden_pool_bytes=16*8192;c.policy.timing_policy="on_demand";
        c.policy.chunk_size=1;c.policy.hysteresis_calm_window=0;c.consumer=consumer_policy("selected");
        if(test==1)c.policy.bounded_max_round_gap=1;
        if(test==2)c.consumer->max_wait_ms=0.01;
        if(test==3)c.consumer->budget.rounds=1;
        unsigned selected=0;
        c.select_history=[&](const KvConsumerSignals & s){
            CHECK(s.stage==AgentStage::TOOL_CALL&&!s.background&&s.end>0);
            if(s.depth==4)++selected;
            return std::vector<KvTarget>{{s.end>1?s.end-2:0,s.depth}};
        };
        HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
        CHECK(rt.SubmitAgentEvent({"read","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
        RouterInput in;in.features.valid=true;in.features.calibrated_low_risk=true;
        in.future_demand_probability=0;in.exit_risk={0,0,0,0};in.decode_ms={10,1,10,10};
        for(unsigned i=0;i<4;++i){in.features.observed_position=i;CHECK(rt.AdvanceStep(10+i,in).result.request.r_end==2);}
        in.features.observed_position=4;in.decode_ms={10,10,10,1};
        in.protect_output=test==4;in.features.calibrated_low_risk=test!=5;
        const auto result=rt.AdvanceStep(19,in);
        CHECK(result.status==StepStatus::Produced&&result.result.request.r_end==4);
        CHECK(result.result.exact_dependency==bool(test)&&selected==unsigned(test<4));
        const auto w=rt.FinishMeasurements();
        CHECK(w.optional_reserved==(test<2?2u:0u)&&w.strict_rounds==(test?8u:0u));
        if(test==2||test==3)CHECK(w.budget_holds);
        if(!test)CHECK(rt.snapshot().slots[2][3].computed&&!rt.snapshot().slots[3][3].computed);
        CHECK(rt.EnsureTargets({{4,4}},1)&&rt.snapshot().exact_prefix[3]==5);
    }
}
void consumer_async(){
    for(unsigned test=0;test<4;++test){
        auto c=causal_config();c.consumer=consumer_policy(test==0?"full":test==1?"window":test==2?"no_time":"selected");
        c.policy.timing_policy="demand_aware";c.policy.affinity_mode=test==1?"htp_only":"gpu_only";
        if(test==3)c.consumer->budget.rounds=1;
        HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
        AgentEvent e{"read","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest};
        CHECK(rt.SubmitAgentEvent(e)==EventDisposition::Accepted);
        for(unsigned i=0;i<7;++i)CHECK(rt.AdvanceStep(i,{}).result.request.r_end==2);
        rt.Tick(1,true);CHECK(rt.FinishMeasurements().optional_reserved==0);
        e.stage=AgentStage::TOOL_WAIT;e.kind=AgentEventKind::ToolIssued;e.call_id="one";e.revision=2;e.monotonic_us=2000;
        CHECK(rt.SubmitAgentEvent(e)==EventDisposition::Accepted);
        for(unsigned i=0;i<8;++i){rt.FinishMeasurements();rt.Tick(20+i*20,true);}
        auto w=rt.FinishMeasurements();
        CHECK(w.optional_reserved==(test==0?4u:test==1?5u:0u));
        CHECK(w.background_primary+w.background_secondary==w.optional_reserved);
        if(test!=1)CHECK(w.budget_holds);
        if(test==0||test==2)CHECK(w.budget_holds==1);
        if(test==1)CHECK(w.background_primary==5&&rt.snapshot().exact_prefix[3]==0);
        const auto remaining=rt.remaining_budget().rounds;
        e.stage=AgentStage::RESULT_REASONING;e.kind=AgentEventKind::ToolReturned;e.revision=3;e.monotonic_us=200000;
        CHECK(rt.SubmitAgentEvent(e)==EventDisposition::Accepted);
        ReadContract r;r.end=7;
        CHECK(rt.EnsureRead(r,120).action==BarrierAction::Pass&&rt.snapshot().exact_prefix[3]==7);
        CHECK(rt.remaining_budget().rounds==remaining&&rt.FinishMeasurements().strict_rounds==(test==0?10u:14u));
        e.turn_id=2;e.revision=1;e.kind=AgentEventKind::StartRequest;e.call_id="";e.stage=AgentStage::PLANNING;
        CHECK(rt.SubmitAgentEvent(e)==EventDisposition::Accepted&&rt.remaining_budget().rounds==c.consumer->budget.rounds);
    }
}
void consumer_limits(){
    auto c=causal_config();c.consumer=consumer_policy("selected");c.hidden_pool_bytes=8192;
    HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,std::make_shared<MockProbe>()),c);
    CHECK(rt.SubmitAgentEvent({"read","",1,1,0,AgentStage::TOOL_CALL,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    for(unsigned i=0;i<4;++i)CHECK(rt.AdvanceStep(i,{}).result.request.r_end==2);
    CHECK(!rt.EnsureTargets({{3,4}},1,KvDependencies::Selected())); // no H2, replay costs four
    CHECK(rt.QueueTargets({{3,4}},1,KvDependencies::Selected()));
    CHECK(!rt.FinishMeasurements().optional_reserved);
    CHECK(rt.EnsureTargets({{0,4}},1,KvDependencies::Selected()));
    CHECK(rt.remaining_budget().rounds==0);
    CHECK(rt.QueueTargets({{3,4}},1));
    CHECK(rt.FinishMeasurements().optional_reserved==2);
    ReadContract read;read.end=4;
    CHECK(rt.EnsureRead(read,0).action==BarrierAction::Blocked);
    CHECK(rt.EnsureRead(read,120).action==BarrierAction::Pass);
    CHECK(rt.snapshot().exact_prefix[3]==4&&rt.remaining_budget().rounds==0);
}
void consumer_router(){
    Coordinator co(profile(),PolicyConfig{},true);
    ChunkContext x;x.stage=AgentStage::TOOL_CALL;x.resources.probe_known=true;x.free_checkpoints=5;
    x.forecast.predicted_tool_window_ms=100;
    Snapshot s;s.length=4;s.slots.resize(4);s.exact_prefix={4,4,0,0};x.resume_depth.assign(4,2);
    x.resources.allowance=KvRecoveryBudget{2,20};
    const auto cost=co.EstimateChunk(s,x).costs[1];
    CHECK(cost.primary_batches+cost.secondary_batches==1&&cost.masked_ms>0&&cost.expected_stall_ms>=8);
    x.resources.allowance->rounds=0;CHECK(!co.EstimateChunk(s,x).costs[1].masked_ms);
    x.resources.allowance->rounds=100;x.sparse_selection=true;CHECK(!co.EstimateChunk(s,x).costs[1].masked_ms);
    AdmissionContext a;a.allowance=KvRecoveryBudget{2,20};a.probe_known=true;a.resumable_tokens=1;
    RecoveryJob j;j.begin=0;j.end=4;j.current_depth=2;j.target_depth=4;
    CHECK(co.PlanRecovery(j,a).batch==1);
    a.allowance->rounds=0;CHECK(co.PlanRecovery(j,a).action==Affinity::DEFER_HOLD);
    a.need=RecoveryNeed::BlockedRead;CHECK(co.PlanRecovery(j,a).staging_bytes);
    a.qos=QoS::URGENT;CHECK(!co.PlanRecovery(j,a).staging_bytes);
    const KvConsumerSignals in{4,3,AgentStage::TOOL_CALL,QoS::GREEN,true,{},{},1,5,{2,10}};
    for(auto t:{KvTarget{4,3},KvTarget{3,4},KvTarget{1,0}})
        Throws([&]{SelectKvTargets({},in,[&](const auto &){return std::vector<KvTarget>{t};});});
}
void join_repair(){
    auto c=causal_config();c.policy.affinity_mode="gpu_only";
    auto gpu=std::make_shared<MockProbe>();gpu->wall_delay_ms=20;
    HeteroLoopRuntime rt(profile(),backend(false,std::make_shared<MockProbe>()),backend(true,gpu),c);
    CHECK(rt.AdvanceStep(10,{}).result.request.r_end==2);
    CHECK(rt.QueueTargets({{0,4}},1));
    CHECK(rt.EnsureTargets({{0,4}},1));
    auto w=rt.FinishMeasurements();
    CHECK(w.background_secondary==2&&w.catchup==0&&w.discarded_repair==0&&rt.snapshot().exact_prefix[3]==1);
}
void lost_boundary(){
    auto c=causal_config();c.hidden_pool_bytes=8192;
    auto hp=std::make_shared<MockProbe>();
    hp->transform_result=[](const GraphRequest & r,StagedResult & x){if(r.begin==3&&r.r_end==2)x.features.logits_entropy=5;};
    HeteroLoopRuntime rt(profile(),backend(false,hp),backend(true,std::make_shared<MockProbe>()),c);
    for(int i=0;i<3;++i)CHECK(rt.AdvanceStep(10+i,{}).result.request.r_end==2);
    const auto s=rt.snapshot();
    CHECK(rt.AdvanceStep(13,{}).result.request.r_end==3);
    const auto w=rt.FinishMeasurements();
    CHECK(w.replay==6&&w.catchup==7&&w.resumed==1&&w.foreground==9);
    for(unsigned p=0;p<3;++p)CHECK(rt.snapshot().slots[p][1].version==s.slots[p][1].version);
    CHECK(rt.snapshot().exact_prefix[3]==0);
}
void suspended_conflict(){
    for(bool cancel:{false,true}){
        Rig r;r.seed(10,2);auto p=policy();p.min_depth=2;
        r.probe->transform_result=[](const GraphRequest &,StagedResult & x){x.features.logits_entropy=7;};
        auto x=r.session.AdvanceAdaptiveStep({"s",1,1},11,p,true,{},{},[&](const ReadContract & read){
            CHECK(read.round==3&&read.end==1&&r.kv.AcquireSnapshot().length==1);
            if(cancel)r.session.Cancel();else r.seed(77,4);
            return true;
        });
        CHECK(x.status==(cancel?StepStatus::Cancelled:StepStatus::Blocked));
        CHECK(!r.session.committed_steps()&&r.kv.AcquireSnapshot().length==1&&!r.kv.Stats().pending);
    }
}
void round_ancestry(){
    {
        Rig inherited;inherited.seed(10,1);
        inherited.owner.Control([](KvManager & kv){CHECK(kv.Materialize(0,1,2)&&kv.Materialize(0,1,3));}).get();
        GraphRequest r;r.begin=1;r.end=2;r.r_end=3;r.tokens={11};r.device_generation=inherited.owner.generation();
        auto result=inherited.owner.Submit(inherited.kv.Prepare(r)).get();
        CHECK(inherited.owner.Commit(result).get()==CommitStatus::Committed);
        inherited.owner.Control([](KvManager & kv){CHECK(kv.Materialize(1,2,4));}).get();
        const auto s=inherited.kv.AcquireSnapshot();
        CHECK(s.slots[1][3].materialized_from==3&&s.slots[1][3].max_round_gap==2&&s.slots[1][3].oldest_approx==0);
    }
    Rig r;r.seed(10,2);r.owner.Control([](KvManager & kv){CHECK(kv.Materialize(0,1,3)&&kv.Materialize(0,1,4));}).get();
    GraphRequest q;q.begin=1;q.end=2;q.tokens={11};q.device_generation=r.owner.generation();
    auto x=r.owner.Submit(r.kv.Prepare(q)).get();CHECK(r.owner.Commit(x).get()==CommitStatus::Committed);
    const auto s=r.kv.AcquireSnapshot();
    CHECK(strict_slot(s.slots[1][0])&&strict_slot(s.slots[1][1])&&!strict_slot(s.slots[1][2])&&!strict_slot(s.slots[1][3]));
    q.begin=0;q.end=1;q.fixed_token_replay=true;Throws([&]{r.kv.Prepare(q);});
    q.tokens={10};x=r.owner.Submit(r.kv.Prepare(q)).get();CHECK(r.owner.Commit(x).get()==CommitStatus::Committed);
    const auto after=r.kv.AcquireSnapshot();
    CHECK(after.slots[1][1].version==s.slots[1][1].version&&!after.slots[1][2].valid&&!after.slots[1][3].valid);
    CHECK(r.kv.Stats().preserved_replay_slots==2&&r.kv.Stats().invalidated_computed==2);
    x=r.owner.Submit(r.kv.Prepare(q)).get();x.slices[1].data.front()^=1;
    CHECK(r.owner.Commit(x).get()==CommitStatus::Committed);
    CHECK(strict_slot(r.kv.AcquireSnapshot().slots[1][0])&&!r.kv.AcquireSnapshot().slots[1][1].valid);
}
int main(int argc,char ** argv){try{if(argc!=2)throw std::invalid_argument("test name");const std::string s=argv[1];
    if(s=="signals")signals();else if(s=="staged")staged();else if(s=="equivalence")full_equivalence();else if(s=="conflicts")conflicts();
    else if(s=="cancellation")cancellation();else if(s=="contracts")contracts();else if(s=="mixed_rebuild")mixed_rebuild();else if(s=="runtime"){runtime();result_residency();}
    else if(s=="demand_resume")demand_resume();else if(s=="sparse_targets")sparse_targets();else if(s=="async_targets")async_targets();else if(s=="lost_boundary")lost_boundary();
    else if(s=="partial_prefill")partial_prefill();else if(s=="partial_limits")partial_limits();else if(s=="partial_ticket")partial_ticket();
    else if(s=="suspended_conflict")suspended_conflict();else if(s=="round_ancestry")round_ancestry();
    else if(s=="selective")selective();else if(s=="windowed")windowed();else if(s=="preview_guard")preview_guard();
    else if(s=="selective_async")selective_async();
    else if(s=="consumer")consumer();else if(s=="join_repair")join_repair();
    else if(s=="consumer_auto")consumer_auto();else if(s=="consumer_async")consumer_async();
    else if(s=="consumer_limits")consumer_limits();else if(s=="consumer_router")consumer_router();
    else if(s=="consumer_config")consumer_config();
    else if(s=="lookahead")lookahead();
    else if(s=="lookahead_edge")lookahead_edge();
    else if(s=="wide_joint")wide_joint();
    else if(s=="selected_history")selected_history();
    else if(s=="bounded_priority")bounded_priority();
    else if(s=="guarded_chunks")guarded_chunks();else if(s=="stage_recovery")stage_recovery();
    else if(s=="reader_priority")reader_priority();
    else if(s=="tool_handler")tool_handler();
    else if(s=="checkpoint_pressure")checkpoint_pressure();else if(s=="agent_generation")agent_generation();else throw std::invalid_argument("test name");
    std::cout<<s<<": PASS\n";return 0;}catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}}
