#include "agent/agent_loop.h"
#include "backends/llama_cpp/plane_residency.h"
#include "backends/llama_cpp/adapter.h"
#include "backends/mock/mock_backend.h"
#include "runtime/cli_config.h"
#include "runtime/r2_pipeline.h"
#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>
using namespace heteroloop;
namespace {
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::to_string(__LINE__)+" " #x);}while(false)
template<class F>void rejects(F f){
    try{f();}catch(const std::exception &){return;}throw std::runtime_error("missing rejection");
}
Profile profile(){return Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/cuda_accuracy.json");}
RuntimeConfig config(bool adaptive){
    RuntimeConfig c;c.capacity=256;c.hidden_pool_bytes=1024*1024;c.capture_device_snapshots=true;
    c.reuse_snapshot_rows=true;
    if(adaptive){
        c.token_exit=TokenExitPolicy::Load(std::string(HL_SOURCE_DIR)+"/experiments/token_exit/joint_chunk.json");
        c.policy.affinity_mode="gpu_only";
        c.forecast_chunk=[](const ChunkSignals &){ChunkForecast f;f.predicted_tool_window_ms=100;f.future_demand_probability=1;return f;};
    }else c.policy=PolicyConfig::Ablation(0);
    return c;
}
struct Rig {
    std::shared_ptr<MockProbe> hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    HeteroLoopRuntime rt;
    std::ostringstream logs;
    TelemetryEmitter telemetry{logs};
    double now=0;
    unsigned action=0,index=0,observed=0;
    std::atomic<unsigned> executed{0};
    std::vector<AgentEvent> events;
    std::vector<std::string> replies;
    std::vector<int> values;
    bool slow=false,fail=false;
    explicit Rig(bool adaptive=true):rt(profile(),std::make_unique<MockBackend>(profile(),false,hp,4,ReferenceDomain::CUDA,true),
        std::make_unique<MockBackend>(profile(),true,gp,4,ReferenceDomain::CUDA,true),config(adaptive)){
        hp->transform_result=[](const GraphRequest & r,StagedResult & x){
            if(!r.skip_lm_head)x.logits.resize(256,0);
        };
    }
    ToolRegistry tools(bool pure=false){
        ToolRegistry tools;
        for(const std::string name:{"add","mul"}){
            tools.Add(name,{{{"a",ToolType::Integer},{"b",ToolType::Integer}},[this](const ToolCall & call,const std::atomic_bool & cancel){
                ++executed;
                if(fail)throw std::runtime_error("handler failed");
                if(slow)for(int i=0;i<60&&!cancel.load();++i)std::this_thread::sleep_for(std::chrono::milliseconds(1));
                const int a=int(call.arguments.at("a").number()),b=int(call.arguments.at("b").number());
                return Json(call.name=="add"?a+b:a*b);
            },pure});
        }
        return tools;
    }
    AgentHooks hooks(){
        AgentHooks h;h.telemetry=&telemetry;h.now_ms=[this]{return ++now;};
        h.observe=[this]{ResourceSample s;s.now_ms=++now;rt.ObserveResources(s);++observed;};
        h.event=[this](const AgentEvent & event){
            events.push_back(event);
            if(event.kind==AgentEventKind::ToolIssued)CHECK(rt.AdvanceStep(1,{}).status==StepStatus::Blocked);
        };
        h.format_result=[this](const ToolCall &,const Json & result){
            values.push_back(int(result.number()));
            return AgentTokens{60,int32_t(result.number()),62};
        };
        h.begin_action=[this](const std::string & grammar){CHECK(grammar.find("root ::=")==0);++action;index=0;};
        h.select=[this](const std::vector<float> & logits){
            CHECK(logits.size()==256);
            return int32_t(static_cast<unsigned char>(replies.at(action-1).at(index++)));
        };
        h.piece=[](int32_t t){return std::string(1,char(t));};
        return h;
    }
};
const std::string add=R"({"tool":"add","args":{"a":7,"b":5}})";
const std::string mul=R"({"tool":"mul","args":{"a":12,"b":3}})";
const std::string done=R"({"final":"36"})";
void turns(bool adaptive,bool reuse,unsigned batch=1){
    Rig r(adaptive);r.replies={add,mul,done,R"({"final":"a}\"b"})"};r.slow=adaptive&&reuse;
    AgentOptions o;o.max_result_tokens=10;o.reuse_prefix=reuse;
    o.prefill_batch=batch;
    AgentLoop loop(r.rt,"test",r.tools(),r.hooks());
    auto first=loop.Run({1,2,3},o);
    CHECK(first.answer=="36"&&first.calls==2&&first.result_tokens==6&&r.executed==2);
    CHECK(r.values==std::vector<int>({12,36})&&first.protected_predictions>=add.size()+mul.size());
    CHECK(first.prefilled+first.reused==3+(3+add.size()+3)+(3+add.size()+3+mul.size()+3));
    CHECK(reuse?first.prefilled==9:first.reused==0);
    CHECK(first.transcript.size()==first.generated+9&&r.rt.snapshot().length+1==first.transcript.size());
    auto prompt=first.transcript;prompt.push_back(23);
    const auto second=loop.Run(prompt,o);
    CHECK(second.calls==0&&second.answer=="a}\"b"&&r.executed==2);
    CHECK(reuse?second.reused>=3+add.size()+mul.size():second.reused==0);
    CHECK(second.prefilled+second.reused==prompt.size());
    std::vector<std::string> ids;
    for(const auto & e:r.events)if(e.kind==AgentEventKind::ToolIssued||e.kind==AgentEventKind::ToolReturned)ids.push_back(e.call_id);
    CHECK(ids==std::vector<std::string>({"1-1","1-1","1-2","1-2"}));
    unsigned shallow=0,protected_count=0;
    std::istringstream log(r.logs.str());std::string line;
    while(std::getline(log,line)){
        const auto row=Json::Parse(line);
        if(row.at("event").string()!="agent_sample")continue;
        if(row.at("protected").boolean()){CHECK(row.at("depth").number()==4);++protected_count;}
        if(row.at("depth").number()<4)++shallow;
    }
    CHECK(protected_count==first.protected_predictions+second.protected_predictions);
    CHECK(adaptive?shallow>0:shallow==0);
    if(adaptive&&reuse)CHECK(r.rt.FinishMeasurements().background_secondary>0);
    loop.Close();loop.Close();rejects([&]{loop.Run({1},o);});
}
void handoff(){
    Rig r;r.replies={add,done,done};
    AgentLoop loop(r.rt,"handoff",r.tools(),r.hooks());
    AgentOptions options;options.retain_for_next_turn=true;options.reuse_prefix=false;options.max_result_tokens=8;
    rejects([&]{loop.Run({1,2},options);});
    options.reuse_prefix=true;
    auto first=loop.Run({1,2},options);
    const auto ready=r.rt.snapshot();
    CHECK(ready.length+1==first.transcript.size()&&ready.exact_prefix[3]==ready.length);
    CHECK(!r.rt.pending_debt()&&r.executed==1);
    first.transcript.push_back(28);
    options.retain_for_next_turn=false;
    auto last=loop.Run(first.transcript,options);
    CHECK(last.reused==ready.length&&last.prefilled==2&&r.executed==1);
    CHECK(r.logs.str().find("agent_handoff")!=std::string::npos);
    loop.Close();
}
void cache(){
    for(unsigned mode=0;mode<3;++mode){
        Rig r(false);
        r.replies={add,add,R"({"tool":"mul","args":{"a":7,"b":5}})",done,add,done};
        AgentOptions o;o.max_result_tokens=10;o.reuse_tool_results=mode!=1;
        AgentLoop loop(r.rt,"cache",r.tools(mode!=0),r.hooks());
        auto first=loop.Run({1},o);
        CHECK(first.calls==3&&first.cache_hits==(mode==2?1u:0u));
        CHECK(r.values==std::vector<int>({12,12,35}));
        CHECK(r.executed==3-first.cache_hits);
        first.transcript.push_back(18);
        auto next=loop.Run(first.transcript,o);
        CHECK(!next.cache_hits&&next.calls==1&&r.executed==4-first.cache_hits);
        unsigned issued=0,returned=0;
        for(const auto & event:r.events){
            issued+=event.kind==AgentEventKind::ToolIssued;
            returned+=event.kind==AgentEventKind::ToolReturned;
        }
        CHECK(issued==returned&&issued==r.executed);
        loop.Close();
    }
}
void schema(){
    {
        ToolRegistry tools;tools.Add("lookup",{{{"key",ToolType::String},{"local",ToolType::Boolean}},
            [](const ToolCall &,const std::atomic_bool &){return Json(1);},false,"Check the local index."});
        const auto instructions=tools.Instructions();
        CHECK(instructions.find(R"({"tool":"lookup","args":{"key":<string>,"local":<boolean>}})")!=std::string::npos);
        CHECK(instructions.find("Check the local index.")!=std::string::npos);
        CHECK(tools.Grammar(true,false).find("lookup")!=std::string::npos);
        CHECK(tools.Grammar(false,true).find("lookup")==std::string::npos);
    }
    for(const auto & response:std::vector<std::string>{
        R"({"tool":"bad","args":{"a":7,"b":5}})",R"({"tool":"add","args":{"a":"7","b":5}})",
        R"({"tool":"add","args":{"a":7,"b":3.1}})",R"({"tool":"add","args":{"a":7,"a":8,"b":3}})",
        R"({"tool":"add","args":{"a":7,"b":1,"x":2}})",R"({"tool":"add","args":{"a":7,"b":10000}})",
        R"({"tool":"add","args":{"a":7}})",R"({"final":"no","tool":"add"})"}){
        Rig r;r.replies={response};AgentLoop loop(r.rt,"bad",r.tools(),r.hooks());
        rejects([&]{loop.Run({1});});CHECK(!r.executed&&r.rt.AdvanceStep(1,{}).status==StepStatus::Cancelled);
    }
}
void failures(){
    for(unsigned i=0;i<8;++i){
        Rig r;r.replies={add,done};AgentOptions o;o.max_result_tokens=8;
        auto h=r.hooks();
        if(i==0)o.max_action_tokens=4;
        if(i==1)o.max_calls=0;
        if(i==2)o.max_result_tokens=240;
        if(i==3){o.timeout_ms=1;r.slow=true;}
        if(i==4)r.fail=true;
        if(i==5)o.max_result_tokens=2;
        if(i==6){r.slow=true;h.cancelled=[&]{return r.executed>0;};}
        if(i==7)h.cancelled=[&]{return !r.events.empty()&&r.events.back().kind==AgentEventKind::ToolIssued;};
        AgentLoop loop(r.rt,"fail",r.tools(),std::move(h));
        rejects([&]{loop.Run({1,2,3},o);});rejects([&]{loop.Run({1,2,3},o);});
        CHECK(r.executed==(i<3||i==7?0u:1u));
    }
}
void prefix(){
    Rig r(false);
    CHECK(r.rt.SubmitAgentEvent({"p","",1,1,0,AgentStage::PLANNING,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    for(auto token:{4,5,6})CHECK(r.rt.AdvanceStep(token,{}).status==StepStatus::Produced);
    const auto epoch=r.rt.snapshot().prefix_epoch;
    rejects([&]{r.rt.AlignPrompt("other",{4,5,7},true);});
    CHECK(r.rt.AlignPrompt("p",{4,5,6},true)==2); // recompute final logits
    CHECK(r.rt.snapshot().length==2&&r.rt.snapshot().prefix_epoch!=epoch);
    CHECK(r.rt.AdvanceStep(7,{}).status==StepStatus::Produced);
    CHECK(r.rt.AlignPrompt("p",{4,5,7,8},true)==3);
    CHECK(r.rt.AlignPrompt("p",{4,9,7,8},true)==1);
    CHECK(r.rt.AlignPrompt("p",{4,9},false)==0);
    CHECK(r.rt.snapshot().length==0&&r.rt.pending_debt()==0&&!r.rt.LatestFeatures().valid);
}
void mirror(){
    PlaneResidency m;GraphRequest r;r.snapshot.owner=std::make_shared<const int>(1);
    r.snapshot.slots.resize(8);r.begin=2;r.end=3;r.read_set={{0,1,10},{1,2,11}};
    m.Begin(r);CHECK(!m.Hit(r.read_set[0]));m.Fenced(r);
    m.Begin(r);CHECK(m.Hit(r.read_set[0])&&m.Hit(r.read_set[1])&&!m.Hit({0,1,11}));
    r.begin=1;m.Begin(r);CHECK(m.Hit(r.read_set[0])&&!m.Hit(r.read_set[1]));
    m.Forget(r.read_set[0]);CHECK(!m.Hit(r.read_set[0]));
    m.Fenced(r);++r.device_generation;m.Begin(r);CHECK(!m.Hit(r.read_set[0]));
    m.Fenced(r);++r.snapshot.prefix_epoch;m.Begin(r);CHECK(!m.Hit(r.read_set[0]));
    m.Fenced(r);r.snapshot.owner=std::make_shared<const int>(1);m.Begin(r);CHECK(!m.Hit(r.read_set[0]));
    r.begin=2;m.Fenced(r);r.begin=1;r.r_begin=2;r.read_set.push_back({1,3,13});
    CHECK(m.ResidentRows(r)==std::vector<uint8_t>({1,1,0}));m.Begin(r);
    CHECK(m.Hit({1,2,11})&&!m.Hit({1,3,13}));
}
void rows(){
    auto ledger=std::make_shared<PhysicalMemoryLedger>();
    KvManager kv(8,4,ledger,64,ReferenceDomain::HEXAGON,{},true);
    kv.BindWriter(std::this_thread::get_id());
    auto make=[&](unsigned p,uint16_t value){
        GraphRequest r;r.begin=p;r.end=p+1;r.tokens={int32_t(p)};
        StagedResult out;out.request=kv.Prepare(r);out.staging_visible=true;
        for(const auto & s:out.request.target_set)out.slices.push_back({s.position,s.round,std::vector<uint16_t>(24*4,value)});
        return out;
    };
    CHECK(kv.Commit(make(0,10),1)==CommitStatus::Committed);
    CHECK(kv.Commit(make(1,11),1)==CommitStatus::Committed);
    auto a=make(2,12);const auto held=ledger->reserved();
    auto b=make(2,12);
    CHECK(a.request.SnapshotSize()==8&&a.request.snapshot_rows&&held>0&&ledger->reserved()==held);
    CHECK(&a.request.SnapshotAt(4)==&b.request.SnapshotAt(4)&&kv.Stats().snapshot_rows_copied==8);
    b.request.snapshot_rows=std::make_shared<GraphRequest::FrozenRows>(*a.request.snapshot_rows);
    CHECK(kv.Commit(b,1)==CommitStatus::Invalid);b={};
    kv.InvalidatePrefix(1);
    CHECK(kv.Commit(a,1)==CommitStatus::Conflict);
    CHECK(kv.Commit(make(1,99),1)==CommitStatus::Committed);
    auto fresh=make(2,12);
    CHECK(a.request.SnapshotAt(4).data.front()==11&&fresh.request.SnapshotAt(4).data.front()==99);
    CHECK(&a.request.SnapshotAt(0)==&fresh.request.SnapshotAt(0));
    kv.TrimSnapshotCache();CHECK(ledger->reserved()>held);
    CHECK(kv.Cancel(fresh.request));fresh={};CHECK(ledger->reserved()==held);
    a={};CHECK(!ledger->reserved());
}
void prefill(){
    Rig r;
    CHECK(r.rt.SubmitAgentEvent({"p","",1,1,0,AgentStage::PLANNING,AgentEventKind::StartRequest})==EventDisposition::Accepted);
    rejects([&]{r.rt.Prefill({});});rejects([&]{r.rt.Prefill(AgentTokens(129,5));});
    r.rt.SetDeviceAdmission(false);CHECK(r.rt.Prefill({4,5,6}).status==StepStatus::Blocked);
    r.rt.SetDeviceAdmission(true);
    AgentTokens input(128,3);input[127]=77;
    auto first=r.rt.Prefill(input);
    CHECK(first.status==StepStatus::Produced&&first.result.request.prefill&&first.result.logits.size()==256);
    CHECK(r.rt.snapshot().length==128&&r.rt.snapshot().exact_prefix[3]==128&&r.hp->order.size()==1);
    CHECK(r.rt.Prefill({11,12,13}).status==StepStatus::Produced);
    auto prompt=input;prompt.insert(prompt.end(),{11,12,17});
    CHECK(r.rt.AlignPrompt("p",prompt,true)==130);
    CHECK(r.rt.Prefill({17}).status==StepStatus::Produced&&r.rt.snapshot().length==131);
    r.hp->next_fault=MockFault::EarlyVisibility;
    CHECK(r.rt.Prefill({9,8}).status==StepStatus::Error&&r.rt.snapshot().length==131);
    const auto work=r.rt.FinishMeasurements();
    CHECK(work.foreground==132*4&&work.foreground==work.committed_foreground&&r.rt.pending_debt()==0);
    CHECK(r.rt.SubmitAgentEvent({"p","1",1,2,0,AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued})==EventDisposition::Accepted);
    rejects([&]{r.rt.Prefill({2});});
}
void packed(){
    KvManager kv(16,4,{},64,ReferenceDomain::CUDA);kv.BindWriter(std::this_thread::get_id());
    GraphRequest q;q.prefill=true;q.begin=0;q.end=3;q.tokens={8,9,10};q.snapshot.reference_domain=ReferenceDomain::CUDA;
    constexpr size_t count=24*4*4*3;
    std::shared_ptr<uint16_t> data(new uint16_t[count],std::default_delete<uint16_t[]>());
    for(size_t i=0;i<count;++i)data.get()[i]=uint16_t(i+1);
    StagedResult x;x.reference_domain=ReferenceDomain::CUDA;x.packed_prefill=data;x.packed_words=count;x.staging_visible=true;
    x.request=kv.Prepare(q);--x.packed_words;
    CHECK(kv.Commit(x,1)==CommitStatus::Invalid&&kv.AcquireSnapshot().length==0);
    ++x.packed_words;x.request=kv.Prepare(q);x.request.prefill=false;
    CHECK(kv.Commit(x,1)==CommitStatus::Invalid);
    PlaneResidency resident;x.request=kv.Prepare(q);resident.Begin(x.request);
    CHECK(kv.Cancel(x.request)&&PublishedRowVersion(x.request.kv_transaction)==0);
    x.request=kv.Prepare(q);resident.Begin(x.request);CHECK(kv.Commit(x,1)==CommitStatus::Committed);
    const auto seq=kv.published_seq();CHECK(PublishedRowVersion(x.request.kv_transaction)==seq);
    q.begin=3;q.end=4;q.tokens={11};auto next=kv.Prepare(q);resident.Begin(next);
    for(unsigned p=0;p<3;++p)for(unsigned d=1;d<=4;++d){
        CHECK(resident.Hit({p,d,seq}));const auto v=kv.ReadSlice(p,d);
        for(unsigned l=0;l<24;++l)for(unsigned h=0;h<2;++h)for(unsigned i=0;i<2;++i)
            CHECK(v[l*4+h*2+i]==data.get()[(((d-1)*24+l)*2+h)*6+p*2+i]);
    }
    CHECK(kv.Cancel(next));CHECK(kv.RetainPrompt({8,9,10,99},true)==3);
    CHECK(kv.RetainPrompt({8,9,99},true)==2);
    q.begin=2;q.end=3;q.tokens={99};auto tail=kv.Prepare(q);
    CHECK(tail.snapshot.retained_prefix==2);
    auto wrong=resident;auto edited=tail;
    ++edited.snapshot.slots[1][2].version;
    wrong.ResidentRows(edited);
    CHECK(wrong.Hit({0,3,seq})&&!wrong.Hit({1,3,seq}));
    auto skipped=resident;edited=tail;++edited.snapshot.prefix_epoch;
    for(auto & row:edited.snapshot.slots)for(auto & cell:row)++cell.epoch;
    skipped.ResidentRows(edited);CHECK(!skipped.Hit({0,3,seq}));
    const auto mask=resident.ResidentRows(tail);
    CHECK(mask==std::vector<uint8_t>(8,1));
    for(unsigned d=1;d<=4;++d)CHECK(!resident.Hit({2,d,seq}));
    CHECK(kv.Cancel(tail));kv.InvalidatePrefix(1);
    CHECK(!kv.AcquireSnapshot().retained_prefix);
    q.begin=3;
    q.snapshot.reference_domain=ReferenceDomain::HEXAGON;q.end=11;q.tokens.resize(8);
    rejects([&]{validate_graph(q);});
}
void native_kv(){
    auto ledger=std::make_shared<PhysicalMemoryLedger>();
    KvManager kv(8,4,ledger,64,ReferenceDomain::CUDA,{},true);
    PlaneResidency residency;
    unsigned exports=0;
    bool fail_export=false;
    LlamaCppHooks h;h.reset=[](uint64_t){return true;};
    h.resident=[&](const GraphRequest & r){return residency.ResidentRows(r);};
    h.native_storage=[&]()->NativeKvExport{
        return [&](unsigned a,unsigned b)->NativeKvSpan{
            ++exports;
            const auto count=size_t(b-a)*96*4;
            std::shared_ptr<uint16_t> data(new uint16_t[count],std::default_delete<uint16_t[]>());
            for(size_t i=0;i<count;++i)data.get()[i]=uint16_t(i+1);
            return {data,fail_export?count-1:count};
        };
    };
    h.run=[&](const GraphRequest & r){
        residency.Begin(r);
        StagedResult x;x.request=r;x.staging_visible=true;x.device_published=true;
        x.logits={1,2};return x;
    };
    HtpOwner owner(std::make_unique<LlamaCppAdapter>(h,false,ReferenceDomain::CUDA),kv);
    auto append=[&](unsigned p){
        GraphRequest r;r.prefill=true;r.tokens={7,8};r.begin=p;r.end=p+2;r.device_generation=owner.generation();
        r.snapshot.reference_domain=ReferenceDomain::CUDA;
        ReadContract read;read.end=p;read.round=4;read.prefix_epoch=kv.AcquireSnapshot().prefix_epoch;
        auto view=kv.AcquireRead(r,read,{},true);
        CHECK(view.request&&view.request->device_append);return *view.request;
    };
    StagedResult fake;fake.request=append(0);fake.device_published=fake.staging_visible=true;
    fake.reference_domain=ReferenceDomain::CUDA;
    CHECK(owner.Commit(fake).get()==CommitStatus::Invalid);
    auto first=owner.Submit(append(0)).get();
    auto replacement=owner.Submit(append(0)).get();
    CHECK(owner.Commit(first).get()==CommitStatus::Invalid);
    CHECK(owner.Commit(replacement).get()==CommitStatus::Committed);
    auto next=owner.Submit(append(2)).get();
    CHECK(kv.Cancel(next.request)&&owner.Commit(next).get()==CommitStatus::Cancelled);
    CHECK(kv.AcquireSnapshot().length==2&&kv.Stats().native_prefill_tokens==2&&exports==0);
    CHECK(owner.Commit(owner.Submit(append(2)).get()).get()==CommitStatus::Committed);
    CHECK(kv.Stats().resident_reads==2&&kv.Stats().snapshot_rows_copied==0);
    owner.Control([](KvManager & k){CHECK(k.RetainPrompt({7,8,9},true)==2);}).get();
    CHECK(owner.Commit(owner.Submit(append(2)).get()).get()==CommitStatus::Committed);
    CHECK(exports==0&&kv.Stats().host_payload_bytes==0);
    GraphRequest sec;sec.begin=4;sec.end=5;sec.tokens={9};
    fail_export=true;
    rejects([&]{owner.Control([&](KvManager & k){k.Prepare(sec);}).get();});
    CHECK(kv.Stats().exported_tokens==0);
    fail_export=false;
    owner.Control([&](KvManager & k){
        auto other=k.Prepare(sec);CHECK(other.SnapshotSize()==16&&other.SnapshotAt(15).data.front()==1159);
        CHECK(k.Cancel(other));
    }).get();
    CHECK(exports==2&&kv.Stats().exported_tokens==4&&kv.ReadSlice(0,2).front()==385);
    CHECK(kv.Stats().host_payload_bytes==4*96*4*2);
    owner.Control([](KvManager & k){CHECK(k.RetainPrompt({1},false)==0);}).get();
    CHECK(kv.Stats().host_payload_bytes==0);
}
void native_adaptive(){
    const float ties[]={-1,2,2},bad[]={0,-std::numeric_limits<float>::infinity()};
    CHECK(GreedyTop1(ties,3)==1);
    CHECK(!GreedyTop1(bad,2)&&!GreedyTop1(nullptr,0));
    auto ledger=std::make_shared<PhysicalMemoryLedger>();
    KvManager kv(8,4,ledger,64,ReferenceDomain::CUDA,{},true,true);
    PlaneResidency residency;
    unsigned copies=0;
    bool fail=false;
    LlamaCppHooks hooks;hooks.reset=[](uint64_t){return true;};
    hooks.native_storage=[]()->NativeKvExport{
        return [](unsigned,unsigned)->NativeKvSpan{throw std::runtime_error("unexpected adaptive export");};
    };
    hooks.native_tail=[&]()->NativeKvTail{
        return [&](unsigned p,unsigned d){CHECK(p<8&&(d==2||d==3));++copies;return !fail;};
    };
    hooks.resident=[&](const GraphRequest & r){return residency.ResidentRows(r);};
    hooks.run=[&](const GraphRequest & r){
        CHECK(r.device_append&&!r.SnapshotSize());
        residency.Begin(r);
        StagedResult x;x.request=r;x.staging_visible=x.device_published=true;
        x.logits={1,2};x.hidden={float(r.r_end)};return x;
    };
    HtpOwner owner(std::make_unique<LlamaCppAdapter>(hooks,false,ReferenceDomain::CUDA),kv);
    auto contract=[&](unsigned p,unsigned depth){
        ReadContract c;c.end=p;c.round=depth;c.mode=ReadMode::SELECTED_HISTORY;
        c.prefix_epoch=kv.AcquireSnapshot().prefix_epoch;return c;
    };
    auto start=[&](unsigned p){
        GraphRequest r;r.begin=p;r.end=p+1;r.tokens={7};r.r_end=2;
        r.export_features=r.current_round_features=true;r.device_generation=owner.generation();
        auto v=kv.AcquireRead(r,contract(p,2),{},true);
        CHECK(v.request&&v.request->device_append);
        auto x=owner.Submit(*v.request).get();CHECK(x.status==BackendStatus::OK);return x;
    };
    auto extend=[&](const StagedResult & x){
        auto r=x.request;r.r_begin=r.r_end;++r.r_end;++r.id;
        r.token_continuation=r.skip_tok_embd=true;r.hidden=x.hidden;
        auto v=kv.ContinueToken(r,x,contract(r.begin,r.r_end),{},owner.generation(),true);
        CHECK(v.request&&v.request->device_append);return *v.request;
    };
    auto discarded=start(0);auto stale=extend(discarded);
    auto replacement=start(0);
    CHECK(owner.Submit(stale).get().status==BackendStatus::STALE_GENERATION);
    CHECK(kv.Cancel(stale)&&kv.Cancel(replacement.request)&&!kv.AcquireSnapshot().length);
    auto failed=start(0);fail=true;
    CHECK(owner.Commit(failed).get()==CommitStatus::Invalid);
    CHECK(!PublishedRowVersion(failed.request.kv_transaction)&&!kv.published_seq());
    fail=false;
    for(unsigned depth:{2u,3u,4u}){
        const unsigned p=depth-2;
        auto x=start(p);
        for(unsigned d=2;d<depth;++d){
            auto next=extend(x);
            CHECK(kv.Receipt(x.request)->status==CommitStatus::Cancelled);
            CHECK(kv.AcquireSnapshot().length==p);
            x=owner.Submit(next).get();CHECK(x.status==BackendStatus::OK);
        }
        CHECK(owner.Commit(x).get()==CommitStatus::Committed);
        const auto s=kv.AcquireSnapshot();
        CHECK(s.length==p+1&&s.commit_seq==p+1);
        for(unsigned q=1;q<=4;++q){
            const auto & cell=s.slots[p][q-1];
            CHECK(cell.valid&&cell.version==s.commit_seq&&cell.computed==(q<=depth));
            CHECK(cell.materialized_from==std::min(q,depth));
            CHECK(strict_slot(cell)==(q<=2));
        }
        auto read=contract(p+1,4);
        CHECK(kv.CheckRead(read).action==BarrierAction::Pass);
        read.mode=ReadMode::STRICT_RECOVERY;
        CHECK(kv.CheckRead(read).action==BarrierAction::Blocked);
    }
    CHECK(copies==3&&kv.Stats().native_decode_tokens==3&&!kv.Stats().host_payload_bytes);
    owner.Control([](KvManager & k){CHECK(k.RetainPrompt({7,7,9},true)==2);}).get();
    auto x=start(2);auto next=extend(x);
    auto pending=owner.Submit(next).get();
    CHECK(pending.status==BackendStatus::OK&&kv.Cancel(pending.request));
    CHECK(owner.Commit(pending).get()==CommitStatus::Cancelled);
    CHECK(!kv.Stats().resident_misses&&!kv.Stats().pending&&kv.AcquireSnapshot().length==2);
}
void resident(){
    auto ledger=std::make_shared<PhysicalMemoryLedger>();
    KvManager kv(16,4,ledger,64,ReferenceDomain::CUDA,{},true);
    auto probe=std::make_shared<MockProbe>();
    HtpOwner owner(std::make_unique<MockBackend>(profile(),false,probe,4,ReferenceDomain::CUDA,true),kv);
    GraphRequest r;r.tokens={1};r.device_generation=owner.generation();
    auto first=owner.Submit(kv.Prepare(r)).get();CHECK(owner.Commit(first).get()==CommitStatus::Committed);
    r.begin=1;r.end=2;r.tokens={2};ReadContract read;read.end=1;read.round=4;read.prefix_epoch=kv.AcquireSnapshot().prefix_epoch;
    auto get=[&](){return kv.AcquireRead(r,read,{},true).request.value();};
    auto pending=get();CHECK(!pending.snapshot_rows&&pending.SnapshotSize()==0);
    StagedResult fake;fake.request=pending;fake.reference_domain=ReferenceDomain::CUDA;fake.staging_visible=true;
    CHECK(owner.Commit(fake).get()==CommitStatus::Invalid);
    pending=get();auto restored=owner.Submit(pending).get();
    CHECK(restored.request.SnapshotSize()==4&&kv.Stats().resident_misses==1);
    CHECK(restored.request.SnapshotAt(3).data==kv.ReadSlice(0,4));CHECK(kv.Cancel(pending));
    pending=get();owner.Control([](KvManager & k){k.InvalidatePrefix(0);}).get();
    CHECK(owner.Submit(pending).get().status==BackendStatus::STALE_GENERATION);
    CHECK(kv.Cancel(pending)&&probe->order.size()==2);
}
void partial(){
    auto ledger=std::make_shared<PhysicalMemoryLedger>();
    KvManager kv(8,4,ledger,64,ReferenceDomain::CUDA,{},true);
    LlamaCppHooks h;h.reset=[](uint64_t){return true;};
    h.resident=[](const GraphRequest &){return std::vector<uint8_t>{1,0,1,1};};
    h.run=[](const GraphRequest & q){
        StagedResult x;x.request=q;x.staging_visible=true;
        for(const auto & s:q.target_set)x.slices.push_back({s.position,s.round,std::vector<uint16_t>(96,uint16_t(s.round))});
        return x;
    };
    HtpOwner owner(std::make_unique<LlamaCppAdapter>(h,false,ReferenceDomain::CUDA),kv);
    GraphRequest r;r.tokens={5};r.device_generation=owner.generation();
    CHECK(owner.Commit(owner.Submit(kv.Prepare(r)).get()).get()==CommitStatus::Committed);
    ReadContract read;read.end=1;read.round=4;read.prefix_epoch=kv.AcquireSnapshot().prefix_epoch;
    r.begin=1;r.end=2;
    auto x=owner.Submit(kv.AcquireRead(r,read,{},true).request.value()).get();
    CHECK(x.request.SnapshotSize()==4&&x.request.SnapshotAt(1).data==kv.ReadSlice(0,2));
    rejects([&]{x.request.SnapshotAt(0);});rejects([&]{x.request.SnapshotAt(3);});
    CHECK(kv.Stats().snapshot_rows_copied==1&&kv.Stats().resident_misses==1);
    CHECK(owner.Commit(x).get()==CommitStatus::Committed);
}
void loop_pair(){
    auto memory=std::make_shared<PhysicalMemoryLedger>();
    KvManager kv(16,4,memory,64,ReferenceDomain::CUDA,{},true);
    PlaneResidency residency;
    LlamaCppHooks hooks;hooks.reset=[](uint64_t){return true;};
    hooks.native_storage=[]()->NativeKvExport{
        return [](unsigned,unsigned)->NativeKvSpan{throw std::runtime_error("unexpected export");};
    };
    hooks.resident=[&](const GraphRequest & r){return residency.ResidentRows(r);};
    auto row=[&](const GraphRequest & r){
        residency.Begin(r);
        StagedResult x;x.request=r;x.staging_visible=true;x.device_published=r.device_append;
        if(!r.recovery){x.logits={0,1};x.hidden.assign(2048,float(r.begin));}
        if(r.partial_prefill)x.hidden=r.hidden;
        if(!r.device_append)for(const auto & cell:r.target_set){
            if(r.recovery)CHECK(r.hidden.at(2048*(cell.position-r.begin))==float(cell.position));
            x.slices.push_back({cell.position,cell.round,std::vector<uint16_t>(96,uint16_t(cell.position*10+cell.round))});
        }
        return x;
    };
    bool revoke=false;
    hooks.run=row;
    hooks.paired=[&](const GraphRequest & current,StagedResult & previous){
        CHECK(previous.request.end==current.begin&&previous.request.r_begin==2);
        previous=row(previous.request);auto front=row(current);
        residency.RememberPaired(previous.request);
        if(revoke)CHECK(kv.Cancel(current));
        return front;
    };
    HtpOwner owner(std::make_unique<LlamaCppAdapter>(hooks,false,ReferenceDomain::CUDA),kv);
    for(auto mode:{LoopSchedule::Paired,LoopSchedule::Serial,LoopSchedule::Delayed4,LoopSchedule::Pack2,LoopSchedule::Pack3}){
        owner.Control([](KvManager & store){store.RetainPrompt({1},false);}).get();
        R2Pipeline pipe(kv,owner,{},mode);
        pipe.Prefill({7,8});
        for(int i=0;i<7;++i)pipe.Advance(9+i,7-i);
        CHECK(pipe.pending()==(mode==LoopSchedule::Delayed4?3u:1u));
        pipe.Drain();
        CHECK(kv.AcquireSnapshot().exact_prefix[3]==9&&pipe.timing().repair_tokens==7);
        CHECK(pipe.timing().paired==(mode==LoopSchedule::Paired?6u:mode==LoopSchedule::Pack2||mode==LoopSchedule::Pack3?3u:0u));
        CHECK(pipe.timing().graphs==(mode==LoopSchedule::Delayed4?10u:mode==LoopSchedule::Serial?14u:8u));
        if(mode==LoopSchedule::Pack3){
            CHECK(pipe.timing().widths[3]==1&&pipe.timing().widths[2]==1&&pipe.timing().widths[1]==1);
            CHECK(pipe.timing().peak_pending==3);
        }
        for(unsigned p=2;p<9;++p)for(unsigned q=1;q<=4;++q)CHECK(kv.ReadSlice(p,q).front()==10*p+q);
        const auto seq=kv.published_seq();CHECK(pipe.Probe(11).size()==2);
        CHECK(kv.published_seq()==seq&&!kv.Stats().pending&&!kv.Stats().resident_misses);
    }
    for(auto mode:{JointProjection::Grouped,JointProjection::Native}){
        owner.Control([](KvManager & store){store.RetainPrompt({1},false);}).get();
        R2Pipeline wide(kv,owner,{},LoopSchedule::Wide,5,mode);
        wide.Prefill({7,8});
        for(int i=0;i<7;++i)wide.Advance(9+i);
        CHECK(wide.timing().widths[5]==1&&wide.timing().paired==1&&wide.pending()==2);
        wide.Drain();CHECK(kv.AcquireSnapshot().exact_prefix[3]==9&&wide.timing().repair_tokens==7);
    }
    R2Pipeline pipe(kv,owner,{},LoopSchedule::Paired);
    pipe.Advance(15);revoke=true;
    rejects([&]{pipe.Advance(16);});
    const auto s=kv.AcquireSnapshot();
    CHECK(s.length==10&&s.exact_prefix[3]==10&&!kv.Stats().pending);
    revoke=false;
    pipe.Advance(16);pipe.Drain();
    CHECK(kv.AcquireSnapshot().exact_prefix[3]==11);
}
void selected_rows(){
    for(unsigned depth:{3u,4u}){
        auto memory=std::make_shared<PhysicalMemoryLedger>();
        KvManager kv(8,4,memory,64,ReferenceDomain::CUDA,{},true,true);
        LlamaCppHooks hooks;hooks.reset=[](uint64_t){return true;};
        hooks.native_storage=[]()->NativeKvExport{
            return [](unsigned,unsigned)->NativeKvSpan{throw std::runtime_error("unexpected export");};
        };
        hooks.resident=[](const GraphRequest & r){return std::vector<uint8_t>(r.read_set.size());};
        auto row=[](const GraphRequest & r){
            StagedResult x;x.request=r;x.staging_visible=true;
            for(const auto & cell:r.target_set)
                x.slices.push_back({cell.position,cell.round,std::vector<uint16_t>(96,uint16_t(cell.position*10+cell.round))});
            return x;
        };
        hooks.run=row;
        hooks.paired=[&](const GraphRequest & r,StagedResult & old){
            old=row(old.request);return row(r);
        };
        HtpOwner owner(std::make_unique<LlamaCppAdapter>(hooks,false,ReferenceDomain::CUDA),kv);
        auto append=[&](unsigned p,unsigned d){
            GraphRequest r;r.id=p+1;r.begin=p;r.end=p+1;r.r_end=d;r.tokens={7};
            r.device_generation=owner.generation();
            owner.Control([&](KvManager & store){r=store.Prepare(r);}).get();
            return r;
        };
        for(unsigned p=0;p<6;++p){
            // Slot 5 already used shallow copies at earlier positions.
            CHECK(owner.Commit(owner.Submit(append(p,p==5?4:2)).get()).get()==CommitStatus::Committed);
            if(p<5)owner.Control([p](KvManager & store){
                CHECK(store.Materialize(p,p+1,3)&&store.Materialize(p,p+1,4));
            }).get();
        }
        const auto before=kv.AcquireSnapshot();
        CHECK(before.slots[5][3].computed&&!strict_slot(before.slots[5][3]));
        GraphRequest r;r.id=101;r.device_generation=owner.generation();r.begin=1;r.end=5;r.r_begin=2;r.r_end=depth;r.selected={1,4};
        r.skip_tok_embd=r.skip_lm_head=r.recovery=true;r.export_hidden=false;
        r.hidden.resize(4096);r.joint_projection=JointProjection::Native;
        std::vector<KvResumeBoundary> stamps;
        for(auto p:r.selected)stamps.push_back({p,2,before.slots[p][1].version,before.prefix_epoch});
        auto stale=stamps;++stale[1].version;
        rejects([&]{kv.PrepareRecovery(r,stale,true);});
        const auto ticket=kv.PrepareRecovery(r,stamps,true);
        CHECK(ticket.target_set.size()==2*(depth-2));
        CHECK(std::any_of(ticket.read_set.begin(),ticket.read_set.end(),[&](const auto & s){
            return s.position==3&&s.round==depth;
        }));
        auto pair=owner.RunPairedR2(append(6,2),ticket);
        CHECK(owner.Commit(std::move(pair.second)).get()==CommitStatus::Committed);
        CHECK(owner.Commit(std::move(pair.first)).get()==CommitStatus::Committed);
        const auto after=kv.AcquireSnapshot();
        CHECK(after.length==7&&after.exact_prefix[1]==7&&!after.exact_prefix[2]&&!after.exact_prefix[3]);
        for(unsigned p=0;p<6;++p)for(unsigned q=1;q<=4;++q){
            const bool changed=(p==1||p==4)&&q>2;
            const auto & slot=after.slots[p][q-1];
            CHECK(slot.valid&&((slot.version!=before.slots[p][q-1].version)==changed));
            CHECK(kv.ReadSlice(p,q).front()==p*10+std::min(q,p==5?4u:changed?depth:2u));
            if(q>2)CHECK(!strict_slot(slot)&&slot.computed==(p==5||(changed&&q<=depth)));
        }
        ReadContract read;read.round=4;read.end=6;read.prefix_epoch=after.prefix_epoch;
        CHECK(kv.CheckRead(read).action==BarrierAction::Blocked);
        read.mode=ReadMode::SELECTED_HISTORY;
        CHECK(kv.CheckRead(read).action==BarrierAction::Pass);
        rejects([&]{kv.PrepareRecovery(r,stamps,true);});
        CHECK(!kv.Stats().invalidated_computed&&!kv.Stats().pending);
    }
}
void options(){
    for(const auto target:{CliTarget::Android,CliTarget::Cuda}){
        std::vector<std::string> args={"cli","--mode","agent","--model","m","--prompt-file","p","--ablation","B0"};
        CHECK(ParseCli(args,target).prefill_batch==(target==CliTarget::Cuda?128u:1u));
        auto pp=args;pp.insert(pp.end(),{"--prefill-batch","4"});CHECK(ParseCli(pp,target).prefill_batch==4);
        pp.back()="128";if(target==CliTarget::Android)rejects([&]{ParseCli(pp,target);});
        pp[2]="throughput";pp.insert(pp.end(),{"--throughput-path","native","--capacity","512"});
        if(target==CliTarget::Android)rejects([&]{ParseCli(pp,target);});
        else CHECK(ParseCli(pp,target).mode==DeviceMode::Throughput);
        pp[pp.size()-3]="loop-suite";
        rejects([&]{ParseCli(pp,target);});
        if(target==CliTarget::Cuda){
            std::vector<std::string> mixed={"cli","--mode","throughput","--model","m","--prompt-file","p",
                "--throughput-path","loop-suite","--capacity","512","--prefill-batch","128","--experiment","custom",
                "--adaptive-depth","false","--htp-full","false","--timing-policy","on_demand","--fixed-output-depth","2"};
            CHECK(ParseCli(mixed,target).throughput_path=="loop-suite");
            mixed.back()="3";rejects([&]{ParseCli(mixed,target);});
        }
        CHECK(ParseCli(args,target).reuse_prefix);
        auto warm=args;warm.insert(warm.end(),{"--agent-handoff","1","--agent-trials","2"});
        if(target==CliTarget::Android)rejects([&]{ParseCli(warm,target);});
        else{
            CHECK(ParseCli(warm,target).agent_handoff&&ParseCli(warm,target).agent_trials==2);
            warm.back()="1.5";rejects([&]{ParseCli(warm,target);});
            warm.back()="1";warm.insert(warm.end(),{"--prefix-reuse","0"});rejects([&]{ParseCli(warm,target);});
        }
        args.insert(args.end(),{"--tool-cache","0"});CHECK(!ParseCli(args,target).reuse_tool_results);
        args.insert(args.end(),{"--prefix-reuse","0"});CHECK(!ParseCli(args,target).reuse_prefix);
        args[2]="generate";rejects([&]{ParseCli(args,target);});
        args[2]="agent";args.insert(args.end(),{"--tool-window-ms","400"});rejects([&]{ParseCli(args,target);});
    }
}
}
int main(int argc,char ** argv){
    try{
        CHECK(argc==2);const std::string t=argv[1];
        if(t=="full")turns(false,true);else if(t=="cold")turns(false,false);else if(t=="joint")turns(true,true);
        else if(t=="prefill")prefill();else if(t=="packed")packed();else if(t=="batch")turns(true,true,64);
        else if(t=="resident")resident();else if(t=="partial")partial();else if(t=="native_kv")native_kv();
        else if(t=="loop_pair")loop_pair();
        else if(t=="selected_rows")selected_rows();
        else if(t=="native_adaptive")native_adaptive();
        else if(t=="handoff")handoff();
        else if(t=="cache")cache();else if(t=="schema")schema();else if(t=="failures")failures();else if(t=="prefix")prefix();
        else if(t=="mirror")mirror();else if(t=="rows")rows();else if(t=="options")options();else throw std::invalid_argument("unknown agent test");
    }catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
