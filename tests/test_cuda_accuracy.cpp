#include "experiments/accuracy.h"
#include "experiments/kv_invalidation.h"
#include "runtime/engine.h"
#include "runtime/cli_config.h"
#include "backends/mock/mock_backend.h"
#include "platform/cuda/device_factory.h"
#include <cmath>
#include <iostream>
#include <thread>
using namespace heteroloop;
#define CHECK(x) do{if(!(x))throw std::runtime_error(std::string(__FILE__)+":"+std::to_string(__LINE__)+" " #x);}while(false)
template<class F> void Throws(F f){bool failed=false;try{f();}catch(const std::exception &){failed=true;}CHECK(failed);}
Profile profile(){return Profile::Load(std::string(HL_SOURCE_DIR)+"/profiles/cuda_accuracy.json");}
std::unique_ptr<ExecutionBackend> backend(bool secondary,std::shared_ptr<MockProbe> probe,ReferenceDomain d=ReferenceDomain::CUDA){return std::make_unique<MockBackend>(profile(),secondary,std::move(probe),4,d,true);}
void domains(){
    KvManager kv(8,4,{},64,ReferenceDomain::CUDA);auto probe=std::make_shared<MockProbe>();
    HtpOwner owner(backend(false,probe),kv);GraphRequest r;r.tokens={9};r.device_generation=owner.generation();
    auto result=owner.Submit(kv.Prepare(r)).get();CHECK(result.reference_domain==ReferenceDomain::CUDA);
    auto forged=result;forged.reference_domain=ReferenceDomain::HEXAGON;
    CHECK(owner.Commit(forged).get()==CommitStatus::Invalid); // ticket cannot be reused after rejection
    result=owner.Submit(kv.Prepare(r)).get();CHECK(owner.Commit(result).get()==CommitStatus::Committed);
    CHECK(kv.AcquireSnapshot().reference_domain==ReferenceDomain::CUDA&&kv.AcquireSnapshot().exact_prefix[3]==1);
    CHECK(strict_slot(kv.AcquireSnapshot().slots[0][3]));
    HiddenStatePool pool;Throws([&]{AdrenoWorker bad(backend(true,probe,ReferenceDomain::HEXAGON),owner,pool);});
}
void async(){
    auto hp=std::make_shared<MockProbe>(),gp=std::make_shared<MockProbe>();
    RuntimeConfig config;config.capacity=8;config.policy=PolicyConfig::Ablation(5);config.policy.fixed_output_depth=2;
    config.policy.token_safety_guard=false;config.policy.affinity_mode="gpu_only";
    HeteroLoopRuntime runtime(profile(),backend(false,hp),backend(true,gp),config);
    AgentEvent e;e.session_id="cuda-test";e.turn_id=1;e.revision=1;e.monotonic_us=1000;e.stage=AgentStage::TOOL_CALL;e.kind=AgentEventKind::StartRequest;
    CHECK(runtime.SubmitAgentEvent(e)==EventDisposition::Accepted);
    CHECK(runtime.AdvanceStep(11,{}).status==StepStatus::Produced);
    e.revision=2;e.monotonic_us=2000;e.stage=AgentStage::TOOL_WAIT;e.kind=AgentEventKind::ToolIssued;e.call_id="tool";
    CHECK(runtime.SubmitAgentEvent(e)==EventDisposition::Accepted);
    for(unsigned i=0;i<1000&&runtime.snapshot().exact_prefix[3]!=1;++i){runtime.Tick(3+i,true);std::this_thread::sleep_for(std::chrono::milliseconds(1));}
    CHECK(runtime.snapshot().exact_prefix[3]==1&&gp->graph_builds>0&&hp->graph_builds==1);
    ReadContract read;read.end=1;read.round=4;CHECK(runtime.EnsureRead(read,120).action==BarrierAction::Pass);
    CHECK(hp->graph_builds==1&&runtime.pending_debt()==0);
    const auto before=runtime.snapshot();const auto steps=runtime.committed_steps();
    runtime.SetDeviceAdmission(false);CHECK(runtime.ProbeReference(12).status==BackendStatus::UNAVAILABLE);CHECK(hp->graph_builds==1);
    runtime.SetDeviceAdmission(true);const auto probe=runtime.ProbeReference(12);
    CHECK(probe.status==BackendStatus::OK&&!probe.logits.empty()&&probe.reference_domain==ReferenceDomain::CUDA);
    CHECK(runtime.snapshot().length==before.length&&runtime.snapshot().commit_seq==before.commit_seq&&runtime.committed_steps()==steps);
    e.revision=3;e.monotonic_us=2000000;e.stage=AgentStage::RESULT_REASONING;e.kind=AgentEventKind::ToolReturned;
    CHECK(runtime.SubmitAgentEvent(e)==EventDisposition::Accepted);
    CHECK(runtime.AdvanceStep(12,{}).status==StepStatus::Produced&&runtime.snapshot().length==2);
}
void metrics(){
    AccuracyMetrics metrics;auto row=metrics.Add({10000,9999},{10000,9999},1);
    CHECK(std::abs(row.at("reference_nll").number()-std::log1p(std::exp(1.0)))<1e-8);
    CHECK(row.at("logit_max_abs").number()==0&&row.at("kl_reference_to_candidate").number()==0);
    row=metrics.Add({0,1},{2,0},0);CHECK(!row.at("top1_agreement").boolean());
    auto total=metrics.Summary();CHECK(total.at("scored_tokens").number()==2&&total.at("top1_agreement").number()==0.5);
    Throws([&]{metrics.Add({}, {},0);});Throws([&]{metrics.Add({NAN}, {0},0);});Throws([&]{metrics.Add({1}, {0},1);});
}
void cli(){
    const std::vector<std::string> study={"cli","--model","test","--mode","accuracy","--dataset-file","rows.jsonl",
        "--accuracy-kind","kv_invalidation","--experiment","custom","--fixed-output-depth","2"};
    CHECK(ParseCli(study,CliTarget::Cuda).accuracy_kind=="kv_invalidation");
    Throws([&]{ParseCli(study,CliTarget::Android);});
    auto invalid=study;invalid.back()="4";Throws([&]{ParseCli(invalid,CliTarget::Cuda);});
    auto c=ParseCli({"cuda","--model","ouro.gguf","--mode","accuracy","--dataset-file","prompts/accuracy_smoke.jsonl","--cuda-device","2"},CliTarget::Cuda);
    CHECK(c.target==CliTarget::Cuda&&c.cuda_device==2&&c.profile=="profiles/cuda_accuracy.json");
    CHECK(CliHelp(CliTarget::Cuda).rfind("heteroloop_cuda_cli --model",0)==0);
    auto phone=ParseCli({"android","--model","ouro.gguf","--mode","accuracy","--dataset-file","prompts/accuracy_smoke.jsonl"},CliTarget::Android);
    CHECK(c.Effective(5).ToJson().Dump()==phone.Effective(5).ToJson().Dump());
    c=ParseCli({"cuda","--model","ouro.gguf","--mode","accuracy","--dataset-file","prompts/accuracy_smoke.jsonl","--accuracy-kind","repaired_prefix"},CliTarget::Cuda);
    CHECK(c.accuracy_kind=="repaired_prefix");
    Throws([]{ParseCli({"cuda","--model","ouro.gguf","--mode","generate","--accuracy-kind","repaired_prefix"},CliTarget::Cuda);});
    Throws([]{ParseCli({"cuda","--model","ouro.gguf","--mode","accuracy"},CliTarget::Cuda);});
    auto rows=LoadAccuracyDataset(std::string(HL_SOURCE_DIR)+"/prompts/accuracy_smoke.jsonl",2);CHECK(rows.size()==2);
    CudaOptions o;o.model="ouro.gguf";o.Validate();o.vram_floor_bytes=MiB;Throws([&]{o.Validate();});
    o.vram_floor_bytes=512*MiB;o.policy.transport_policy="dmabuf_only";Throws([&]{o.Validate();});
}
void invalidation(){
    auto memory=std::make_shared<PhysicalMemoryLedger>();
    auto probe=std::make_shared<MockProbe>();
    PolicyConfig policy;policy.fixed_output_depth=2;policy.adaptive_depth=false;
    const auto result=MeasureKvInvalidation(backend(false,probe),memory,policy,8,4,{10,11,12,13,14},1,1);
    CHECK(result.at("invalidated_computed").number()==4&&result.at("rebuilt_bitwise_equal").boolean());
    CHECK(result.at("stale_strict_rejected").boolean()&&!result.at("probe_committed").boolean());
    // The mock is independent of attention. Invalid versions alone do not imply numerical drift.
    for(const auto & r:result.at("suffix_by_round").array())CHECK(r.at("changed_words").number()==0);
    CHECK(memory->reserved()==0);
}
int main(int argc,char ** argv){try{if(argc!=2)throw std::invalid_argument("test name");const std::string name=argv[1];
    if(name=="domains")domains();else if(name=="async")async();else if(name=="metrics")metrics();else if(name=="cli"){cli();invalidation();}else throw std::invalid_argument("test name");
    std::cout<<name<<": PASS\n";return 0;}catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}}
