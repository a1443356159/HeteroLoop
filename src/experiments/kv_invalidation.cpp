#include "experiments/kv_invalidation.h"
#include "experiments/accuracy.h"
#include <cstring>

namespace heteroloop {
Json MeasureKvInvalidation(std::unique_ptr<ExecutionBackend> backend,std::shared_ptr<PhysicalMemoryLedger> memory,
    const PolicyConfig & policy,unsigned capacity,unsigned width,
    const std::vector<int32_t> & prompt,int32_t target,unsigned source){
    const auto depth=policy.fixed_output_depth;
    if(!backend||backend->reference_domain()!=ReferenceDomain::CUDA||!memory||!depth||depth>=kRounds||
       prompt.size()<3||prompt.size()>capacity||source>=prompt.size()-2)
        throw std::invalid_argument("invalidation requires CUDA, a shallow source, a suffix and a probe");
    const unsigned end=unsigned(prompt.size()-1);
    auto charge=memory->Reserve("invalidation.master_and_staging",uint64_t(capacity)*width*kPhysicalLayers*kRounds*2+24*MiB);
    if(!charge)throw std::runtime_error("invalidation memory admission");
    struct Release {PhysicalMemoryLedger & m;MemoryLease l;~Release(){m.Release(l,true);}} release{*memory,*charge};
    KvManager kv(capacity,width,memory,64,ReferenceDomain::CUDA);
    HtpOwner owner(std::move(backend),kv);
    uint64_t id=0;
    auto graph=[&](unsigned pos,unsigned round){
        GraphRequest r;r.id=++id;r.begin=pos;r.end=pos+1;r.r_end=round;r.tokens={prompt[pos]};
        r.device_generation=owner.generation();ConfigureGraph(r,policy);return r;
    };
    auto compute=[&](GraphRequest prepared){
        auto x=owner.Submit(std::move(prepared)).get();
        if(x.status!=BackendStatus::OK||owner.Commit(x).get()!=CommitStatus::Committed)
            throw std::runtime_error("invalidation history failed");
        return std::move(x.hidden);
    };
    ReadContract read;read.end=end;read.round=kRounds;
    auto probe=[&](bool exact){
        // This is the only intentional use of stale bytes. Check that the
        // production barrier refuses them. The ticket is never published.
        const auto status=kv.CheckRead(read).action;
        if(status!=(exact?BarrierAction::Pass:BarrierAction::Blocked))
            throw std::runtime_error("unexpected invalidation read eligibility");
        auto request=kv.Prepare(graph(end,kRounds));
        auto x=owner.Submit(request).get();
        if(!kv.Cancel(request)||x.status!=BackendStatus::OK||x.logits.empty()||!x.request.snapshot_slices||
           x.request.snapshot_slices->size()!=size_t(end)*kRounds||x.logits.size()*sizeof(float)>4*MiB)
            throw std::runtime_error("invalid unpublished probe");
        return x;
    };
    for(unsigned p=0;p<end;++p)compute(kv.Prepare(graph(p,kRounds)));
    const auto full=probe(true);
    // Overwrite one source with the same input and its last-round copies.
    // Compute the entire later history against that approximate source.
    auto hidden=compute(kv.Prepare(graph(source,depth)));
    const auto boundary=kv.AcquireSnapshot().slots[source][depth-1];
    owner.Control([=](KvManager & store){
        for(unsigned q=depth+1;q<=kRounds;++q)if(!store.Materialize(source,source+1,q))
            throw std::runtime_error("failed to materialize study source");
    }).get();
    for(unsigned p=source+1;p<end;++p)compute(kv.Prepare(graph(p,kRounds)));
    const auto approximate=probe(false);
    const auto before=kv.Stats();
    auto resume=graph(source,kRounds);
    resume.r_begin=depth;resume.skip_tok_embd=true;resume.skip_lm_head=true;resume.recovery=true;
    resume.tokens.clear();resume.hidden=std::move(hidden);
    compute(kv.PrepareRecovery(resume,{{source,depth,boundary.version,boundary.epoch}}));
    const auto invalidated=kv.Stats().invalidated_computed-before.invalidated_computed;
    const auto stale=probe(false);
    for(unsigned p=source+1;p<end;++p){
        auto fixed=graph(p,kRounds);fixed.fixed_token_replay=true;compute(kv.Prepare(fixed));
    }
    const auto rebuilt=probe(true);
    std::array<uint64_t,kRounds> changed{},words{};
    const auto & native=*full.request.snapshot_slices;
    for(size_t i=0;i<native.size();++i){
        const auto & a=native[i];
        const auto & b=stale.request.snapshot_slices->at(i);
        const auto & old=approximate.request.snapshot_slices->at(i);
        const auto & clean=rebuilt.request.snapshot_slices->at(i);
        if(a.position!=i/kRounds||a.round!=i%kRounds+1||b.position!=a.position||b.round!=a.round||
           b.data.size()!=a.data.size()||clean.data!=a.data||
           (a.position<=source?b.data!=a.data:b.data!=old.data))
            throw std::runtime_error("invalidation control mismatch");
        if(a.position<=source)continue;
        words[a.round-1]+=a.data.size();
        for(size_t j=0;j<a.data.size();++j)changed[a.round-1]+=a.data[j]!=b.data[j];
    }
    if(rebuilt.logits.size()!=full.logits.size()||std::memcmp(full.logits.data(),rebuilt.logits.data(),full.logits.size()*sizeof(float))||
       kv.AcquireSnapshot().length!=end||kv.Stats().pending)
        throw std::runtime_error("rebuilt R4 probe diverged or leaked a transaction");
    Json::Array rounds;
    for(unsigned q=0;q<kRounds;++q)rounds.emplace_back(Json::Object{
        {"round",int(q+1)},{"fp16_words",double(words[q])},{"changed_words",double(changed[q])}});
    AccuracyMetrics metrics;
    return Json::Object{{"source_position",int(source)},{"source_depth",int(depth)},{"suffix_tokens",int(end-source-1)},
        {"invalidated_computed",double(invalidated)},{"suffix_by_round",std::move(rounds)},
        {"approximate",metrics.Add(full.logits,approximate.logits,target)},
        {"source_only_stale_suffix",metrics.Add(full.logits,stale.logits,target)},
        {"rebuilt",metrics.Add(full.logits,rebuilt.logits,target)},{"rebuilt_bitwise_equal",true},
        {"stale_strict_rejected",true},{"probe_committed",false},{"teacher_forced",true}};
}
}
