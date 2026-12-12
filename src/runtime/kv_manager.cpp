#include "runtime/kv_manager.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace heteroloop {
// Does not retain physical snapshot payloads: their caller/worker aliases own the
// ledger charge until the last fence-safe descriptor is destroyed.
class KvTransaction {
    friend class KvManager;
    friend uint64_t PublishedRowVersion(const std::shared_ptr<KvTransaction> &);
    std::shared_ptr<const int> owner;
    uint64_t serial=0;
    std::atomic<uint64_t> published_version{0};
    // Pin only the cancelled predecessor ticket, never its payload. No other
    // primary graph may use the unpublished tail between two continuations.
    std::shared_ptr<KvTransaction> predecessor;
    bool awaiting_prefix=false,preview_only=false;
    KvTransactionState state=KvTransactionState::Prepared;
    std::optional<GraphRequest> prepared;
    std::weak_ptr<const std::vector<KVSlice>> payload;
    std::weak_ptr<const GraphRequest::FrozenRows> rows;
    std::weak_ptr<void> reservation;
    std::optional<KvCommitReceipt> receipt;
};
namespace {
bool SameStamps(const std::vector<ReadStamp> & a,const std::vector<ReadStamp> & b) {
    return a.size()==b.size()&&std::equal(a.begin(),a.end(),b.begin(),[](const auto & x,const auto & y){
        return std::tie(x.position,x.round,x.version)==std::tie(y.position,y.round,y.version);
    });
}
bool SameSnapshot(const Snapshot & a,const Snapshot & b) {
    if(a.owner!=b.owner||!(a.layout==b.layout)||a.modules.size()!=b.modules.size()||a.full_output_prefix!=b.full_output_prefix)return false;
    for(size_t i=0;i<a.modules.size();++i){
        const auto & x=a.modules[i];const auto & y=b.modules[i];
        if(std::tie(x.input,x.output,x.output_source,x.ready,x.output_depth)!=
           std::tie(y.input,y.output,y.output_source,y.ready,y.output_depth))return false;
    }
    if(a.length!=b.length||a.prefix_epoch!=b.prefix_epoch||a.retained_prefix!=b.retained_prefix||a.commit_seq!=b.commit_seq||
       a.exact_prefix!=b.exact_prefix||a.slots.size()!=b.slots.size()||a.reference_domain!=b.reference_domain)return false;
    for(size_t p=0;p<a.slots.size();++p)for(unsigned q=0;q<kRounds;++q) {
        const auto & x=a.slots[p][q];const auto & y=b.slots[p][q];
        if(std::tie(x.valid,x.computed,x.exact_dependency,x.materialized_from,x.numeric,x.quality,
                    x.version,x.epoch,x.oldest_approx,x.max_round_gap)!=
           std::tie(y.valid,y.computed,y.exact_dependency,y.materialized_from,y.numeric,y.quality,
                    y.version,y.epoch,y.oldest_approx,y.max_round_gap))return false;
    }
    return true;
}
bool SameRequest(const GraphRequest & a,const GraphRequest & b) {
    if(a.modules!=b.modules||a.prefill!=b.prefill||a.partial_prefill!=b.partial_prefill||
       a.joint_projection!=b.joint_projection||a.selected!=b.selected||a.device_append!=b.device_append)return false;
    return std::tie(a.id,a.revision,a.device_generation,a.begin,a.end,a.r_begin,a.r_end,a.recovery,
               a.skip_tok_embd,a.skip_lm_head,a.export_hidden,a.export_features,a.idle_evidence,a.allow_b8,
               a.graph_cache_enabled,a.token_continuation,a.current_round_features,a.export_attention_probe,a.preview_r3,a.fixed_token_replay,a.transport_policy,a.dmabuf_threshold_bytes,a.tokens,a.hidden)==
           std::tie(b.id,b.revision,b.device_generation,b.begin,b.end,b.r_begin,b.r_end,b.recovery,
               b.skip_tok_embd,b.skip_lm_head,b.export_hidden,b.export_features,b.idle_evidence,b.allow_b8,
               b.graph_cache_enabled,b.token_continuation,b.current_round_features,b.export_attention_probe,b.preview_r3,b.fixed_token_replay,b.transport_policy,b.dmabuf_threshold_bytes,b.tokens,b.hidden)&&
           SameSnapshot(a.snapshot,b.snapshot)&&SameStamps(a.read_set,b.read_set)&&SameStamps(a.target_set,b.target_set);
}
template<class T> bool SameOwner(const std::shared_ptr<T> & a,const std::weak_ptr<T> & b) {
    return !a.owner_before(b)&&!b.owner_before(a)&&a.get()==b.lock().get();
}
}
KvManager::KvManager(unsigned c,unsigned w,std::shared_ptr<PhysicalMemoryLedger> ledger,size_t max_pending,ReferenceDomain domain,ModelLayout layout,bool reuse_snapshot_rows,bool selected_history)
    :layout_(layout),selected_history_(selected_history),planes_(c,w,layout,domain==ReferenceDomain::CUDA&&reuse_snapshot_rows&&bool(ledger)),
     capture_ledger_(std::move(ledger)),max_pending_(max_pending),reference_domain_(domain) {
    if(!max_pending_)throw std::invalid_argument("KV pending capacity");
    if(selected_history&&(domain!=ReferenceDomain::CUDA||layout.segmented()||!reuse_snapshot_rows||!capture_ledger_))
        throw std::invalid_argument("selected history requires CUDA row storage");
    state_.slots.resize(c);
    state_.owner=identity_;
    state_.layout=layout;
    if(layout.segmented())state_.modules.resize(c);
    else if(reuse_snapshot_rows&&capture_ledger_)cached_rows_.resize(c);
    committed_inputs_.resize(c);
    state_.reference_domain=domain;
}
void KvManager::BindWriter(std::thread::id id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (writer_ != std::thread::id{} && writer_ != id) throw std::logic_error("KV writer already bound");
    writer_ = id;
}
void KvManager::CheckWriter() const {
    if (writer_ == std::thread::id{} || writer_ != std::this_thread::get_id()) throw std::logic_error("KV write outside reference owner");
}
void KvManager::BindNativeStorage(NativeKvExport reader,NativeKvTail tail){
    CheckWriter();
    if(!reader||reference_domain_!=ReferenceDomain::CUDA||cached_rows_.empty()||layout_.segmented()){
        planes_.AllocateDense();return;
    }
    device_versions_.resize(state_.slots.size());
    export_=std::move(reader);
    if(selected_history_)complete_tail_=std::move(tail);
}
// A stale queued graph must never overwrite a committed device-only row.
// Before a legitimate rewrite preserve the previous bytes for rollback.
bool KvManager::BeginPrimary(const GraphRequest & r){
    if(!export_)return !r.device_append;
    std::lock_guard<std::mutex> lock(mutex_);CheckWriter();
    const auto & t=r.kv_transaction;
    if(!t||t->owner!=identity_||!t->prepared||t->state!=KvTransactionState::Prepared||
       !SameRequest(r,*t->prepared)||state_.prefix_epoch!=r.snapshot.prefix_epoch||
       (r.device_append&&r.begin!=state_.length))return false;
    for(const auto & stamp:r.target_set)
        if(state_.slots[stamp.position][stamp.round-1].version!=stamp.version)return false;
    if(r.device_append&&r.token_continuation&&
       (!t->predecessor||t->predecessor!=fenced_append_.lock()))return false;
    fenced_append_.reset();
    t->predecessor.reset();
    if(r.selected.empty())ExportLocked(r.begin,std::min(state_.length,r.end));
    else for(auto p:r.selected)ExportLocked(p,p+1);
    return true;
}
void KvManager::ConfirmAppend(const GraphRequest & r){
    std::lock_guard<std::mutex> lock(mutex_);CheckWriter();
    if(r.kv_transaction&&r.kv_transaction->state==KvTransactionState::Prepared)
        fenced_append_=r.kv_transaction;
}
void KvManager::ExportLocked(unsigned begin,unsigned end){
    CheckWriter();
    for(unsigned p=begin;p<end;){
        if(!device_versions_[p]){++p;continue;}
        const unsigned first=p;
        while(p<end&&p-first<32&&device_versions_[p]){
            for(const auto & cell:state_.slots[p])
                if(cell.valid&&cell.version!=device_versions_[p])
                    throw std::logic_error("stale native KV backing");
            ++p;
        }
        auto data=export_(first,p);
        if(!data.data)throw std::runtime_error("native KV export unavailable");
        planes_.WritePacked(first,p,data.data.get(),data.words);
        std::fill(device_versions_.begin()+first,device_versions_.begin()+p,0);
        stats_.exported_tokens+=p-first;
    }
}
Snapshot KvManager::AcquireSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}
SpanKVVersion KvManager::SpanVersion(unsigned b,unsigned e,unsigned target) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if(layout_.segmented()){
        if(b>=e||e>state_.length||!target||target>layout_.loops)throw std::invalid_argument("module span range");
        unsigned ready=layout_.loops;
        for(unsigned p=b;p<e;++p)ready=std::min(ready,state_.modules[p].ready);
        const bool exact=state_.full_output_prefix>=e;
        return {b,e,ready,std::max(target,ready),exact,exact?ApproxQualityClass::EXACT_PREFIX:ApproxQualityClass::REUSE_APPROX,
                state_.prefix_epoch,state_.commit_seq};
    }
    if(b>=e||e>state_.length||!target||target>4)throw std::invalid_argument("span version range");
    SpanKVVersion v{b,e,4,target,true,ApproxQualityClass::EXACT_PREFIX,state_.prefix_epoch,state_.commit_seq};
    for(unsigned p=b;p<e;++p){unsigned completed=0;for(unsigned q=0;q<4;++q){const auto & s=state_.slots[p][q];if(!s.valid||!s.computed)break;++completed;v.exact_dependency=v.exact_dependency&&strict_slot(s);v.quality_class=std::max(v.quality_class,s.quality);}v.completed_depth=std::min(v.completed_depth,completed);}
    if(v.completed_depth<target){v.exact_dependency=false;v.quality_class=ApproxQualityClass::REUSE_APPROX;}
    v.target_depth=std::max(v.target_depth,v.completed_depth);return v;
}
GraphRequest KvManager::PrepareLocked(GraphRequest r,bool token_extension,bool prefer_resident) {
    if(r.prefill){
        r.snapshot.reference_domain=reference_domain_;
        validate_graph(r);
        if(r.begin!=state_.length||(!selected_history_&&state_.exact_prefix.back()!=state_.length))
            throw std::invalid_argument("prefill requires a readable append");
        if(selected_history_){
            ReadContract c;c.mode=ReadMode::SELECTED_HISTORY;c.end=r.begin;c.prefix_epoch=state_.prefix_epoch;
            if(DemandDrivenCausalBarrier{}.Check(state_,c).action!=BarrierAction::Pass)
                throw std::invalid_argument("prefill has missing mixed history");
        }
    }
    if(layout_.segmented()||r.modules)throw std::invalid_argument("use PrepareModule for segmented execution");
    if(stats_.closed)throw std::logic_error("KV manager closed");
    if(r.token_continuation&&!token_extension)throw std::invalid_argument("use ContinueToken for unpublished token state");
    if(r.fixed_token_replay&&(r.end>state_.length||r.r_begin||r.token_continuation||r.recovery||r.tokens.size()!=r.end-r.begin))
        throw std::invalid_argument("replay must cover committed inputs");
    if(r.fixed_token_replay)for(unsigned p=r.begin;p<r.end;++p)
        if(committed_inputs_[p]!=r.tokens[p-r.begin])throw std::invalid_argument("replay token mismatch");
    if(r.end>state_.slots.size()||r.begin>=r.end||r.r_begin>=r.r_end||r.r_end>kRounds||
       (r.recovery&&r.r_begin==0)||(!r.recovery&&!r.token_continuation&&r.r_begin!=0))throw std::invalid_argument("KV preparation range");
    // Re-preparing always issues a new ticket and a fresh physical read view.
    r.kv_transaction.reset();r.snapshot_slices.reset();r.snapshot_rows.reset();r.snapshot_reservation.reset();
    PruneTransactions();
    if(transactions_.size()>=max_pending_)throw std::runtime_error("RESOURCE_EXHAUSTED: KV pending transactions");
    r.snapshot = state_;
    // Only selected-history decode guarantees that continuation will never
    // schedule a prefix repair over the unpublished device tail.
    const bool adaptive_tail=complete_tail_&&r.current_round_features&&r.export_features&&
        r.end==r.begin+1&&r.r_end>=2&&!r.prefill&&(!r.r_begin||token_extension);
    r.device_append=export_&&prefer_resident&&r.begin==state_.length&&!r.recovery&&!r.fixed_token_replay&&
        r.tokens.size()==r.end-r.begin&&(adaptive_tail||(!r.r_begin&&r.r_end==kRounds&&
        !r.token_continuation&&(state_.exact_prefix[kRounds-1]==r.begin||selected_history_)));
    r.read_set.clear(); r.target_set.clear();
    // Conservative read set: all rounds in the causal prefix plus the resume boundary.
    for (unsigned p = 0; p < r.begin; ++p)
        for (unsigned q = 1; q <= r.r_end; ++q) r.read_set.push_back({p, q, state_.slots[p][q-1].version});
    for (unsigned p = r.begin; p < r.end; ++p) {
        if(!r.selected.empty()&&!std::binary_search(r.selected.begin(),r.selected.end(),p)){
            for(unsigned q=1;q<=r.r_end;++q)r.read_set.push_back({p,q,state_.slots[p][q-1].version});
            continue;
        }
        if (r.recovery) r.read_set.push_back({p, r.r_begin, state_.slots[p][r.r_begin-1].version});
        for (unsigned q = (r.token_continuation?0:r.r_begin) + 1; q <= r.r_end; ++q) r.target_set.push_back({p, q, state_.slots[p][q-1].version});
    }
    if(prefer_resident&&reference_domain_==ReferenceDomain::CUDA&&!cached_rows_.empty()&&!r.read_set.empty()){
        auto prepared=IssueLocked(std::move(r));
        prepared.kv_transaction->awaiting_prefix=true;
        return prepared;
    }
    if(!cached_rows_.empty()&&!r.read_set.empty())CaptureRows(r);
    else if(capture_ledger_&&!r.read_set.empty()) {
        const auto bytes=uint64_t(r.read_set.size())*planes_.words_per_token()*sizeof(uint16_t);
        static std::atomic<uint64_t> capture_id{0};
        auto lease=capture_ledger_->Reserve("snapshot."+std::to_string(++capture_id),bytes);
        if(!lease)throw std::runtime_error("RESOURCE_EXHAUSTED: immutable snapshot");
        const auto ledger=capture_ledger_;
        auto charge=std::shared_ptr<void>(new MemoryLease(*lease),[ledger](void * p){auto * l=static_cast<MemoryLease *>(p);ledger->Release(*l,true);delete l;});
        struct CapturedPayload {std::shared_ptr<void> charge;std::vector<KVSlice> slices;};
        auto payload=std::make_shared<CapturedPayload>();payload->charge=std::move(charge);payload->slices.reserve(r.read_set.size());
        for(const auto & stamp:r.read_set)payload->slices.push_back({stamp.position,stamp.round,planes_.Read(stamp.position,stamp.round)});
        stats_.snapshot_rows_copied+=r.read_set.size();
        r.snapshot_slices=std::shared_ptr<const std::vector<KVSlice>>(payload,&payload->slices);
        r.snapshot_reservation=std::move(payload);
    }
    return IssueLocked(std::move(r));
}
bool KvManager::ResolvePrimary(GraphRequest & r,const std::vector<uint8_t> & resident){
    std::lock_guard<std::mutex> lock(mutex_);CheckWriter();
    const auto & t=r.kv_transaction;
    if(!t||t->owner!=identity_)return false;
    if(!t->awaiting_prefix)return true;
    // Binding the payload later is safe only if the complete original read
    // set still exists. Never rebase a ticket onto a newer version.
    if(stats_.closed||!t->prepared||t->state!=KvTransactionState::Prepared||
       !SameRequest(r,*t->prepared)||state_.prefix_epoch!=r.snapshot.prefix_epoch)return false;
    for(const auto & s:r.read_set)if(state_.slots[s.position][s.round-1].version!=s.version)return false;
    if(!resident.empty()&&resident.size()!=r.read_set.size())return false;
    if(!resident.empty()&&std::all_of(resident.begin(),resident.end(),[](auto v){return v==1;}))++stats_.resident_reads;
    else{
        ++stats_.resident_misses;
        CaptureRows(r,resident);t->rows=r.snapshot_rows;
    }
    t->awaiting_prefix=false;
    return true;
}
void KvManager::CaptureRows(GraphRequest & r,const std::vector<uint8_t> & resident){
    if(export_){
        // Only the owner may issue a device transfer. Secondary requests are
        // prepared on that thread, then handed to the worker as frozen rows.
        if(resident.empty())ExportLocked(0,r.recovery?r.end:r.begin);
        else for(size_t i=0;i<resident.size();++i)if(!resident[i]){
            const auto pos=r.read_set[i].position;
            if(device_versions_[pos])ExportLocked(pos,pos+1);
        }
    }
    // One charge per physical row. Cache eviction drops only the manager's
    // reference. Worker and result copies pin the old version until drained.
    struct Charge {
        std::shared_ptr<PhysicalMemoryLedger> ledger;
        MemoryLease lease;
        ~Charge(){if(lease.id)ledger->Release(lease,true);}
    };
    struct Row {Charge charge;KVSlice slice;};
    static std::atomic<uint64_t> serial{0};
    const auto bytes=uint64_t(planes_.words_per_token())*sizeof(uint16_t);
    auto rows=std::make_shared<GraphRequest::FrozenRows>();
    rows->reserve(r.read_set.size());
    for(const auto & s:r.read_set){
        if(!resident.empty()&&resident.at(rows->size())){rows->push_back({});continue;}
        auto & entry=cached_rows_.at(s.position).at(s.round-1);
        if(entry.slice&&entry.version==s.version){
            ++stats_.snapshot_rows_reused;
        }else{
            entry={};
            auto row=std::make_shared<Row>();
            row->charge.ledger=capture_ledger_;
            auto lease=capture_ledger_->Reserve("snapshot.row."+std::to_string(++serial),bytes);
            if(!lease){
                for(auto & p:cached_rows_)p={};
                throw std::runtime_error("RESOURCE_EXHAUSTED: immutable snapshot row");
            }
            row->charge.lease=*lease;
            row->slice={s.position,s.round,planes_.Read(s.position,s.round)};
            entry={s.version,std::shared_ptr<const KVSlice>(row,&row->slice)};
            ++stats_.snapshot_rows_copied;
        }
        rows->push_back(entry.slice);
    }
    r.snapshot_rows=std::move(rows);
}
void KvManager::TrimSnapshotCache(){
    std::lock_guard<std::mutex> lock(mutex_);
    for(auto & p:cached_rows_)p={};
}
GraphRequest KvManager::IssueLocked(GraphRequest r){
    auto ticket=std::make_shared<KvTransaction>();
    ticket->owner=identity_;ticket->serial=++next_transaction_;
    ticket->prepared=r;ticket->payload=r.snapshot_slices;ticket->reservation=r.snapshot_reservation;
    ticket->rows=r.snapshot_rows;
    ticket->prepared->snapshot_slices.reset();ticket->prepared->snapshot_rows.reset();ticket->prepared->snapshot_reservation.reset();
    transactions_.emplace(ticket->serial,ticket);r.kv_transaction=std::move(ticket);++stats_.prepared;
    return r;
}
GraphRequest KvManager::Prepare(GraphRequest r,bool prefer_resident) {
    validate_graph(r,true);
    if(r.recovery)throw std::invalid_argument("use PrepareRecovery with checkpoint versions");
    std::lock_guard<std::mutex> lock(mutex_);return PrepareLocked(std::move(r),false,prefer_resident);
}
std::optional<GraphRequest> KvManager::PreparePreview(GraphRequest r,uint64_t epoch){
    validate_graph(r);
    std::lock_guard<std::mutex> lock(mutex_);
    if(stats_.closed||layout_.segmented()||epoch!=state_.prefix_epoch||
       r.begin!=state_.length||r.end!=r.begin+1||r.end>state_.slots.size()||
       r.r_begin||r.prefill||r.fixed_token_replay||r.recovery||r.token_continuation)return {};
    for(unsigned p=0;p<r.begin;++p)for(unsigned q=0;q<r.r_end;++q){
        const auto & cell=state_.slots[p][q];
        if(!cell.valid||cell.epoch!=epoch||cell.numeric!=NumericClass::REFERENCE)return {};
    }
    auto ticket=PrepareLocked(std::move(r),false,bool(export_));
    ticket.kv_transaction->preview_only=true;
    return ticket;
}
GraphRequest KvManager::PrepareRecovery(GraphRequest r,const std::vector<KvResumeBoundary> & boundaries,bool prefer_resident) {
    const bool joint=r.joint_projection!=JointProjection::Compact;
    if(joint){
        r.snapshot.reference_domain=reference_domain_;r.snapshot.layout=layout_;
        validate_graph(r,false,prefer_resident&&HasNativeStorage());
    }else if(r.partial_prefill){
        r.snapshot.reference_domain=reference_domain_;
        validate_graph(r,!prefer_resident);
    }else validate_graph(r,true,prefer_resident&&reference_domain_==ReferenceDomain::CUDA&&HasNativeStorage());
    std::lock_guard<std::mutex> lock(mutex_);
    if(!r.recovery||r.begin>=r.end||r.end>state_.length||boundaries.size()!=r.row_count())
        throw std::invalid_argument("KV recovery checkpoints");
    if(!r.selected.empty()){
        ReadContract c;c.end=r.end;c.prefix_epoch=state_.prefix_epoch;c.mode=ReadMode::SELECTED_HISTORY;
        if(!selected_history_||!joint||DemandDrivenCausalBarrier{}.Check(state_,c).action!=BarrierAction::Pass)
            throw std::invalid_argument("unavailable selected history");
        for(size_t i=0;i<boundaries.size();++i){
            const auto p=r.selected[i];const auto & b=boundaries[i];const auto & row=state_.slots[p];
            if(b.position!=p||b.round!=2||b.prefix_epoch!=state_.prefix_epoch||b.version!=row[1].version||
               row[2].computed||row[3].computed||row[2].materialized_from!=2||row[3].materialized_from!=2)
                throw std::runtime_error("STALE_CHECKPOINT: sparse H2");
        }
        return PrepareLocked(std::move(r),false,true);
    }
    // A strict batch starts exactly at the first missing round. No holes in
    // the input matrix and no overwriting an already strict intermediate row.
    if((r.partial_prefill||joint)&&(state_.exact_prefix[r.r_begin-1]<r.end||
       state_.exact_prefix[r.r_begin]!=r.begin||state_.exact_prefix[r.r_end-1]!=r.begin))
        throw std::runtime_error("STALE_CHECKPOINT: recovery frontier");
    for(unsigned p=r.begin;p<r.end;++p) {
        const auto & b=boundaries[p-r.begin];
        if(b.position!=p||!b.round||b.round>kRounds||b.round!=r.r_begin||b.prefix_epoch!=state_.prefix_epoch)
            throw std::runtime_error("STALE_CHECKPOINT: KV epoch or boundary");
        const auto & s=state_.slots[p][b.round-1];
        if(!s.valid||!s.computed||s.epoch!=b.prefix_epoch||s.version!=b.version||((r.partial_prefill||joint)&&!strict_slot(s)))
            throw std::runtime_error("STALE_CHECKPOINT: KV version");
    }
    return PrepareLocked(std::move(r),false,prefer_resident);
}
BarrierDecision KvManager::CheckRead(const ReadContract & c,const PolicyConfig & p,double blocked,double hard) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if(c.mode==ReadMode::SELECTED_HISTORY&&!selected_history_)return {BarrierAction::Conflict,0,0};
    if(stats_.closed)return {BarrierAction::Blocked,0,0};
    return DemandDrivenCausalBarrier{p}.Check(state_,c,blocked,hard);
}
KvReadView KvManager::AcquireRead(GraphRequest r,const ReadContract & c,const PolicyConfig & p,bool prefer_resident) {
    validate_graph(r,true);
    std::lock_guard<std::mutex> lock(mutex_);
    if(stats_.closed)return {{BarrierAction::Blocked,0,0},{}};
    if(c.mode==ReadMode::SELECTED_HISTORY&&!selected_history_)return {{BarrierAction::Conflict,0,0},{}};
    // A caller cannot validate a shorter/shallower history than its graph reads.
    if(c.end!=r.begin||c.round!=r.r_end||r.recovery||r.token_continuation)
        throw std::invalid_argument("KV read contract does not cover decode");
    const auto decision=DemandDrivenCausalBarrier{p}.Check(state_,c);
    if(decision.action!=BarrierAction::Pass)return {decision,{}};
    return {decision,PrepareLocked(std::move(r),false,prefer_resident)};
}
KvReadView KvManager::ContinueToken(GraphRequest r,const StagedResult & previous,const ReadContract & c,const PolicyConfig & p,uint64_t generation,bool prefer_resident) {
    validate_graph(r);
    const auto & old=previous.request;
    if(!r.token_continuation||r.begin!=old.begin||r.end!=old.end||r.r_begin!=old.r_end||
       r.device_generation!=old.device_generation||r.tokens!=old.tokens||r.hidden!=previous.hidden||
       old.recovery||!old.current_round_features||c.end!=r.begin||c.round!=r.r_end)
        throw std::invalid_argument("token continuation origin mismatch");
    std::lock_guard<std::mutex> lock(mutex_);
    if(stats_.closed||state_.length!=r.begin||previous.numeric!=NumericClass::REFERENCE||ValidatePreparedLocked(previous,generation)!=CommitStatus::Committed||
       CommitPayload(previous,generation,false)!=CommitStatus::Committed)return {{BarrierAction::Conflict,0,0},{}};
    auto strict=p;strict.allow_calibrated_gpu_strict=false;
    if(!selected_history_||c.mode!=ReadMode::SELECTED_HISTORY)strict.barrier_mode_override="strict";
    auto contract=c;contract.low_risk_calibrated=false;contract.allow_cross_backend=false;
    const auto decision=DemandDrivenCausalBarrier{strict}.Check(state_,contract);
    if(decision.action!=BarrierAction::Pass)return {decision,{}};
    if(old.device_append&&(!prefer_resident||!complete_tail_||!r.export_features))
        return {{BarrierAction::Conflict,0,0},{}};
    CancelLocked(old.kv_transaction);PruneTransactions();
    auto next=PrepareLocked(std::move(r),true,prefer_resident);
    if(next.device_append!=old.device_append){
        CancelLocked(next.kv_transaction);
        return {{BarrierAction::Conflict,0,0},{}};
    }
    if(next.device_append)next.kv_transaction->predecessor=old.kv_transaction;
    return {decision,std::move(next)};
}
void KvManager::PruneTransactions() {
    for(auto i=transactions_.begin();i!=transactions_.end();) {
        const auto ticket=i->second.lock();
        if(!ticket||ticket->state!=KvTransactionState::Prepared)i=transactions_.erase(i);else ++i;
    }
}
bool KvManager::CancelLocked(const std::shared_ptr<KvTransaction> & t) {
    if(!t||t->owner!=identity_||t->state!=KvTransactionState::Prepared)return false;
    t->state=KvTransactionState::Cancelled;t->receipt=KvCommitReceipt{CommitStatus::Cancelled,0};
    t->prepared.reset();++stats_.cancelled;return true;
}
bool KvManager::Cancel(const GraphRequest & r) {
    std::lock_guard<std::mutex> lock(mutex_);return CancelLocked(r.kv_transaction);
}
size_t KvManager::CancelJob(uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex_);size_t count=0;
    for(const auto & entry:transactions_)if(auto t=entry.second.lock())
        if(t->prepared&&t->prepared->id==id&&CancelLocked(t))++count;
    PruneTransactions();return count;
}
void KvManager::Close() {
    std::lock_guard<std::mutex> lock(mutex_);stats_.closed=true;
    cached_rows_.clear();
    for(const auto & entry:transactions_)CancelLocked(entry.second.lock());
    PruneTransactions();
}
bool KvManager::IsCancelled(const GraphRequest & r) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_.closed||(r.kv_transaction&&r.kv_transaction->owner==identity_&&
        r.kv_transaction->state==KvTransactionState::Cancelled);
}
KvManagerStats KvManager::Stats() const {
    std::lock_guard<std::mutex> lock(mutex_);auto stats=stats_;
    stats.host_payload_bytes=planes_.allocated_bytes();
    for(const auto & entry:transactions_)if(auto t=entry.second.lock())
        if(t->state==KvTransactionState::Prepared)++stats.pending;
    return stats;
}
std::optional<KvCommitReceipt> KvManager::Receipt(const GraphRequest & r) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if(!r.kv_transaction||r.kv_transaction->owner!=identity_)return {};
    return r.kv_transaction->receipt;
}
CommitStatus KvManager::ValidatePreparedLocked(const StagedResult & result,uint64_t generation) const {
    const auto & t=result.request.kv_transaction;
    if(!t||t->owner!=identity_)return CommitStatus::Invalid;
    if(t->state==KvTransactionState::Cancelled)return CommitStatus::Cancelled;
    if(t->state!=KvTransactionState::Prepared)return CommitStatus::Conflict;
    if(t->awaiting_prefix||t->preview_only)return CommitStatus::Invalid;
    if(result.request.device_generation!=generation)return CommitStatus::StaleGeneration;
    if(result.request.snapshot.prefix_epoch!=state_.prefix_epoch)return CommitStatus::Conflict;
    if(!SameRequest(result.request,*t->prepared)||!SameOwner(result.request.snapshot_slices,t->payload)||
       !SameOwner(result.request.snapshot_rows,t->rows)||
       !SameOwner(result.request.snapshot_reservation,t->reservation))return CommitStatus::Invalid;
    return CommitStatus::Committed;
}
CommitStatus KvManager::Commit(const StagedResult & result,uint64_t generation) {
    std::lock_guard<std::mutex> lock(mutex_);CheckWriter();
    const auto & t=result.request.kv_transaction;
    if(!t||t->owner!=identity_){++stats_.rejected;return CommitStatus::Invalid;}
    if(t->state==KvTransactionState::Cancelled)return CommitStatus::Cancelled;
    if(t->state!=KvTransactionState::Prepared)return CommitStatus::Conflict;
    auto status=ValidatePreparedLocked(result,generation);
    if(status==CommitStatus::Committed)status=CommitPayload(result,generation);
    t->state=status==CommitStatus::Committed?KvTransactionState::Committed:
        status==CommitStatus::Cancelled?KvTransactionState::Cancelled:KvTransactionState::Rejected;
    t->receipt=KvCommitReceipt{status,status==CommitStatus::Committed?state_.commit_seq:0};
    t->prepared.reset();transactions_.erase(t->serial);
    if(status==CommitStatus::Committed){
        ++stats_.committed;
        if(!result.request.fixed_token_replay&&!result.request.modules)
            t->published_version.store(state_.commit_seq,std::memory_order_release);
    }
    else if(status==CommitStatus::Cancelled)++stats_.cancelled;
    else if(status==CommitStatus::Conflict||status==CommitStatus::StaleGeneration)++stats_.conflicts;
    else ++stats_.rejected;
    return status;
}
uint64_t PublishedRowVersion(const std::shared_ptr<KvTransaction> & ticket){
    return ticket?ticket->published_version.load(std::memory_order_acquire):0;
}
// Each target replaces only uncomputed copies. Later computed rows already
// consumed that copy, so their provenance is approximate and remains frozen.
// Strict readers cannot mistake them for a recomputed closed prefix.
CommitStatus KvManager::CommitSelected(const StagedResult & result){
    const auto & r=result.request;
    if(!selected_history_||!r.recovery||result.numeric!=NumericClass::REFERENCE||
       r.end>state_.length||result.slices.size()!=r.target_set.size()||result.packed_prefill||
       result.packed_words||result.device_published||!result.logits.empty())return CommitStatus::Invalid;
    for(const auto & v:r.read_set)if(state_.slots[v.position][v.round-1].version!=v.version)return CommitStatus::Conflict;
    std::set<std::pair<unsigned,unsigned>> expected;
    for(const auto & v:r.target_set){
        if(state_.slots[v.position][v.round-1].version!=v.version)return CommitStatus::Conflict;
        expected.emplace(v.position,v.round);
    }
    for(const auto & v:result.slices)
        if(v.data.size()!=planes_.words_per_token()||!expected.erase({v.position,v.round}))return CommitStatus::Invalid;
    for(auto p:r.selected){
        const auto & row=state_.slots[p];
        if(!strict_slot(row[1])||row[2].computed||row[3].computed||
           row[3].version!=r.snapshot.slots[p][3].version||device_versions_[p])return CommitStatus::Conflict;
    }
    for(const auto & v:result.slices)planes_.Write(v);
    const auto seq=++state_.commit_seq;
    auto prefix=state_.exact_prefix;
    for(auto p:r.selected){
        auto & row=state_.slots[p];
        for(unsigned q=3;q<=r.r_end;++q){
            const bool closed=prefix[q-1]==p&&strict_slot(row[q-2]);
            row[q-1]={true,true,closed,q,NumericClass::REFERENCE,
                closed?ApproxQualityClass::EXACT_PREFIX:ApproxQualityClass::BOUNDED_WINDOW,
                seq,state_.prefix_epoch,closed?kContextLimit:0u,closed?0u:q-2};
            if(closed)++prefix[q-1];
        }
        if(r.r_end==3){
            planes_.Materialize(p,3,4);
            row[3]=row[2];row[3].computed=row[3].exact_dependency=false;
            row[3].quality=ApproxQualityClass::REUSE_APPROX;
            row[3].oldest_approx=std::min(p,row[2].oldest_approx);
            row[3].max_round_gap=std::max(1u,row[2].max_round_gap);
        }
    }
    RecomputeFrontiers();published_.store(seq,std::memory_order_release);
    return CommitStatus::Committed;
}
CommitStatus KvManager::CommitPayload(const StagedResult & result, uint64_t generation,bool publish) {
    const auto & r = result.request;
    if(result.reference_domain!=reference_domain_)return CommitStatus::Invalid;
    if (r.device_generation != generation) return CommitStatus::StaleGeneration;
    if (result.status == BackendStatus::CANCELLED) return CommitStatus::Cancelled;
    if (result.status != BackendStatus::OK || !result.staging_visible || r.snapshot.prefix_epoch != state_.prefix_epoch)
        return CommitStatus::Conflict;
    const bool packed=bool(result.packed_prefill);
    if(result.device_published!=r.device_append)return CommitStatus::Invalid;
    if(!r.selected.empty())return publish?CommitSelected(result):CommitStatus::Invalid;
    if(r.partial_prefill&&(result.numeric!=NumericClass::REFERENCE||result.hidden.size()!=r.hidden.size()||
       !std::all_of(result.hidden.begin(),result.hidden.end(),[](float x){return std::isfinite(x);})||
       !result.logits.empty()))return CommitStatus::Invalid;
    if(r.device_append&&(!export_||(!publish&&!complete_tail_)||r.begin!=state_.length||r.kv_transaction!=fenced_append_.lock()||
       packed||result.packed_words||!result.slices.empty()||result.numeric!=NumericClass::REFERENCE))
        return CommitStatus::Invalid;
    if(packed||result.packed_words){
        if(!packed||!r.prefill||layout_.segmented()||reference_domain_!=ReferenceDomain::CUDA||
           r.begin!=state_.length||r.end<=r.begin||!result.slices.empty()||planes_.width()%2||
           result.packed_words!=size_t(r.end-r.begin)*planes_.words_per_token()*kRounds)return CommitStatus::Invalid;
    }
    if(layout_.segmented())return publish?CommitModule(result):CommitStatus::Invalid;
    if (r.begin >= r.end || r.end > state_.slots.size() || r.r_begin >= r.r_end || r.r_end > 4) return CommitStatus::Invalid;
    auto matches = [&](const ReadStamp & s) {
        return s.position < state_.slots.size() && s.round >= 1 && s.round <= 4 && state_.slots[s.position][s.round-1].version == s.version;
    };
    for (const auto & s : r.read_set) if (!matches(s)) return CommitStatus::Conflict;
    for (const auto & s : r.target_set) if (!matches(s)) return CommitStatus::Conflict;
    // An old global seq is legal after an unrelated append, but every actual dependency/target must match.
    const auto first_round=r.token_continuation?0:r.r_begin;
    if(r.token_continuation&&state_.length!=r.begin)return CommitStatus::Conflict;
    if (r.snapshot.commit_seq > state_.commit_seq || r.target_set.size() != (r.end-r.begin)*(r.r_end-first_round)) return CommitStatus::Conflict;
    std::set<std::pair<unsigned,unsigned>> targets,reads;
    for(const auto & s:r.target_set) {
        if(s.position<r.begin||s.position>=r.end||s.round<=first_round||s.round>r.r_end||!targets.emplace(s.position,s.round).second)return CommitStatus::Invalid;
    }
    for(const auto & s:r.read_set)if(!reads.emplace(s.position,s.round).second)return CommitStatus::Invalid;
    for(unsigned p=0;p<r.begin;++p)for(unsigned q=1;q<=r.r_end;++q)if(!reads.count({p,q}))return CommitStatus::Invalid;
    if(r.recovery)for(unsigned p=r.begin;p<r.end;++p)if(!reads.count({p,r.r_begin}))return CommitStatus::Invalid;
    if (!r.device_append&&!packed&&result.slices.size() != r.target_set.size()) return CommitStatus::Invalid;
    std::set<std::pair<unsigned,unsigned>> coords;
    for (const auto & s : result.slices) {
        if (s.position < r.begin || s.position >= r.end || s.round <= first_round || s.round > r.r_end ||
            s.data.size() != planes_.words_per_token() || !coords.emplace(s.position,s.round).second) return CommitStatus::Invalid;
    }
    if(!publish)return CommitStatus::Committed;
    if(export_&&!r.device_append)ExportLocked(r.begin,std::min(r.end,state_.length));
    // Allocate every required host position before altering any committed bytes.
    if(!r.device_append)planes_.ReserveHost(r.begin,r.end);
    // Derive closure from authoritative provenance, never trust a backend's 'exact' flag.
    // A fused R1..R4 graph reads R4 history only after producing R1..R3.
    // Propagate each stamp to its own round and later rounds, never backwards.
    struct Ancestry {
        bool closed=true;
        NumericClass numeric=NumericClass::REFERENCE;
        unsigned oldest=kContextLimit,gap=0;
    };
    std::array<Ancestry,kRounds> ancestry;
    for(auto & a:ancestry)a.numeric=result.numeric;
    for (const auto & stamp : r.read_set) {
        const auto & s = state_.slots[stamp.position][stamp.round-1];
        // Causal completeness and numeric ancestry are separate contracts. In particular,
        // a closed GPU prefix stays causally closed without becoming native HTP state.
        for(unsigned q=stamp.round;q<=r.r_end;++q){
            auto & a=ancestry[q-1];
            if(s.numeric==NumericClass::CROSS_BACKEND_FP16)a.numeric=NumericClass::CROSS_BACKEND_FP16;
            if(!closed_slot(s)){
                a.closed=false;
                a.oldest=std::min(a.oldest,std::min(stamp.position,s.oldest_approx));
                a.gap=std::max(a.gap,std::max(s.max_round_gap,stamp.round-s.materialized_from));
            }
        }
    }
    const uint64_t seq = state_.commit_seq + 1;
    // Native fixed-input replay can reproduce a strict lower round exactly.
    // Keep its old version only if the entire batch and all lower rounds
    // match, including native, closed ancestry. Never promote copied bytes.
    unsigned unchanged=first_round;
    if(r.fixed_token_replay){
        for(unsigned q=1;q<=r.r_end;++q){
            if(!ancestry[q-1].closed||ancestry[q-1].numeric!=NumericClass::REFERENCE)break;
            bool equal=true;
            for(const auto & s:result.slices)if(s.round==q){
                const auto & old=state_.slots[s.position][q-1];
                if(!strict_slot(old)||old.epoch!=state_.prefix_epoch||!planes_.Matches(s)){equal=false;break;}
            }
            if(!equal)break;
            unchanged=q;
        }
        stats_.preserved_replay_slots+=uint64_t(unchanged)*(r.end-r.begin);
    }
    // Shadow payload has already been validated in full; host copies cannot partially fail.
    if(r.device_append){
        // All dependency checks have succeeded. Even a partial copy failure
        // can only affect the uncommitted position, never a published prefix.
        if(r.r_end<kRounds&&(!complete_tail_||!complete_tail_(r.begin,r.r_end)))
            return CommitStatus::Invalid;
        planes_.DropHost(r.begin,r.end);
        std::fill(device_versions_.begin()+r.begin,device_versions_.begin()+r.end,seq);
        (r.prefill?stats_.native_prefill_tokens:stats_.native_decode_tokens)+=r.end-r.begin;
        fenced_append_.reset();
    }else if(packed)planes_.WritePacked(r.begin,r.end,result.packed_prefill.get(),result.packed_words);
    else for (const auto & s : result.slices) if(s.round>unchanged)planes_.Write(s);
    // Upgrading a source invalidates conservative dependent suffixes, including materialized copies.
    for (unsigned p = r.begin; p < state_.length; ++p) {
        for (unsigned q = 1; q <= 4; ++q) {
            auto & slot = state_.slots[p][q-1];
            if (unchanged<r.r_end&&q>unchanged&&(p>=r.end||q>r.r_end)) {
                if(slot.valid){
                    if(slot.computed)++stats_.invalidated_computed;
                    else ++stats_.invalidated_copies;
                }
                slot.valid=false; slot.version=seq;
            }
        }
    }
    for (const auto & s : r.target_set) {
        if(s.round<=unchanged)continue;
        auto & slot = state_.slots[s.position][s.round-1];
        const auto & a=ancestry[s.round-1];
        slot = {true, true, a.closed, s.round, a.numeric,
                a.closed ? ApproxQualityClass::EXACT_PREFIX : ApproxQualityClass::BOUNDED_WINDOW,
                seq, state_.prefix_epoch, a.oldest, a.gap};
    }
    if(r.device_append&&r.r_end<kRounds){
        auto & row=state_.slots[r.begin];
        for(unsigned q=r.r_end+1;q<=kRounds;++q){
            auto & dst=row[q-1];
            dst=row[r.r_end-1];
            dst.computed=dst.exact_dependency=false;
            dst.quality=ApproxQualityClass::REUSE_APPROX;
            dst.oldest_approx=std::min(r.begin,dst.oldest_approx);
            dst.max_round_gap=std::max(q-r.r_end,dst.max_round_gap);
        }
    }
    if(!r.recovery&&r.tokens.size()==r.end-r.begin)
        for(unsigned p=r.begin;p<r.end;++p)committed_inputs_[p]=r.tokens[p-r.begin];
    state_.length = std::max(state_.length, r.end);
    state_.commit_seq = seq; RecomputeFrontiers();
    published_.store(seq, std::memory_order_release);
    return CommitStatus::Committed;
}
void KvManager::RecomputeFrontiers() {
    for(size_t p=0;p<cached_rows_.size();++p)for(unsigned q=0;q<kRounds;++q){
        auto & cached=cached_rows_[p][q];
        const auto & slot=state_.slots[p][q];
        if(cached.slice&&(p>=state_.length||!slot.valid||slot.version!=cached.version))cached={};
    }
    state_.exact_prefix.fill(0);
    if(layout_.segmented()){
        for(unsigned q=0;q<layout_.loops;++q){
            auto & n=state_.exact_prefix[q];
            while(n<state_.length&&state_.modules[n].ready>q)++n;
        }
        auto & n=state_.full_output_prefix;n=0;
        while(n<state_.length){
            const auto & m=state_.modules[n];
            if(!m.input||!m.output||m.output_depth!=layout_.loops||m.ready!=layout_.loops||
               m.output_source!=state_.slots[n][layout_.loops-1].version)break;
            ++n;
        }
        return;
    }
    for (unsigned q = 0; q < 4; ++q)
        while (state_.exact_prefix[q] < state_.length && strict_slot(state_.slots[state_.exact_prefix[q]][q])) ++state_.exact_prefix[q];
}
std::optional<unsigned> KvManager::FillMissing(unsigned end,unsigned depth,uint64_t epoch){
    std::lock_guard<std::mutex> lock(mutex_);CheckWriter();
    if(layout_.segmented()||stats_.closed||state_.prefix_epoch!=epoch||
       end>state_.length||!depth||depth>kRounds)return {};
    // Check all sources before writing. Only a computed lower round can
    // supply a missing row. Copies never become sources of further copies.
    struct Copy {unsigned p,from,to;};
    std::vector<Copy> copies;
    for(unsigned p=0;p<end;++p){
        unsigned source=0;
        for(unsigned q=1;q<=depth;++q){
            const auto & cell=state_.slots[p][q-1];
            if(cell.valid){
                if(cell.epoch!=epoch||cell.numeric!=NumericClass::REFERENCE)return {};
                if(cell.computed)source=q;
            }else{
                if(!source)return {};
                copies.push_back({p,source,q});
            }
        }
    }
    if(copies.empty())return 0u;
    if(export_)for(const auto & c:copies)if(device_versions_[c.p])ExportLocked(c.p,c.p+1);
    // Any failed copy still targets an invalid cell. Publish as one version.
    for(const auto & c:copies)planes_.Materialize(c.p,c.from,c.to);
    const auto seq=++state_.commit_seq;
    for(const auto & c:copies){
        auto & dst=state_.slots[c.p][c.to-1];
        dst=state_.slots[c.p][c.from-1];dst.computed=dst.exact_dependency=false;
        dst.materialized_from=c.from;dst.quality=ApproxQualityClass::REUSE_APPROX;dst.version=seq;
        dst.oldest_approx=std::min(c.p,dst.oldest_approx);
        dst.max_round_gap=std::max(dst.max_round_gap,c.to-c.from);
    }
    RecomputeFrontiers();published_.store(seq,std::memory_order_release);
    return unsigned(copies.size());
}
bool KvManager::Materialize(unsigned b, unsigned e, unsigned target) {
    std::lock_guard<std::mutex> lock(mutex_); CheckWriter();
    if(layout_.segmented())return false;
    if(stats_.closed)return false;
    if (e > state_.length || b > e || !target || target > 4) return false;
    for (unsigned p = b; p < e; ++p) {
        const auto & dst = state_.slots[p][target-1];
        if (dst.valid && dst.computed) continue;
        unsigned source = target;
        while (source && !(state_.slots[p][source-1].valid && state_.slots[p][source-1].computed)) --source;
        if (!source) return false;
    }
    const auto seq = ++state_.commit_seq;
    for (unsigned p = b; p < e; ++p) {
        auto & dst = state_.slots[p][target-1];
        if (dst.valid && dst.computed) continue;
        unsigned source = target;
        while (!(state_.slots[p][source-1].valid && state_.slots[p][source-1].computed)) --source;
        if(export_&&device_versions_[p])ExportLocked(p,p+1);
        planes_.Materialize(p, source, target);
        dst = state_.slots[p][source-1]; dst.computed = false; dst.exact_dependency = false;
        dst.materialized_from = source; dst.quality = ApproxQualityClass::REUSE_APPROX;
        dst.version = seq; dst.oldest_approx = std::min(p, dst.oldest_approx);
        dst.max_round_gap = std::max(dst.max_round_gap,target-source);
    }
    RecomputeFrontiers(); published_.store(seq,std::memory_order_release); return true;
}
unsigned KvManager::RetainPrompt(const std::vector<int32_t> & prompt,bool reuse) {
    std::lock_guard<std::mutex> lock(mutex_);CheckWriter();PruneTransactions();
    if(stats_.closed||!transactions_.empty())throw std::logic_error("prompt alignment needs a drained KV manager");
    if(prompt.empty()||prompt.size()>state_.slots.size())throw std::invalid_argument("invalid prompt length");
    unsigned ready=state_.length;
    if(layout_.segmented())ready=state_.full_output_prefix;
    else if(selected_history_){
        for(unsigned p=0;p<ready;++p)for(const auto & v:state_.slots[p])
            if(!v.valid||v.epoch!=state_.prefix_epoch||v.numeric!=NumericClass::REFERENCE)ready=p;
    }else for(auto n:state_.exact_prefix)ready=std::min(ready,n);
    unsigned keep=0;
    while(reuse&&keep<ready&&keep+1<prompt.size()&&committed_inputs_[keep]==prompt[keep])++keep;
    if(keep==state_.length)return keep;
    ++state_.prefix_epoch;++state_.commit_seq;
    state_.retained_prefix=keep;
    planes_.DropHost(keep,state_.length);
    for(unsigned p=0;p<state_.length;++p){
        if(p>=keep){
            if(export_)device_versions_[p]=0;
            committed_inputs_[p].reset();
            if(layout_.segmented())state_.modules[p]={};
            state_.slots[p]={};
        }
        for(auto & slot:state_.slots[p])slot.epoch=state_.prefix_epoch;
    }
    state_.length=keep;RecomputeFrontiers();
    published_.store(state_.commit_seq,std::memory_order_release);
    return keep;
}
void KvManager::InvalidatePrefix(unsigned from) {
    std::lock_guard<std::mutex> lock(mutex_); CheckWriter();
    if (from > state_.length) throw std::out_of_range("prefix mutation");
    ++state_.prefix_epoch; ++state_.commit_seq;
    state_.retained_prefix=0;
    planes_.DropHost(from,state_.length);
    if(export_)std::fill(device_versions_.begin()+from,device_versions_.end(),0);
    if(layout_.segmented())for(unsigned p=from;p<state_.length;++p)state_.modules[p]={};
    for (unsigned p = 0; p < state_.length; ++p) for (auto & s : state_.slots[p]) {
        s.epoch = state_.prefix_epoch;
        if (p >= from) { s.valid = false; s.version = state_.commit_seq; }
    }
    RecomputeFrontiers(); published_.store(state_.commit_seq,std::memory_order_release);
}
std::vector<uint16_t> KvManager::ReadSlice(unsigned p,unsigned q) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if(export_&&device_versions_.at(p)){
        CheckWriter();
        if(!q||q>kRounds||!state_.slots[p][q-1].valid)throw std::out_of_range("native KV coordinate");
        auto span=export_(p,p+1);
        if(!span.data||span.words!=size_t(kRounds)*planes_.words_per_token())throw std::runtime_error("native KV read unavailable");
        const auto * start=span.data.get()+size_t(q-1)*planes_.words_per_token();
        return {start,start+planes_.words_per_token()};
    }
    if(layout_.segmented()&&(p>=state_.length||!q||q>layout_.loops||!state_.slots[p][q-1].valid))
        throw std::out_of_range("nonresident module KV");
    return planes_.Read(p,q);
}
} // namespace heteroloop
