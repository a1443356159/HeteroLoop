#include "runtime/kv_store.h"
#include <algorithm>
#include <set>

namespace heteroloop {
ContiguousKVPlaneManager::ContiguousKVPlaneManager(unsigned capacity, unsigned width) : capacity_(capacity), width_(width) {
    if (!capacity || capacity > kContextLimit || !width || width > 4096) throw std::invalid_argument("KV capacity/width");
    for (auto & p : planes_) p.resize(size_t(capacity) * width);
}
void ContiguousKVPlaneManager::Write(const KVSlice & s) {
    if (s.position >= capacity_ || !s.round || s.round > 4 || s.data.size() != words_per_token())
        throw std::invalid_argument("KV slice layout");
    for (unsigned l = 0; l < kPhysicalLayers; ++l)
        std::copy_n(s.data.begin() + l * width_, width_, planes_[(s.round - 1) * kPhysicalLayers + l].begin() + s.position * width_);
}
std::vector<uint16_t> ContiguousKVPlaneManager::Read(unsigned p, unsigned r) const {
    if (p >= capacity_ || !r || r > 4) throw std::out_of_range("KV coordinate");
    std::vector<uint16_t> result(words_per_token());
    for (unsigned l = 0; l < kPhysicalLayers; ++l)
        std::copy_n(planes_[(r - 1) * kPhysicalLayers + l].begin() + p * width_, width_, result.begin() + l * width_);
    return result;
}
void ContiguousKVPlaneManager::Materialize(unsigned p, unsigned s, unsigned t) { Write({p, t, Read(p, s)}); }
uint64_t ContiguousKVPlaneManager::bytes() const { return uint64_t(capacity_) * width_ * kPhysicalLayers * kRounds * sizeof(uint16_t); }
KvStore::KvStore(unsigned c, unsigned w,std::shared_ptr<PhysicalMemoryLedger> ledger) : planes_(c, w),capture_ledger_(std::move(ledger)) { state_.slots.resize(c); }
void KvStore::BindWriter(std::thread::id id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (writer_ != std::thread::id{} && writer_ != id) throw std::logic_error("KV writer already bound");
    writer_ = id;
}
void KvStore::CheckWriter() const {
    if (writer_ == std::thread::id{} || writer_ != std::this_thread::get_id()) throw std::logic_error("KV write outside HTP owner");
}
Snapshot KvStore::AcquireSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}
SpanKVVersion KvStore::SpanVersion(unsigned b,unsigned e,unsigned target) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if(b>=e||e>state_.length||!target||target>4)throw std::invalid_argument("span version range");
    SpanKVVersion v{b,e,4,target,true,ApproxQualityClass::EXACT_PREFIX,state_.prefix_epoch,state_.commit_seq};
    for(unsigned p=b;p<e;++p){unsigned completed=0;for(unsigned q=0;q<4;++q){const auto & s=state_.slots[p][q];if(!s.valid||!s.computed)break;++completed;v.exact_dependency=v.exact_dependency&&strict_slot(s);v.quality_class=std::max(v.quality_class,s.quality);}v.completed_depth=std::min(v.completed_depth,completed);}
    if(v.completed_depth<target){v.exact_dependency=false;v.quality_class=ApproxQualityClass::REUSE_APPROX;}
    v.target_depth=std::max(v.target_depth,v.completed_depth);return v;
}
GraphRequest KvStore::Freeze(GraphRequest r) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (r.end > state_.slots.size() || r.begin >= r.end) throw std::invalid_argument("freeze range");
    r.snapshot = state_;
    r.read_set.clear(); r.target_set.clear();
    // Conservative read set: all rounds in the causal prefix plus the resume boundary.
    for (unsigned p = 0; p < r.begin; ++p)
        for (unsigned q = 1; q <= r.r_end; ++q) r.read_set.push_back({p, q, state_.slots[p][q-1].version});
    for (unsigned p = r.begin; p < r.end; ++p) {
        if (r.recovery) r.read_set.push_back({p, r.r_begin, state_.slots[p][r.r_begin-1].version});
        for (unsigned q = r.r_begin + 1; q <= r.r_end; ++q) r.target_set.push_back({p, q, state_.slots[p][q-1].version});
    }
    if(capture_ledger_&&!r.read_set.empty()) {
        const auto bytes=uint64_t(r.read_set.size())*planes_.words_per_token()*sizeof(uint16_t);
        static std::atomic<uint64_t> capture_id{0};
        auto lease=capture_ledger_->Reserve("snapshot."+std::to_string(++capture_id),bytes);
        if(!lease)throw std::runtime_error("RESOURCE_EXHAUSTED: immutable snapshot");
        const auto ledger=capture_ledger_;
        auto charge=std::shared_ptr<void>(new MemoryLease(*lease),[ledger](void * p){auto * l=static_cast<MemoryLease *>(p);ledger->Release(*l,true);delete l;});
        struct CapturedPayload {std::shared_ptr<void> charge;std::vector<KVSlice> slices;};
        auto payload=std::make_shared<CapturedPayload>();payload->charge=std::move(charge);payload->slices.reserve(r.read_set.size());
        for(const auto & stamp:r.read_set)payload->slices.push_back({stamp.position,stamp.round,planes_.Read(stamp.position,stamp.round)});
        r.snapshot_slices=std::shared_ptr<const std::vector<KVSlice>>(payload,&payload->slices);
        r.snapshot_reservation=std::move(payload);
    }
    return r;
}
CommitStatus KvStore::CommitRecovery(const StagedResult & result, uint64_t generation) {
    std::lock_guard<std::mutex> lock(mutex_); CheckWriter();
    const auto & r = result.request;
    if (r.device_generation != generation) return CommitStatus::StaleGeneration;
    if (result.status == BackendStatus::CANCELLED) return CommitStatus::Cancelled;
    if (result.status != BackendStatus::OK || !result.staging_visible || r.snapshot.prefix_epoch != state_.prefix_epoch)
        return CommitStatus::Conflict;
    if (r.begin >= r.end || r.end > state_.slots.size() || r.r_begin >= r.r_end || r.r_end > 4) return CommitStatus::Invalid;
    auto matches = [&](const ReadStamp & s) {
        return s.position < state_.slots.size() && s.round >= 1 && s.round <= 4 && state_.slots[s.position][s.round-1].version == s.version;
    };
    for (const auto & s : r.read_set) if (!matches(s)) return CommitStatus::Conflict;
    for (const auto & s : r.target_set) if (!matches(s)) return CommitStatus::Conflict;
    // An old global seq is legal after an unrelated append, but every actual dependency/target must match.
    if (r.snapshot.commit_seq > state_.commit_seq || r.target_set.size() != (r.end-r.begin)*(r.r_end-r.r_begin)) return CommitStatus::Conflict;
    std::set<std::pair<unsigned,unsigned>> targets,reads;
    for(const auto & s:r.target_set) {
        if(s.position<r.begin||s.position>=r.end||s.round<=r.r_begin||s.round>r.r_end||!targets.emplace(s.position,s.round).second)return CommitStatus::Invalid;
    }
    for(const auto & s:r.read_set)if(!reads.emplace(s.position,s.round).second)return CommitStatus::Invalid;
    for(unsigned p=0;p<r.begin;++p)for(unsigned q=1;q<=r.r_end;++q)if(!reads.count({p,q}))return CommitStatus::Invalid;
    if(r.recovery)for(unsigned p=r.begin;p<r.end;++p)if(!reads.count({p,r.r_begin}))return CommitStatus::Invalid;
    if (result.slices.size() != r.target_set.size()) return CommitStatus::Invalid;
    std::set<std::pair<unsigned,unsigned>> coords;
    for (const auto & s : result.slices) {
        if (s.position < r.begin || s.position >= r.end || s.round <= r.r_begin || s.round > r.r_end ||
            s.data.size() != planes_.words_per_token() || !coords.emplace(s.position,s.round).second) return CommitStatus::Invalid;
    }
    // Derive closure from authoritative provenance, never trust a backend's 'exact' flag.
    bool closure = true;
    NumericClass numeric=result.numeric;
    unsigned oldest = kContextLimit, gap = 0;
    for (const auto & stamp : r.read_set) {
        const auto & s = state_.slots[stamp.position][stamp.round-1];
        // Causal completeness and numeric ancestry are separate contracts. In particular,
        // a closed GPU prefix stays causally closed without becoming native HTP state.
        if(s.numeric==NumericClass::CROSS_BACKEND_FP16)numeric=NumericClass::CROSS_BACKEND_FP16;
        if (!closed_slot(s)) {
            closure = false; oldest = std::min(oldest, std::min(stamp.position, s.oldest_approx));
            gap = std::max(gap, std::max(s.max_round_gap, stamp.round-s.materialized_from));
        }
    }
    const uint64_t seq = state_.commit_seq + 1;
    // Shadow payload has already been validated in full; host copies cannot partially fail.
    for (const auto & s : result.slices) planes_.Write(s);
    // Upgrading a source invalidates conservative dependent suffixes, including materialized copies.
    for (unsigned p = r.begin; p < state_.length; ++p) {
        for (unsigned q = 1; q <= 4; ++q) {
            auto & slot = state_.slots[p][q-1];
            if (q > r.r_begin && (p >= r.end || q > r.r_end)) { slot.valid = false; slot.version = seq; }
        }
    }
    for (const auto & s : result.slices) {
        auto & slot = state_.slots[s.position][s.round-1];
        slot = {true, true, closure, s.round, numeric,
                closure ? ApproxQualityClass::EXACT_PREFIX : ApproxQualityClass::BOUNDED_WINDOW,
                seq, state_.prefix_epoch, oldest, gap};
    }
    state_.length = std::max(state_.length, r.end);
    state_.commit_seq = seq; RecomputeFrontiers();
    published_.store(seq, std::memory_order_release);
    return CommitStatus::Committed;
}
void KvStore::RecomputeFrontiers() {
    state_.exact_prefix.fill(0);
    for (unsigned q = 0; q < 4; ++q)
        while (state_.exact_prefix[q] < state_.length && strict_slot(state_.slots[state_.exact_prefix[q]][q])) ++state_.exact_prefix[q];
}
bool KvStore::Materialize(unsigned b, unsigned e, unsigned target) {
    std::lock_guard<std::mutex> lock(mutex_); CheckWriter();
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
        planes_.Materialize(p, source, target);
        dst = state_.slots[p][source-1]; dst.computed = false; dst.exact_dependency = false;
        dst.materialized_from = source; dst.quality = ApproxQualityClass::REUSE_APPROX;
        dst.version = seq; dst.oldest_approx = std::min(p, dst.oldest_approx); dst.max_round_gap = target-source;
    }
    RecomputeFrontiers(); published_.store(seq,std::memory_order_release); return true;
}
void KvStore::InvalidatePrefix(unsigned from) {
    std::lock_guard<std::mutex> lock(mutex_); CheckWriter();
    if (from > state_.length) throw std::out_of_range("prefix mutation");
    ++state_.prefix_epoch; ++state_.commit_seq;
    for (unsigned p = 0; p < state_.length; ++p) for (auto & s : state_.slots[p]) {
        s.epoch = state_.prefix_epoch;
        if (p >= from) { s.valid = false; s.version = state_.commit_seq; }
    }
    RecomputeFrontiers(); published_.store(state_.commit_seq,std::memory_order_release);
}
std::vector<uint16_t> KvStore::ReadSlice(unsigned p,unsigned q) const {
    std::lock_guard<std::mutex> lock(mutex_); return planes_.Read(p,q);
}
} // namespace heteroloop
