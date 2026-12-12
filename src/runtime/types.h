#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <limits>
#include "runtime/policy.h"
#include "runtime/model_layout.h"

namespace heteroloop {
constexpr uint64_t MiB = 1024ULL * 1024;
enum class AgentStage { PLANNING, TOOL_CALL, TOOL_WAIT, RESULT_REASONING, FINAL_RESPONSE };
enum class QoS { GREEN, YELLOW, RED, URGENT };
enum class ApproxQualityClass { EXACT_PREFIX, BOUNDED_WINDOW, REUSE_APPROX };
enum class NumericClass { REFERENCE, CROSS_BACKEND_FP16, HTP_REFERENCE=REFERENCE };
// The canonical numerical implementation for this KV session. REFERENCE alone
// never claims equivalence between Hexagon and CUDA.
enum class ReferenceDomain { HEXAGON, CUDA };
// Compact is the original 1+1..3 graph. Wide modes require an explicit CUDA
// joint ticket. Native preserves causal completeness, not scalar bit identity.
enum class JointProjection { Compact, Grouped, Native };
inline const char * JointName(JointProjection p){
    switch(p){
        case JointProjection::Compact:return "compact";
        case JointProjection::Grouped:return "grouped";
        case JointProjection::Native:return "native";
    }
    throw std::invalid_argument("invalid joint projection");
}
inline constexpr unsigned kMaxWideRepairs=31;
inline const char * ReferenceDomainName(ReferenceDomain d){return d==ReferenceDomain::CUDA?"cuda":"hexagon";}
enum class ReadMode { STRICT_RECOVERY, BOUNDED_APPROX, BEST_AVAILABLE, SELECTED_HISTORY };
enum class BackendStatus { OK, SYNC_FAIL, TIMEOUT, STALE_GENERATION, CANCELLED, UNAVAILABLE, BACKPRESSURE, INVALID };
struct SpanKVVersion {
    unsigned token_begin = 0, token_end = 0;
    unsigned completed_depth = 0, target_depth = 4;
    bool exact_dependency = false;
    ApproxQualityClass quality_class = ApproxQualityClass::REUSE_APPROX;
    uint64_t prefix_epoch = 1, commit_seq = 0;
};
struct Features {
    unsigned observed_position = 0, computed_depth = 1;
    double logits_entropy = 0.2, top1_top2_margin = 0.8, exit_gate_prob = 0.99, far_attention_mass = 0.0;
    bool valid = false, calibrated_low_risk = false, protected_slot = false;
    double hidden_delta=std::numeric_limits<double>::quiet_NaN();
    bool current_round_observed=false;
};
struct Slot {
    bool valid = false, computed = false, exact_dependency = false;
    unsigned materialized_from = 0;
    NumericClass numeric = NumericClass::REFERENCE;
    ApproxQualityClass quality = ApproxQualityClass::REUSE_APPROX;
    uint64_t version = 0, epoch = 1;
    // Inherited approximation must not become exact just because the token ages.
    unsigned oldest_approx = kContextLimit, max_round_gap = 0;
};
struct Snapshot {
    unsigned length = 0;
    uint64_t prefix_epoch = 1, commit_seq = 0;
    std::vector<std::array<Slot, kRounds>> slots;
    std::array<unsigned, kRounds> exact_prefix{};
    ReferenceDomain reference_domain=ReferenceDomain::HEXAGON;
    ModelLayout layout;
    std::vector<ModuleVersion> modules;
    unsigned full_output_prefix=0;
    std::shared_ptr<const int> owner; // unique to the KV manager, never a physical address key
    // Exact rows retained by RetainPrompt from the immediately preceding epoch.
    // Any other epoch transition breaks this link.
    unsigned retained_prefix=0;
};
struct ReadStamp { unsigned position = 0, round = 1; uint64_t version = 0; };
struct KVSlice {
    unsigned position = 0, round = 1;
    std::vector<uint16_t> data;
};
class KvTransaction;
// Owner-only, fenced export of consecutive complete FP16 positions, in
// [round][layer][K,V][position][width/2] order. Storage has no sequence state.
struct NativeKvSpan {std::shared_ptr<const uint16_t> data;size_t words=0;};
using NativeKvExport=std::function<NativeKvSpan(unsigned,unsigned)>;
// Fill the unpublished tail's deeper planes from its last computed round.
// Owner-only. A successful return certifies that every write is fenced.
using NativeKvTail=std::function<bool(unsigned position,unsigned depth)>;
struct ModuleInputs;
struct GraphRequest {
    uint64_t id = 0, revision = 1, device_generation = 1;
    unsigned begin = 0, end = 1, r_begin = 0, r_end = 4;
    bool recovery = false, skip_tok_embd = false, skip_lm_head = false, export_hidden = true, export_features = false;
    bool idle_evidence = false, allow_b8 = false;
    bool graph_cache_enabled = true;
    bool token_continuation=false,current_round_features=false,export_attention_probe=true;
    bool preview_r3=false;
    bool fixed_token_replay=false; // Recompute the same committed input after a lost checkpoint.
    bool prefill=false; // Full-depth, contiguous, known inputs. Only the last position produces logits.
    bool partial_prefill=false; // Strict CUDA recovery from a contiguous matrix of FP32 checkpoints.
    JointProjection joint_projection=JointProjection::Compact; // historical ticket only
    // Sorted physical positions in [begin,end). Unselected gaps remain inputs.
    std::vector<unsigned> selected;
    unsigned row_count() const {return selected.empty()?end-begin:unsigned(selected.size());}
    bool device_append=false; // issued only by KvManager for a new fenced device tail
    std::string transport_policy = "asymmetric";
    size_t dmabuf_threshold_bytes = 2*1024*1024;
    std::vector<int32_t> tokens;
    std::vector<float> hidden;
    Snapshot snapshot;
    std::vector<ReadStamp> read_set, target_set;
    // Optional immutable physical payload, captured under the KV store lock.
    // Shared across request/result copies; never reads a later commit's prefix.
    std::shared_ptr<const std::vector<KVSlice>> snapshot_slices;
    // Agent sessions can pin individual immutable rows across many graphs.
    using FrozenRows=std::vector<std::shared_ptr<const KVSlice>>;
    std::shared_ptr<const FrozenRows> snapshot_rows;
    size_t SnapshotSize() const {
        return snapshot_rows?snapshot_rows->size():(snapshot_slices?snapshot_slices->size():0);
    }
    const KVSlice & SnapshotAt(size_t i) const {
        if(i>=SnapshotSize()||(snapshot_rows&&!snapshot_rows->at(i)))throw std::out_of_range("device-resident KV row");
        return snapshot_rows?*snapshot_rows->at(i):snapshot_slices->at(i);
    }
    std::shared_ptr<void> snapshot_reservation;
    // Opaque, manager-issued, single-publication ticket shared by request/result copies.
    std::shared_ptr<KvTransaction> kv_transaction;
    std::shared_ptr<const ModuleInputs> modules;
};
inline void ConfigureGraph(GraphRequest & r,const PolicyConfig & p) {
    r.graph_cache_enabled=p.graph_cache_enabled;r.transport_policy=p.transport_policy;r.dmabuf_threshold_bytes=p.dmabuf_threshold_bytes;
}
// Per-output accounting across all unpublished depth continuations.
// Backend setup/input/compute/output/features/KV are disjoint. Confidence
// is part of features, never a second charge against wall time.
struct DecodeTimings {
    double setup=0,inputs=0,outputs=0,features=0,confidence=0,kv=0;
    double decision=0,sampling=0,materialize=0,reconcile=0;
    unsigned graphs=0,misses=0,kv_bytes=0,gpu_confidence=0;uint64_t import_bytes=0;
    void Add(const DecodeTimings & x){
        setup+=x.setup;inputs+=x.inputs;outputs+=x.outputs;features+=x.features;
        confidence+=x.confidence;kv+=x.kv;decision+=x.decision;sampling+=x.sampling;
        reconcile+=x.reconcile;materialize+=x.materialize;graphs+=x.graphs;misses+=x.misses;kv_bytes+=x.kv_bytes;import_bytes+=x.import_bytes;
        gpu_confidence+=x.gpu_confidence;
    }
};
struct StagedResult {
    // Declared before payloads so its charge is released after their destruction.
    std::shared_ptr<void> host_reservation;
    BackendStatus status = BackendStatus::OK;
    GraphRequest request;
    NumericClass numeric = NumericClass::REFERENCE;
    bool exact_dependency = false, staging_visible = false;
    double elapsed_ms = 0;
    double admission_wait_ms=0,admission_probe_ms=0,backend_wall_ms=0,graph_compute_ms=0,queue_wait_ms=0;
    double import_ms=0,readback_ms=0,workspace_ms=0,prepare_ms=0,publish_ms=0;
    DecodeTimings decode;
    std::vector<KVSlice> slices;
    std::shared_ptr<const uint16_t> packed_prefill;
    size_t packed_words=0;
    bool device_published=false;
    std::vector<uint16_t> input_kv,output_kv;
    std::vector<float> hidden, logits;
    std::vector<float> preview_q,preview_k;
    Features features;
    ReferenceDomain reference_domain=ReferenceDomain::HEXAGON;
};
// With this Q4_0 CUDA backend the MMVQ reduction changes above four
// columns. Reserve one for the foreground. Standalone B4 remains valid.
inline constexpr unsigned kMaxJointRepairs=3;
inline unsigned JointLimit(JointProjection mode,unsigned gpu_cap){
    // Explicit wide CUDA primary graphs have their own row budget. Preserve
    // small legacy caps and never grant wide batches to secondary workers.
    return mode==JointProjection::Compact?std::min(kMaxJointRepairs,gpu_cap):
           gpu_cap<4?gpu_cap:kMaxWideRepairs;
}
inline void validate_graph(const GraphRequest & r, bool gpu = false,bool joint_history=false) {
    if(r.modules)throw std::invalid_argument("segmented graph requires recurrent adapter");
    if(r.fixed_token_replay&&(r.recovery||r.token_continuation||r.r_begin))
        throw std::invalid_argument("invalid fixed token replay");
    const unsigned b = r.end - r.begin;
    if(!r.selected.empty()){
        if(r.joint_projection!=JointProjection::Native||r.selected.front()!=r.begin||
           r.selected.back()>=kContextLimit||r.selected.back()+1!=r.end||
           std::adjacent_find(r.selected.begin(),r.selected.end(),std::greater_equal<unsigned>())!=r.selected.end())
            throw std::invalid_argument("invalid selected KV positions");
    }
    if(r.joint_projection!=JointProjection::Compact){
        if(!joint_history||gpu||r.snapshot.reference_domain!=ReferenceDomain::CUDA||
           (r.joint_projection!=JointProjection::Grouped&&r.joint_projection!=JointProjection::Native)||
           r.end<=r.begin||r.end>kContextLimit||r.row_count()>kMaxWideRepairs||!r.recovery||r.r_begin!=2||
           (r.r_end!=4&&(r.selected.empty()||r.r_end!=3))||
           r.partial_prefill||r.prefill||r.device_append||r.allow_b8||r.token_continuation||r.preview_r3||
           !r.skip_tok_embd||!r.skip_lm_head||r.export_features||r.current_round_features||
           !r.tokens.empty()||r.hidden.size()!=size_t(r.row_count())*r.snapshot.layout.hidden)
            throw std::invalid_argument("invalid CUDA joint history");
        return;
    }
    if(r.partial_prefill){
        if(gpu||joint_history||r.snapshot.reference_domain!=ReferenceDomain::CUDA||
           b<2||b>32||r.end>kContextLimit||!r.r_begin||r.r_begin>=r.r_end||r.r_end>kRounds||
           !r.recovery||r.prefill||r.device_append||r.allow_b8||r.token_continuation||r.preview_r3||
           !r.skip_tok_embd||!r.skip_lm_head||!r.export_hidden||r.export_features||r.current_round_features||
           !r.tokens.empty()||r.hidden.empty()||r.hidden.size()%b)
            throw std::invalid_argument("invalid partial-loop prefill");
        return;
    }
    if(r.preview_r3&&(b!=1||r.r_begin||r.r_end!=2||r.prefill||r.fixed_token_replay||r.recovery||r.token_continuation))
        throw std::invalid_argument("R3 preview requires a new R2 decode");
    if(r.prefill){
        const unsigned limit=r.snapshot.reference_domain==ReferenceDomain::CUDA?128:4;
        if(!b||b>limit||r.end>kContextLimit||r.r_begin||r.r_end!=kRounds||r.recovery||r.token_continuation||
           r.fixed_token_replay||r.export_features||r.current_round_features||r.skip_tok_embd||r.skip_lm_head||
           !r.hidden.empty()||r.tokens.size()!=b||(limit==4&&b==3))
            throw std::invalid_argument("invalid full prefill");
        return;
    }
    if (r.end <= r.begin || r.end > kContextLimit || r.r_begin >= r.r_end || r.r_end > 4 ||
        (b != 1 && b != 2 && b != 4 && !(b == 8 && gpu && r.allow_b8 && r.idle_evidence)&&
         !(b==3&&joint_history&&r.recovery&&r.r_begin==2&&r.r_end==4)))
        throw std::invalid_argument("invalid graph shape");
    if(r.token_continuation){
        if(r.recovery||b!=1||!r.r_begin||!r.skip_tok_embd||r.skip_lm_head||r.hidden.empty()||r.tokens.size()!=1||!r.current_round_features)
            throw std::invalid_argument("token continuation resumes FP32 hidden and retains output head");
    } else if (r.recovery) {
        if (!r.skip_tok_embd || !r.skip_lm_head || r.hidden.empty() || r.r_begin == 0 || r.export_features)
            throw std::invalid_argument("recovery must resume a loop boundary and skip embedding/head");
    } else if (r.r_begin != 0 || r.tokens.size() != b || r.skip_tok_embd || r.skip_lm_head) {
        throw std::invalid_argument("decode requires token inputs and an output head");
    }
}
inline bool closed_slot(const Slot & s) {
    return s.valid && s.computed && s.exact_dependency && s.quality == ApproxQualityClass::EXACT_PREFIX;
}
inline bool strict_slot(const Slot & s) {
    return closed_slot(s)&&s.numeric==NumericClass::REFERENCE;
}
} // namespace heteroloop
