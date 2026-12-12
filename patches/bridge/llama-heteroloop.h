#pragma once
// Internal C++ extension for the inspected llama.cpp fork; no HTP/OpenCL kernel changes.
#include "llama.h"
#include "ggml-backend.h"
#include <array>
#include <cstdint>
#include <vector>
#include <string>
#include <functional>
#include <limits>
#include <memory>

struct llama_model;
struct llama_hl_plane {
    // [2048, capacity] FP16, untransposed, independent for each logical layer.
    ggml_tensor * k=nullptr;
    ggml_tensor * v=nullptr;
};
struct llama_hl_request {
    unsigned begin=0,batch=1,r_begin=0,r_end=4;
    bool skip_tok_embd=false,skip_lm_head=false,export_features=false;
    bool graph_cache_enabled=true;
    bool prefill=false;
    bool partial_prefill=false; // CUDA Strict: dense hidden rows, only the missing recurrent rounds
    bool native_prefill=false,device_append=false;
    std::function<bool(const ggml_tensor *,double &,double &)> device_confidence;
    // Row 0 runs R1/2. A contiguous causal group at previous_position
    // resumes R3/4 from its own H2 rows, independent of row 0.
    bool pair_previous_r2=false;
    // Only the paired CUDA path may opt in. Both modes retain causal masks.
    bool wide_joint=false,native_joint=false;
    bool cuda_recovery=false; // preserve single-query attention dispatch for FP16 cache recovery
    unsigned previous_position=0,previous_count=1;
    // Optional sorted gather/scatter coordinates for selected H2 checkpoints.
    std::vector<unsigned> previous_positions;
    unsigned previous_depth=4;
    bool preview_r3=false,partial_projection=false;
    // Optional CUDA host staging, [round][layer][K,V][round width][2048].
    // Caller owns storage through the synchronization below.
    uint16_t * transfer=nullptr;
    size_t transfer_words=0;
    bool token_continuation=false,current_round_features=false,export_attention_probe=true;
    // Admission before graph buffer allocation; cache totals remain within this envelope.
    size_t workspace_limit_bytes=0;
    std::vector<llama_token> tokens;
    // Normalized Ouro loop boundary, [batch,2048] float32 transfer representation.
    std::vector<float> hidden;
};
struct llama_hl_slice {
    unsigned position=0,round=1;
    // [24][K then V][2048], FP16; round numbers in [1,4].
    std::vector<uint16_t> data;
};
struct llama_hl_result {
    double graph_compute_ms=0,readback_ms=0;
    // CPU wall spans. confidence_ms is nested in features_ms.
    double setup_ms=0,input_ms=0,output_ms=0,features_ms=0,confidence_ms=0,kv_ms=0;
    bool graph_cache_hit=false,gpu_confidence=false;
    std::vector<float> hidden,logits;
    std::vector<float> preview_q,preview_k;
    std::vector<llama_hl_slice> slices;
    double entropy=std::numeric_limits<double>::quiet_NaN(),margin=std::numeric_limits<double>::quiet_NaN();
    double exit_gate_prob=std::numeric_limits<double>::quiet_NaN(),far_attention_mass=std::numeric_limits<double>::quiet_NaN();
    double hidden_delta=std::numeric_limits<double>::quiet_NaN();
};
struct llama_hl_geometry {
    unsigned physical_layers=24,loop_count=4,logical_layers=96;
    unsigned hidden_dim=2048,kv_heads=16,head_dim=128;
    uint64_t bytes_per_token_round=196608;
};
// Internal binding for the common Ouro graph builder. Does not own KV, allocate
// sequence slots or create a second llama_context.
struct llama_hl_graph_inputs {
    ggml_tensor * tokens=nullptr,*positions=nullptr,*rows=nullptr,*mask=nullptr,*logits=nullptr;
    ggml_cgraph * graph=nullptr;
    std::shared_ptr<void> lifetime;
};
llama_hl_graph_inputs llama_hl_build_prefill(const llama_model &,const std::array<llama_hl_plane,96> &,int,int);
// Explicit backend ownership includes model initialization in the caller's factory.
// Bind/unbind on the owner thread, after all fences before unbinding.
LLAMA_API bool llama_hl_bind_owner(ggml_backend_t);
LLAMA_API bool llama_hl_unbind_owner(ggml_backend_t);
LLAMA_API bool llama_hl_is_owner(ggml_backend_t);
LLAMA_API bool llama_hl_model_geometry(const llama_model &,llama_hl_geometry &);
// Includes every field that changes graph topology; deployment caches must also key model/layout/backend.
LLAMA_API std::string llama_hl_graph_key(const llama_hl_request &);
LLAMA_API void llama_hl_clear_cache(ggml_backend_t);
LLAMA_API size_t llama_hl_cache_size(ggml_backend_t);
LLAMA_API std::vector<ggml_backend_buffer_t> llama_hl_model_buffers(const llama_model &);
LLAMA_API size_t llama_hl_workspace_bytes(ggml_backend_t);
LLAMA_API std::vector<ggml_backend_buffer_t> llama_hl_workspace_buffers(ggml_backend_t);
// Caller owns graph admission, single submission thread, frozen inputs and private KV planes.
// Decode [0,d), d=1..4 gives the fused-1..4 static topology family.
// Recovery [r_begin,r_end) requires hidden and skips both embedding and LM head.
LLAMA_API ggml_status llama_hl_run(const llama_model &,ggml_backend_t,
    const std::array<llama_hl_plane,96> &,const llama_hl_request &,llama_hl_result &);
// Layer/round slice access: caller must fence before transfer and serialize authoritative writes.
LLAMA_API bool llama_hl_slice_io(const llama_hl_plane &,unsigned position,bool write,
    uint16_t * k,uint16_t * v);
LLAMA_API bool llama_hl_materialize(const llama_hl_plane & source,
    const llama_hl_plane & target,unsigned begin,unsigned end);
