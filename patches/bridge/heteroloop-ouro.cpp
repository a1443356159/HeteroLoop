#include "models.h"

// Native full-R4 reference for the same GGUF architecture as engine/models/edge_ouro.cpp.
// Slicing and resuming remain in llama-heteroloop.cpp, outside the standard context graph.
void llama_model_hl_ouro::load_arch_hparams(llama_model_loader & ml) {
    uint32_t physical=0,rounds=0;
    ml.get_key("edge_ouro.physical_layers",physical);
    ml.get_key("edge_ouro.loop_count",rounds);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,hparams.f_norm_rms_eps);
    if(physical!=24||rounds!=4||hparams.n_layer()!=96||hparams.n_embd!=2048||
       hparams.n_head()!=16||hparams.n_head_kv()!=16||hparams.n_embd_head_k()!=128||hparams.n_ff()!=5632)
        throw std::runtime_error("HeteroLoop requires Ouro-1.4B 24x4, FP16 KV");
    type=LLM_TYPE_1_4B;
}
void llama_model_hl_ouro::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    tok_embd=create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,"weight"),{n_embd,n_vocab},0);
    output=create_tensor(tn(LLM_TENSOR_OUTPUT,"weight"),{n_embd,n_vocab},0);
    output_norm=create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,"weight"),{n_embd},0);
    create_tensor(tn(LLM_TENSOR_CLS,"weight"),{n_embd,1},TENSOR_NOT_REQUIRED);
    create_tensor(tn(LLM_TENSOR_CLS,"bias"),{1},TENSOR_NOT_REQUIRED);
    for(int i=0;i<24;++i) {
        auto & w=layers[i];
        w.attn_norm=create_tensor(tn(LLM_TENSOR_ATTN_NORM,"weight",i),{n_embd},0);
        w.attn_post_norm=create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM,"weight",i),{n_embd},0);
        w.ffn_norm=create_tensor(tn(LLM_TENSOR_FFN_NORM,"weight",i),{n_embd},0);
        w.ffn_post_norm=create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,"weight",i),{n_embd},0);
        create_tensor_qkv(w,i,n_embd,n_embd,n_embd_k_gqa,n_embd_v_gqa,0);
        w.wo=create_tensor(tn(LLM_TENSOR_ATTN_OUT,"weight",i),{n_embd,n_embd},0);
        w.ffn_up=create_tensor(tn(LLM_TENSOR_FFN_UP,"weight",i),{n_embd,n_ff},0);
        w.ffn_gate=create_tensor(tn(LLM_TENSOR_FFN_GATE,"weight",i),{n_embd,n_ff},0);
        w.ffn_down=create_tensor(tn(LLM_TENSOR_FFN_DOWN,"weight",i),{n_ff,n_embd},0);
    }
    for(int i=24;i<n_layer;++i)layers[i]=layers[i%24];
}
std::unique_ptr<llm_graph_context> llama_model_hl_ouro::build_arch_graph(const llm_graph_params & p) const {
    return std::make_unique<graph>(p);
}
llama_model_hl_ouro::graph::graph(const llm_graph_params & p):llm_graph_context(p) {
    auto * h=build_inp_embd(model.tok_embd);
    auto * positions=build_inp_pos();auto * attn=build_attn_inp_kv();auto * ids=build_inp_out_ids();
    const int64_t d=hparams.n_embd_head_k();
    for(int il=0;il<n_layer;++il) {
        const auto & w=model.layers[il];
        auto * x=build_norm(h,w.attn_norm,nullptr,LLM_NORM_RMS,il);
        auto [q,k,v]=build_qkv(w,x,d,n_head,n_head_kv,il);
        q=build_rope(q,positions,il);k=build_rope(k,positions,il);
        x=build_attn(attn,w.wo,nullptr,nullptr,q,k,v,nullptr,nullptr,nullptr,1.0f/sqrtf(float(d)),il);
        if(il==n_layer-1&&ids){x=ggml_get_rows(ctx0,x,ids);h=ggml_get_rows(ctx0,h,ids);}
        h=ggml_add(ctx0,h,build_norm(x,w.attn_post_norm,nullptr,LLM_NORM_RMS,il));
        x=build_norm(h,w.ffn_norm,nullptr,LLM_NORM_RMS,il);
        x=build_ffn(x,w.ffn_up,nullptr,nullptr,w.ffn_gate,nullptr,nullptr,w.ffn_down,
                    nullptr,nullptr,nullptr,LLM_FFN_SILU,LLM_FFN_PAR,il);
        h=ggml_add(ctx0,h,build_norm(x,w.ffn_post_norm,nullptr,LLM_NORM_RMS,il));
        if((il+1)%24==0)h=build_norm(h,model.output_norm,nullptr,LLM_NORM_RMS,il);
        cb(h,"l_out",il);
    }
    res->t_embd=h;res->t_logits=build_lora_mm(model.output,h);
}
