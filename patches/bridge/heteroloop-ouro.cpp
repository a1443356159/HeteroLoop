#include "models.h"
#include "llama-heteroloop.h"
#include "llama-adapter.h"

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
namespace {
// Both native llama_context and the single-sequence HeteroLoop owner use this
// full graph. Only input binding, KV addressing and output selection differ.
void build_ouro(llm_graph_context & g,llama_hl_graph_inputs * in=nullptr,
                const std::array<llama_hl_plane,96> * planes=nullptr) {
    auto * c=g.ctx0;
    const auto & model=g.model;
    auto * h=in?ggml_get_rows(c,model.tok_embd,in->tokens):g.build_inp_embd(model.tok_embd);
    auto * positions=in?in->positions:g.build_inp_pos();
    auto * attn=in?nullptr:g.build_attn_inp_kv();
    auto * ids=in?nullptr:g.build_inp_out_ids();
    const int64_t d=g.hparams.n_embd_head_k();
    const float scale=1.0f/sqrtf(float(d));
    for(int il=0;il<g.n_layer;++il) {
        const auto & w=model.layers[il];
        auto * x=g.build_norm(h,w.attn_norm,nullptr,LLM_NORM_RMS,il);
        auto [q,k,v]=g.build_qkv(w,x,d,g.n_head,g.n_head_kv,il);
        q=g.build_rope(q,positions,il);k=g.build_rope(k,positions,il);
        if(in){
            const auto & kv=planes->at(il);
            auto store=[&](ggml_tensor * dst,ggml_tensor * src){
                auto * update=ggml_set_rows(c,dst,ggml_reshape_2d(c,src,g.n_embd,g.n_tokens),in->rows);
                return ggml_view_3d(c,update,d,g.n_head_kv,in->mask->ne[0],
                    ggml_row_size(dst->type,d),dst->nb[1],0);
            };
            auto * keys=store(kv.k,k);
            auto * values=store(kv.v,v);
            x=g.build_attn_mha(q,keys,values,nullptr,in->mask,nullptr,nullptr,nullptr,0,scale,il);
            x=g.build_lora_mm(w.wo,x);
        }else{
            x=g.build_attn(attn,w.wo,nullptr,nullptr,q,k,v,nullptr,nullptr,nullptr,scale,il);
        }
        if(il==g.n_layer-1){
            if(in){
                auto last=[&](ggml_tensor * t){
                    return ggml_view_2d(c,t,g.n_embd,1,t->nb[1],size_t(g.n_tokens-1)*t->nb[1]);
                };
                x=last(x);h=last(h);
            }else if(ids){x=ggml_get_rows(c,x,ids);h=ggml_get_rows(c,h,ids);}
        }
        h=ggml_add(c,h,g.build_norm(x,w.attn_post_norm,nullptr,LLM_NORM_RMS,il));
        x=g.build_norm(h,w.ffn_norm,nullptr,LLM_NORM_RMS,il);
        x=g.build_ffn(x,w.ffn_up,nullptr,nullptr,w.ffn_gate,nullptr,nullptr,w.ffn_down,
                    nullptr,nullptr,nullptr,LLM_FFN_SILU,LLM_FFN_PAR,il);
        h=ggml_add(c,h,g.build_norm(x,w.ffn_post_norm,nullptr,LLM_NORM_RMS,il));
        if((il+1)%24==0)h=g.build_norm(h,model.output_norm,nullptr,LLM_NORM_RMS,il);
        g.cb(h,"l_out",il);
    }
    g.res->t_embd=h;g.res->t_logits=g.build_lora_mm(model.output,h);
}
}
llama_model_hl_ouro::graph::graph(const llm_graph_params & p):llm_graph_context(p) {
    build_ouro(*this);
}

llama_hl_graph_inputs llama_hl_build_prefill(const llama_model & model,const std::array<llama_hl_plane,96> & planes,
                                            int n,int padded) {
    static const llama_adapter_loras empty_loras;
    auto res=std::make_shared<llm_graph_result>(16384);
    llm_graph_params p{};
    p.model=&model;p.hparams=model.hparams;p.n_outputs=1;p.res=res.get();
    p.prec_policy=&model.prec_policy;p.loras=&empty_loras;
    p.ubatch.n_tokens=n;p.ubatch.n_seq_tokens=n;p.ubatch.n_seqs=1;
    auto & cp=p.cparams;
    cp.flash_attn=true;cp.causal_attn=true;cp.offload_kqv=true;
    cp.n_ctx=planes[0].k->ne[1];cp.n_ctx_orig_yarn=p.hparams.n_ctx_train;
    cp.rope_freq_base=p.hparams.rope_freq_base_train;cp.rope_freq_scale=p.hparams.rope_freq_scale_train;
    cp.yarn_ext_factor=0;cp.yarn_attn_factor=1;cp.yarn_beta_fast=32;cp.yarn_beta_slow=1;
    llm_graph_context g(p);
    llama_hl_graph_inputs in;
    auto input=[&](ggml_type type,int x,int y=1){
        auto * t=ggml_new_tensor_2d(g.ctx0,type,x,y);ggml_set_input(t);return t;
    };
    in.tokens=input(GGML_TYPE_I32,n);in.positions=input(GGML_TYPE_I32,n);
    in.rows=input(GGML_TYPE_I64,n);in.mask=input(GGML_TYPE_F16,padded,n);
    build_ouro(g,&in,&planes);
    in.logits=res->get_logits();in.graph=res->get_gf();
    ggml_set_output(in.logits);ggml_build_forward_expand(in.graph,in.logits);
    in.lifetime=std::move(res);
    return in;
}
