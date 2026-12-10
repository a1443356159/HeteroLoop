#include "llama-heteroloop.h"
#include "llama-model.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <map>
#include <mutex>
#include <sstream>

namespace {
constexpr int D=2048,H=16,HD=128,L=24,R=4;
using T=ggml_tensor;
std::mutex owner_mutex;
std::map<ggml_backend_t,std::thread::id> owners;
using Context=std::unique_ptr<ggml_context,decltype(&ggml_free)>;
using Buffer=std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)>;
bool plane_ok(const llama_hl_plane & p,unsigned end) {
    return p.k&&p.v&&p.k->type==GGML_TYPE_F16&&p.v->type==GGML_TYPE_F16&&
        ggml_is_contiguous(p.k)&&ggml_is_contiguous(p.v)&&
        p.k->ne[0]==D&&p.v->ne[0]==D&&p.k->ne[1]>=end&&p.v->ne[1]>=end;
}
T * norm(ggml_context * c,T * h,T * w,float eps) {
    return ggml_mul(c,ggml_rms_norm(c,h,eps),w);
}
struct Upload {T * tensor;std::vector<uint8_t> data;};
struct Graph {
    Context ctx{nullptr,ggml_free};
    Buffer buffer{nullptr,ggml_backend_buffer_free};
    ggml_cgraph * graph=nullptr;
    std::vector<Upload> uploads;
    Graph() {
        const size_t nodes=16384;
        ctx.reset(ggml_init({ggml_tensor_overhead()*nodes+ggml_graph_overhead_custom(nodes,false),nullptr,true}));
        if(!ctx)throw std::bad_alloc();
        graph=ggml_new_graph_custom(ctx.get(),nodes,false);
    }
    T * input(ggml_type type,int64_t x,int64_t y,const void * data,size_t bytes) {
        auto * t=ggml_new_tensor_2d(ctx.get(),type,x,y);
        ggml_set_input(t);
        Upload u{t,std::vector<uint8_t>(bytes)};
        std::memcpy(u.data.data(),data,bytes);uploads.push_back(std::move(u));return t;
    }
    void output(T * t) {ggml_set_output(t);ggml_build_forward_expand(graph,t);}
    ggml_status compute(ggml_backend_t backend) {
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(),backend));
        if(!buffer)return GGML_STATUS_ALLOC_FAILED;
        for(const auto & u:uploads)ggml_backend_tensor_set(u.tensor,u.data.data(),0,u.data.size());
        const auto status=ggml_backend_graph_compute(backend,graph);
        ggml_backend_synchronize(backend);return status;
    }
};
void features(const std::vector<float> & logits,llama_hl_result & out) {
    if(logits.empty())return;
    const double maximum=*std::max_element(logits.begin(),logits.end());
    double sum=0,weighted=0,first=-INFINITY,second=-INFINITY;
    for(double z:logits) {
        const double e=std::exp(z-maximum);sum+=e;weighted+=e*(z-maximum);
        if(z>first){second=first;first=z;}else if(z>second)second=z;
    }
    out.entropy=std::log(sum)-weighted/sum;out.margin=first-second;
}
// Optional R1 L0 mass probe. It is deliberately sampled, never in the default decode path.
double far_mass(T * qt,T * kt,unsigned begin,unsigned batch) {
    const unsigned extent=begin+batch;
    std::vector<float> q(size_t(D)*batch);
    std::vector<ggml_fp16_t> k(size_t(D)*extent);
    ggml_backend_tensor_get(qt,q.data(),0,q.size()*sizeof(float));
    ggml_backend_tensor_get(kt,k.data(),0,k.size()*sizeof(ggml_fp16_t));
    double total=0;
    for(unsigned b=0;b<batch;++b)for(int head=0;head<H;++head) {
        std::vector<double> scores(begin+b+1);double peak=-INFINITY;
        for(unsigned p=0;p<scores.size();++p) {
            double dot=0;
            for(int d=0;d<HD;++d)dot+=q[size_t(b)*D+head*HD+d]*ggml_fp16_to_fp32(k[size_t(p)*D+head*HD+d]);
            scores[p]=dot/std::sqrt(double(HD));peak=std::max(peak,scores[p]);
        }
        double all=0,far=0;
        for(unsigned p=0;p<scores.size();++p){const double e=std::exp(scores[p]-peak);all+=e;if(p+128<=begin+b)far+=e;}
        total+=far/all;
    }
    return total/(batch*H);
}
} // namespace

bool llama_hl_bind_owner(ggml_backend_t backend) {
    if(!backend)return false;
    std::lock_guard<std::mutex> lock(owner_mutex);
    auto it=owners.find(backend);
    if(it!=owners.end())return it->second==std::this_thread::get_id();
    owners.emplace(backend,std::this_thread::get_id());
    return true;
}
bool llama_hl_is_owner(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(owner_mutex);
    const auto it=owners.find(backend);
    return it!=owners.end()&&it->second==std::this_thread::get_id();
}
bool llama_hl_unbind_owner(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(owner_mutex);
    const auto it=owners.find(backend);
    if(it==owners.end()||it->second!=std::this_thread::get_id())return false;
    ggml_backend_synchronize(backend);
    owners.erase(it);
    return true;
}
bool llama_hl_model_geometry(const llama_model & model,llama_hl_geometry & out) {
    const auto & hp=model.hparams;
    if(hp.n_layer()!=96||hp.n_embd!=D||hp.n_head()!=H||hp.n_head_kv()!=H||
       hp.n_embd_head_k()!=HD||hp.n_embd_head_v()!=HD)return false;
    if(model.layers.size()<96)return false;
    for(int layer=0;layer<L;++layer) {
        const auto & w=model.layers[layer];
        if(!w.attn_norm||!w.attn_post_norm||!w.ffn_norm||!w.ffn_post_norm||
           !w.wq||!w.wk||!w.wv||!w.wo||!w.ffn_up||!w.ffn_down||!w.ffn_gate)return false;
        // Repeated logical layers must share physical weight tensors.
        for(int round=1;round<R;++round) {
            const auto & logical=model.layers[round*L+layer];
            if(logical.wq!=w.wq||logical.wk!=w.wk||logical.wv!=w.wv||logical.wo!=w.wo||
               logical.ffn_up!=w.ffn_up||logical.ffn_down!=w.ffn_down||logical.ffn_gate!=w.ffn_gate)
                return false;
        }
    }
    out={};
    return true;
}
std::string llama_hl_graph_key(const llama_hl_request & r) {
    std::ostringstream s;
    s<<"ouro24x4.f16.L"<<((r.begin+r.batch+31)/32*32)<<".B"<<r.batch
     <<".rounds"<<r.r_begin<<'-'<<r.r_end<<".embedding"<<!r.skip_tok_embd
     <<".head"<<!r.skip_lm_head<<".features"<<r.export_features;
    return s.str();
}

bool llama_hl_slice_io(const llama_hl_plane & p,unsigned pos,bool write,uint16_t * k,uint16_t * v) {
    if(!k||!v||!plane_ok(p,pos+1))return false;
    const size_t offset=size_t(pos)*D*sizeof(uint16_t),bytes=D*sizeof(uint16_t);
    if(write){ggml_backend_tensor_set(p.k,k,offset,bytes);ggml_backend_tensor_set(p.v,v,offset,bytes);}
    else {ggml_backend_tensor_get(p.k,k,offset,bytes);ggml_backend_tensor_get(p.v,v,offset,bytes);}
    return true;
}
bool llama_hl_materialize(const llama_hl_plane & src,const llama_hl_plane & dst,unsigned begin,unsigned end) {
    if(begin>end||!plane_ok(src,end)||!plane_ok(dst,end))return false;
    std::vector<uint16_t> k(D),v(D);
    for(unsigned p=begin;p<end;++p)if(!llama_hl_slice_io(src,p,false,k.data(),v.data())||!llama_hl_slice_io(dst,p,true,k.data(),v.data()))return false;
    return true;
}

ggml_status llama_hl_run(const llama_model & model,ggml_backend_t backend,
    const std::array<llama_hl_plane,96> & planes,const llama_hl_request & r,llama_hl_result & out) {
    out={};
    // Shape is fixed per graph. No runtime layer limit or sparse mask reaches HTP kernels.
    if(!llama_hl_is_owner(backend)||!r.batch||r.batch>8||(r.batch&(r.batch-1))||r.begin>2048-r.batch||r.r_begin>=r.r_end||r.r_end>R)
        return GGML_STATUS_FAILED;
    const bool resume=r.r_begin!=0;
    if(resume!=r.skip_tok_embd||resume!=r.skip_lm_head||(resume&&r.export_features)||
       (resume?r.hidden.size()!=size_t(D)*r.batch:r.tokens.size()!=r.batch))return GGML_STATUS_FAILED;
    const auto & hp=model.hparams;
    llama_hl_geometry geometry;
    if(!llama_hl_model_geometry(model,geometry))
        return GGML_STATUS_FAILED;
    if(!model.tok_embd||!model.output||!model.output_norm)return GGML_STATUS_FAILED;
    // Exact Ouro architecture, including post-attention and post-FFN RMS norms.
    for(unsigned q=r.r_begin;q<r.r_end;++q)for(int l=0;l<L;++l) {
        const auto & w=model.layers[l];
        if(!plane_ok(planes[q*L+l],r.begin+r.batch)||!w.attn_post_norm||!w.ffn_post_norm)return GGML_STATUS_FAILED;
    }
    try {
        Graph g;auto * c=g.ctx.get();const int n=int(r.batch),extent=int(r.begin+r.batch);
        const int padded=(extent+31)/32*32;
        for(unsigned q=r.r_begin;q<r.r_end;++q)for(int l=0;l<L;++l)
            if(!plane_ok(planes[q*L+l],unsigned(padded)))return GGML_STATUS_FAILED;
        T * h=nullptr;
        if(resume)h=g.input(GGML_TYPE_F32,D,n,r.hidden.data(),r.hidden.size()*sizeof(float));
        else {
            auto * ids=g.input(GGML_TYPE_I32,n,1,r.tokens.data(),r.tokens.size()*sizeof(llama_token));
            h=ggml_get_rows(c,model.tok_embd,ids);
        }
        std::vector<int32_t> positions(n);std::vector<int64_t> rows(n);
        for(int i=0;i<n;++i){positions[i]=int32_t(r.begin)+i;rows[i]=positions[i];}
        auto * pos=g.input(GGML_TYPE_I32,n,1,positions.data(),positions.size()*sizeof(int32_t));
        auto * row_ids=g.input(GGML_TYPE_I64,n,1,rows.data(),rows.size()*sizeof(int64_t));
        std::vector<ggml_fp16_t> mask(size_t(padded)*n,ggml_fp32_to_fp16(-INFINITY));
        for(int i=0;i<n;++i)std::fill_n(mask.begin()+size_t(i)*padded,positions[i]+1,ggml_fp32_to_fp16(0));
        auto * causal_mask=g.input(GGML_TYPE_F16,padded,n,mask.data(),mask.size()*sizeof(ggml_fp16_t));
        T * probe_q=nullptr;T * probe_k=nullptr;T * r1_hidden=nullptr;
        const float eps=hp.f_norm_rms_eps;
        for(unsigned q=r.r_begin;q<r.r_end;++q) {
            for(int l=0;l<L;++l) {
                const auto & w=model.layers[l];const auto & p=planes[q*L+l];
                auto * x=norm(c,h,w.attn_norm,eps);
                auto rope=[&](T * t){return ggml_rope_ext(c,ggml_reshape_3d(c,t,HD,H,n),pos,nullptr,HD,
                    GGML_ROPE_TYPE_NEOX,65536,1e6f,1.f,0.f,1.f,0.f,0.f);};
                auto * query=rope(ggml_mul_mat(c,w.wq,x));
                auto * key=rope(ggml_mul_mat(c,w.wk,x));
                auto * value=ggml_mul_mat(c,w.wv,x);
                auto * kw=ggml_set_rows(c,p.k,ggml_reshape_2d(c,key,D,n),row_ids);
                auto * vw=ggml_set_rows(c,p.v,value,row_ids);
                auto view=[&](T * t){return ggml_permute(c,ggml_view_3d(c,t,HD,H,padded,
                    ggml_row_size(t->type,HD),ggml_row_size(t->type,D),0),0,2,1,3);};
                auto * attn=ggml_flash_attn_ext(c,ggml_permute(c,query,0,2,1,3),view(kw),view(vw),causal_mask,1.f/std::sqrt(float(HD)),0,0);
                ggml_prec_set_acc(attn,GGML_PREC_F32);
                x=ggml_mul_mat(c,w.wo,ggml_reshape_2d(c,attn,D,n));
                h=ggml_add(c,h,norm(c,x,w.attn_post_norm,eps));
                x=norm(c,h,w.ffn_norm,eps);
                x=ggml_swiglu_split(c,ggml_mul_mat(c,w.ffn_gate,x),ggml_mul_mat(c,w.ffn_up,x));
                x=ggml_mul_mat(c,w.ffn_down,x);
                h=ggml_add(c,h,norm(c,x,w.ffn_post_norm,eps));
                if(r.export_features&&q==0&&l==0){g.output(query);probe_q=query;probe_k=p.k;}
            }
            h=norm(c,h,model.output_norm,eps);
            if(q==0)r1_hidden=h;
        }
        g.output(h);
        T * logits=nullptr;T * gate=nullptr;T * feature_logits=nullptr;
        if(!r.skip_lm_head){logits=ggml_mul_mat(c,model.output,h);g.output(logits);}
        if(r.export_features) {
            feature_logits=r.r_end==1?logits:ggml_mul_mat(c,model.output,r1_hidden);
            g.output(feature_logits);
            auto * gw=const_cast<T *>(model.get_tensor("cls.weight"));
            auto * gb=const_cast<T *>(model.get_tensor("cls.bias"));
            if(gw&&gb){gate=ggml_sigmoid(c,ggml_add(c,ggml_mul_mat(c,gw,r1_hidden),gb));g.output(gate);}
        }
        const auto status=g.compute(backend);if(status!=GGML_STATUS_SUCCESS)return status;
        out.hidden.resize(size_t(D)*n);ggml_backend_tensor_get(h,out.hidden.data(),0,out.hidden.size()*sizeof(float));
        if(logits){out.logits.resize(size_t(logits->ne[0])*n);ggml_backend_tensor_get(logits,out.logits.data(),0,out.logits.size()*sizeof(float));}
        if(r.export_features) {
            if(feature_logits){std::vector<float> first(size_t(feature_logits->ne[0]));ggml_backend_tensor_get(feature_logits,first.data(),0,first.size()*sizeof(float));features(first,out);}
            if(gate){float probability=0;ggml_backend_tensor_get(gate,&probability,0,sizeof(probability));out.exit_gate_prob=probability;}
            if(probe_q)out.far_attention_mass=far_mass(probe_q,probe_k,r.begin,r.batch);
        }
        for(unsigned p=r.begin;p<r.begin+r.batch;++p)for(unsigned q=r.r_begin;q<r.r_end;++q) {
            llama_hl_slice s;s.position=p;s.round=q+1;s.data.resize(size_t(L)*D*2);
            for(int l=0;l<L;++l)if(!llama_hl_slice_io(planes[q*L+l],p,false,s.data.data()+l*D*2,s.data.data()+l*D*2+D))return GGML_STATUS_FAILED;
            out.slices.push_back(std::move(s));
        }
        return GGML_STATUS_SUCCESS;
    }catch(const std::exception &){return GGML_STATUS_FAILED;}
}
