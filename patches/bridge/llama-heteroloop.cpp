#include "llama-heteroloop.h"
#include "llama-model.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <set>
#include <chrono>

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
struct CachedGraph {
    std::shared_ptr<void> native;
    Context ctx{nullptr,ggml_free};
    Buffer buffer{nullptr,ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> arena{nullptr,ggml_gallocr_free};
    ggml_backend_buffer_t storage() const {return arena?(t_tokens?t_tokens:t_hidden_in)->buffer:buffer.get();}
    ggml_cgraph * graph=nullptr;
    T * t_tokens=nullptr;
    T * t_hidden_in=nullptr;
    T * t_pos=nullptr;
    T * t_row_ids=nullptr;
    T * t_causal_mask=nullptr;
    T * previous_mask=nullptr;
    T * previous_row=nullptr;
    T * t_hidden_out=nullptr;
    T * t_hidden_before=nullptr;
    T * t_logits=nullptr;
    T * t_feature_logits=nullptr;
    T * t_preview_q=nullptr;
    T * t_preview_k=nullptr;
    T * t_gate=nullptr;
    T * t_probe_q=nullptr;
    T * t_probe_k=nullptr;
    explicit CachedGraph(bool external,bool wide) {
        if(external)return;
        // Up to 32 single-query attention views per layer at a vector-kernel boundary.
        const size_t nodes=wide?32768:16384;
        ctx.reset(ggml_init({ggml_tensor_overhead()*nodes+ggml_graph_overhead_custom(nodes,false),nullptr,true}));
        if(!ctx)throw std::bad_alloc();
        graph=ggml_new_graph_custom(ctx.get(),nodes,false);
    }
    T * make_input(ggml_type type,int64_t x,int64_t y) {
        auto * t=ggml_new_tensor_2d(ctx.get(),type,x,y);
        ggml_set_input(t);
        return t;
    }
    void mark_output(T * t) {ggml_set_output(t);ggml_build_forward_expand(graph,t);}
    bool fits(ggml_backend_t backend,size_t limit) {
        if(arena){
            size_t required=0;
            ggml_gallocr_reserve_n_size(arena.get(),graph,nullptr,nullptr,&required);
            return required<=limit;
        }
        if(limit){
            auto buft=ggml_backend_get_default_buffer_type(backend);size_t needed=0;
            for(auto * t=ggml_get_first_tensor(ctx.get());t;t=ggml_get_next_tensor(ctx.get(),t)){
                if(t->data||t->view_src)continue;
                const size_t n=ggml_backend_buft_get_alloc_size(buft,t)+ggml_backend_buft_get_alignment(buft);
                if(n>limit||needed>limit-n)return false;
                needed+=n;
            }
        }
        return true;
    }
    bool allocate(ggml_backend_t backend) {
        if(arena){
            if(!ggml_gallocr_reserve(arena.get(),graph)||!ggml_gallocr_alloc_graph(arena.get(),graph))return false;
            return storage()&&ggml_backend_buffer_get_size(storage())==ggml_gallocr_get_buffer_size(arena.get(),0);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(),backend));
        return buffer!=nullptr;
    }
};
std::mutex cache_mutex;
std::map<ggml_backend_t,std::map<std::string,std::unique_ptr<CachedGraph>>> graph_caches;

void clear_backend_cache(ggml_backend_t backend) {
    if(!backend)return;
    ggml_backend_synchronize(backend);
    std::lock_guard<std::mutex> lock(cache_mutex);
    graph_caches.erase(backend);
}
uint64_t mix_hash(uint64_t h,uint64_t v) {
    h^=v;
    h*=1099511628211ULL;
    return h;
}
std::string cache_key(const llama_model & model,const std::array<llama_hl_plane,96> & planes,const llama_hl_request & r) {
    uint64_t h=14695981039346656037ULL;
    h=mix_hash(h,static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(&model)));
    for(unsigned q=r.r_begin;q<(r.pair_previous_r2?R:r.r_end);++q)for(int l=0;l<L;++l) {
        const auto & p=planes[q*L+l];
        h=mix_hash(h,static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(p.k)));
        h=mix_hash(h,static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(p.v)));
        h=mix_hash(h,static_cast<uint64_t>(p.k?p.k->ne[1]:0));
        h=mix_hash(h,static_cast<uint64_t>(p.v?p.v->ne[1]:0));
    }
    std::ostringstream s;
    s<<llama_hl_graph_key(r)<<".f"<<std::hex<<h;
    return s.str();
}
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
    {
        std::lock_guard<std::mutex> lock(owner_mutex);
        const auto it=owners.find(backend);
        if(it==owners.end()||it->second!=std::this_thread::get_id())return false;
    }
    clear_backend_cache(backend);
    std::lock_guard<std::mutex> lock(owner_mutex);
    const auto it=owners.find(backend);
    if(it==owners.end()||it->second!=std::this_thread::get_id())return false;
    owners.erase(it);
    return true;
}
void llama_hl_clear_cache(ggml_backend_t backend) {
    if(!llama_hl_is_owner(backend))return;
    clear_backend_cache(backend);
}
size_t llama_hl_cache_size(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto it=graph_caches.find(backend);
    return it==graph_caches.end()?0:it->second.size();
}
std::vector<ggml_backend_buffer_t> llama_hl_model_buffers(const llama_model & model) {
    std::set<ggml_backend_buffer_t> seen;
    for(const auto & entry:model.tensors_by_name)if(entry.second&&entry.second->buffer)seen.insert(entry.second->buffer);
    return {seen.begin(),seen.end()};
}
std::vector<ggml_backend_buffer_t> llama_hl_workspace_buffers(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(cache_mutex);std::vector<ggml_backend_buffer_t> buffers;
    auto it=graph_caches.find(backend);if(it!=graph_caches.end())for(const auto & g:it->second)buffers.push_back(g.second->storage());
    return buffers;
}
size_t llama_hl_workspace_bytes(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(cache_mutex);size_t total=0;
    auto it=graph_caches.find(backend);if(it!=graph_caches.end())for(const auto & g:it->second)total+=ggml_backend_buffer_get_size(g.second->storage());
    return total;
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
// A scalar decode at position p uses the bucket containing that position.
// On Ada with FP16 KV, CUDA selects vector attention for a single query
// when the padded extent is a multiple of FATTN_KQ_STRIDE (256 here).
// At those boundaries preserve scalar attention while still sharing every
// linear projection and FFN. Never borrow the AR row's larger history.
static unsigned row_extent(unsigned p){return (p/32+1)*32;}
static unsigned history_position(const llama_hl_request & r,unsigned i){
    return r.previous_positions.empty()?r.previous_position+i:r.previous_positions.at(i);
}
static bool separate_queries(const llama_hl_request & r){
    if(!r.previous_positions.empty())return true;
    if(!r.pair_previous_r2&&!r.cuda_recovery)return false;
    const auto first=r.pair_previous_r2?r.previous_position:r.begin;
    const auto count=r.pair_previous_r2?r.previous_count:r.batch;
    const auto padded=row_extent(r.begin+r.batch-1);
    return row_extent(first)!=padded||(count>1&&padded%256==0);
}
std::string llama_hl_graph_key(const llama_hl_request & r) {
    std::ostringstream s;
    s<<"ouro24x4.f16.L"<<((r.begin+r.batch+31)/32*32)<<".B"<<r.batch
     <<".rounds"<<r.r_begin<<'-'<<r.r_end<<".embedding"<<!r.skip_tok_embd
     <<".head"<<!r.skip_lm_head<<".features"<<r.export_features<<".prefill"<<r.prefill<<".native"<<r.native_prefill
     <<".continuation"<<r.token_continuation<<".current"<<r.current_round_features<<".probe"<<r.export_attention_probe
     <<".paired"<<r.pair_previous_r2<<".partial"<<r.partial_prefill;
    if(r.pair_previous_r2)s<<".history"<<r.previous_count<<".wide"<<r.wide_joint<<".raw"<<r.native_joint;
    if(!r.previous_positions.empty())s<<".selected"<<r.previous_depth;
    if(separate_queries(r)){
        const auto first=r.pair_previous_r2?r.previous_position:r.begin;
        const auto count=r.pair_previous_r2?r.previous_count:r.batch;
        s<<".scalar";
        for(unsigned i=0;i<count&&i<32;++i)s<<'.'<<row_extent(r.pair_previous_r2?history_position(r,i):first+i);
    }
    if(r.preview_r3)s<<".r3preview"<<r.partial_projection;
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
    if(!llama_hl_is_owner(backend)||!r.batch||r.batch>128||r.begin>2048-r.batch||r.r_begin>=r.r_end||r.r_end>R)
        return GGML_STATUS_FAILED;
    if(r.partial_prefill){
        if(!r.cuda_recovery||!r.r_begin||r.batch<2||r.batch>32||r.prefill||!r.tokens.empty()||
           r.token_continuation||r.pair_previous_r2||!r.skip_lm_head)return GGML_STATUS_FAILED;
    }else if(r.prefill?(r.r_begin||r.r_end!=R||r.export_features||r.token_continuation||r.skip_lm_head):
       (r.batch>8||(r.batch&(r.batch-1))))
        return GGML_STATUS_FAILED;
    const bool adaptive=r.batch==1&&r.r_end>=2&&r.current_round_features&&r.export_features&&
        !r.prefill&&!r.skip_lm_head&&!r.cuda_recovery&&(!r.r_begin||r.token_continuation);
    if((r.native_prefill&&!r.prefill)||(r.device_append&&
       ((r.transfer&&!r.pair_previous_r2)||(!adaptive&&(r.r_begin||r.r_end!=R||r.token_continuation)))))
        return GGML_STATUS_FAILED;
    const bool paired=r.pair_previous_r2;
    if(r.preview_r3&&(r.batch!=1||r.r_begin||r.r_end!=2||r.prefill||r.skip_lm_head))return GGML_STATUS_FAILED;
    const unsigned history=paired?r.previous_count:0;
    const bool selected=!r.previous_positions.empty();
    if(selected){
        if(!paired||!r.native_joint||r.previous_positions.size()!=history||
           r.previous_position!=r.previous_positions.front()||r.previous_positions.back()>=r.begin||
           (r.previous_depth!=3&&r.previous_depth!=4))return GGML_STATUS_FAILED;
        for(unsigned i=1;i<history;++i)if(history_position(r,i-1)>=history_position(r,i))return GGML_STATUS_FAILED;
    }else if(r.previous_depth!=4)return GGML_STATUS_FAILED;
    if((r.native_joint&&!r.wide_joint)||(r.wide_joint&&!paired))return GGML_STATUS_FAILED;
    if(paired&&(!history||history>(r.wide_joint?31u:3u)||history>r.begin||r.previous_position>r.begin-history||
       r.batch!=1||r.r_begin||r.r_end!=2||r.prefill||(r.device_append&&!selected)||r.native_prefill||
       r.hidden.size()!=size_t(D)*history||!r.transfer||r.transfer_words!=size_t((r.device_append?0:2)+history*(r.previous_depth-2))*L*D*2))
        return GGML_STATUS_FAILED;
    const bool resume=r.r_begin!=0;
    if(resume!=r.skip_tok_embd||(resume?r.hidden.size()!=size_t(D)*r.batch:r.tokens.size()!=r.batch))return GGML_STATUS_FAILED;
    if(r.token_continuation){
        if(!resume||r.batch!=1||r.skip_lm_head||!r.export_features||!r.current_round_features||r.tokens.size()!=1)return GGML_STATUS_FAILED;
    }else if(resume!=r.skip_lm_head||(resume&&r.export_features))return GGML_STATUS_FAILED;
    if(r.current_round_features&&r.batch!=1)return GGML_STATUS_FAILED;
    const auto & hp=model.hparams;
    llama_hl_geometry geometry;
    if(!llama_hl_model_geometry(model,geometry))
        return GGML_STATUS_FAILED;
    if(!model.tok_embd||!model.output||!model.output_norm)return GGML_STATUS_FAILED;
    // Exact Ouro architecture, including post-attention and post-FFN RMS norms.
    const unsigned plane_end=paired?r.previous_depth:r.r_end;
    for(unsigned q=r.r_begin;q<plane_end;++q)for(int l=0;l<L;++l) {
        const auto & w=model.layers[l];
        if(!plane_ok(planes[q*L+l],r.begin+r.batch)||!w.attn_post_norm||!w.ffn_post_norm)return GGML_STATUS_FAILED;
    }
    try {
        const int n=int(r.batch),extent=int(r.begin+r.batch);
        const int padded=(extent+31)/32*32;
        for(unsigned q=r.r_begin;q<plane_end;++q)for(int l=0;l<L;++l)
            if(!plane_ok(planes[q*L+l],unsigned(padded)))return GGML_STATUS_FAILED;
        using Clock=std::chrono::steady_clock;
        const auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
        const auto setup_started=Clock::now();
        const std::string key=cache_key(model,planes,r);
        CachedGraph * g=nullptr;
        std::unique_ptr<CachedGraph> transient;
        if(r.graph_cache_enabled) {
            std::lock_guard<std::mutex> lock(cache_mutex);
            auto & bcache=graph_caches[backend];
            auto it=bcache.find(key);
            if(it!=bcache.end())g=it->second.get();
        }
        out.graph_cache_hit=g!=nullptr;
        if(!g) {
            auto built=std::make_unique<CachedGraph>(r.native_prefill,(r.partial_prefill&&n>16)||history>16);
            if(r.native_prefill||r.partial_prefill||history>3||(r.prefill&&r.batch>4)){
                built->arena.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
                if(!built->arena)return GGML_STATUS_ALLOC_FAILED;
            }
            if(r.native_prefill){
                auto in=llama_hl_build_prefill(model,planes,n,padded);
                built->native=std::move(in.lifetime);built->graph=in.graph;
                built->t_tokens=in.tokens;built->t_pos=in.positions;built->t_row_ids=in.rows;
                built->t_causal_mask=in.mask;built->t_logits=in.logits;
            }else{
                auto * c=built->ctx.get();
                T * h=nullptr;
                if(resume) {
                    built->t_hidden_in=built->make_input(GGML_TYPE_F32,D,n);
                    h=built->t_hidden_in;
                } else {
                    built->t_tokens=built->make_input(GGML_TYPE_I32,n,1);
                    h=ggml_get_rows(c,model.tok_embd,built->t_tokens);
                }
                int rows=n+int(history);
                if(paired){
                    built->t_hidden_in=built->make_input(GGML_TYPE_F32,D,history);
                    h=ggml_concat(c,h,built->t_hidden_in,1);
                    built->previous_row=built->make_input(GGML_TYPE_I64,history,1);
                    built->previous_mask=built->make_input(GGML_TYPE_F16,padded,history);
                }
                built->t_pos=built->make_input(GGML_TYPE_I32,rows,1);
                built->t_row_ids=built->make_input(GGML_TYPE_I64,n,1);
                built->t_causal_mask=built->make_input(GGML_TYPE_F16,padded,n);
                T * r1_hidden=nullptr;
                const float eps=hp.f_norm_rms_eps;
                // Keep Q4_0 MMVQ's <=4-column reduction order. Broadcast one
                // weight matrix over groups in the same launch. Padding exists
                // only inside the projection, never in RoPE, masks or KV.
                auto project=[&](T * weight,T * input){
                    // Native dispatch gets the entire AR + recovery matrix.
                    // Only the grouped control constrains the reduction width.
                    if(rows<=4||(!r.partial_prefill&&(!r.wide_joint||r.native_joint)))
                        return ggml_mul_mat(c,weight,input);
                    const int groups=(rows+3)/4,pad=groups*4-rows;
                    if(pad)input=ggml_pad(c,input,0,pad,0,0);
                    auto * grouped=ggml_reshape_3d(c,input,input->ne[0],4,groups);
                    auto * y=ggml_mul_mat(c,weight,grouped);
                    return ggml_view_2d(c,y,y->ne[0],rows,y->nb[1],0);
                };
                for(unsigned q=r.r_begin;q<r.r_end;++q) {
                    // H2 -> R3 needs only the first pass of the AR graph.
                    // Remove all historical columns before the next loop.
                    const bool together=paired&&q+2<r.previous_depth;
                    auto * pos_ids=built->t_pos;
                    if(paired&&!together){
                        rows=n;
                        h=ggml_view_2d(c,h,D,n,h->nb[1],0);
                        pos_ids=ggml_view_1d(c,built->t_pos,n,0);
                    }
                    if(r.current_round_features&&q+1==r.r_end){built->t_hidden_before=h;built->mark_output(h);}
                    for(int l=0;l<L;++l) {
                        const auto & w=model.layers[l];
                        auto * x=norm(c,h,w.attn_norm,eps);
                        auto rope=[&](T * t){return ggml_rope_ext(c,ggml_reshape_3d(c,t,HD,H,rows),pos_ids,nullptr,HD,
                            GGML_ROPE_TYPE_NEOX,65536,1e6f,1.f,0.f,1.f,0.f,0.f);};
                        auto * query=rope(project(w.wq,x));
                        auto * key=rope(project(w.wk,x));
                        auto * value=project(w.wv,x);
                        // QKV and the entire post-attention block share weights.
                        // Attention alone splits by logical loop and prefix.
                        auto attend=[&](bool previous){
                            const auto & p=planes[(q+(previous?2:0))*L+l];
                            auto * ids=previous?built->previous_row:built->t_row_ids;
                            auto * mask=previous?built->previous_mask:built->t_causal_mask;
                            const int width=previous?int(history):n;
                            auto select=[&](T * t){
                                return paired?ggml_view_2d(c,t,D,width,D*sizeof(float),previous?D*sizeof(float):0):t;
                            };
                            auto * kw=ggml_set_rows(c,p.k,ggml_reshape_2d(c,select(key),D,width),ids);
                            auto * vw=ggml_set_rows(c,p.v,select(value),ids);
                            auto view=[&](T * t,int length){return ggml_permute(c,ggml_view_3d(c,t,HD,H,length,
                                ggml_row_size(t->type,HD),ggml_row_size(t->type,D),0),0,2,1,3);};
                            auto * queries=paired?ggml_reshape_3d(c,select(query),HD,H,width):query;
                            auto evaluate=[&](T * qs,T * causal,int length,int count){
                                auto * attn=ggml_flash_attn_ext(c,ggml_permute(c,qs,0,2,1,3),view(kw,length),view(vw,length),
                                    causal,1.f/std::sqrt(float(HD)),0,0);
                                ggml_prec_set_acc(attn,GGML_PREC_F32);
                                return ggml_reshape_2d(c,attn,D,count);
                            };
                            const bool tiled=r.partial_prefill||(previous&&history>3);
                            if(tiled||((previous||!paired)&&separate_queries(r))){
                                T * result=nullptr;
                                for(int i=0;i<width;){
                                    const int pos=previous?int(history_position(r,unsigned(i))):int(r.begin)+i;
                                    const int length=int(row_extent(pos));
                                    const int count=tiled&&!selected&&length%256?std::min({4,width-i,length-pos}):1;
                                    auto * qs=ggml_view_3d(c,queries,HD,H,count,queries->nb[1],queries->nb[2],i*queries->nb[2]);
                                    auto * causal=ggml_view_2d(c,mask,length,count,mask->nb[1],i*mask->nb[1]);
                                    if(length!=padded)causal=ggml_cont(c,causal);
                                    auto * row=evaluate(qs,causal,length,count);
                                    result=result?ggml_concat(c,result,row,1):row;
                                    i+=count;
                                }
                                return result;
                            }
                            return evaluate(queries,mask,padded,width);
                        };
                        auto * joined=attend(false);
                        if(together)joined=ggml_concat(c,joined,attend(true),1);
                        x=project(w.wo,joined);
                        h=ggml_add(c,h,norm(c,x,w.attn_post_norm,eps));
                        x=norm(c,h,w.ffn_norm,eps);
                        x=ggml_swiglu_split(c,project(w.ffn_gate,x),project(w.ffn_up,x));
                        x=project(w.ffn_down,x);
                        h=ggml_add(c,h,norm(c,x,w.ffn_post_norm,eps));
                        if(r.export_features&&r.export_attention_probe&&(r.current_round_features?q+1==r.r_end:q==0)&&l==0){built->mark_output(query);built->t_probe_q=query;built->t_probe_k=planes[q*L+l].k;}
                    }
                    h=norm(c,h,model.output_norm,eps);
                    if(q==0)r1_hidden=h;
                }
                if(paired){
                    h=ggml_view_2d(c,h,D,1,h->nb[1],0);
                    if(r.export_features&&!r.current_round_features)r1_hidden=ggml_view_2d(c,r1_hidden,D,1,r1_hidden->nb[1],0);
                }
                if(r.preview_r3){
                    // First physical layer of the next Ouro loop. Reuse H2
                    // in this graph, without touching a KV plane or sampling.
                    const auto & w=model.layers[0];
                    auto * x=norm(c,h,w.attn_norm,eps);
                    auto projection=[&](T * weight){
                        // Preserve the complete weight layout on packed HTP backends.
                        if(r.partial_projection)weight=ggml_view_2d(c,weight,D,2*HD,weight->nb[1],0);
                        auto * result=ggml_mul_mat(c,weight,x);
                        built->mark_output(result);
                        return result;
                    };
                    built->t_preview_q=projection(w.wq);
                    built->t_preview_k=projection(w.wk);
                }
                if(r.prefill){
                    // All inputs attend causally, but only the final row predicts the next token.
                    h=ggml_view_2d(c,h,D,1,h->nb[1],size_t(n-1)*h->nb[1]);
                }else{
                    built->t_hidden_out=h;
                    built->mark_output(h);
                }
                if(!r.skip_lm_head){built->t_logits=ggml_mul_mat(c,model.output,h);built->mark_output(built->t_logits);}
                if(r.export_features) {
                    auto * feature_hidden=r.current_round_features?h:r1_hidden;
                    built->t_feature_logits=(r.current_round_features||r.r_end==1)?built->t_logits:ggml_mul_mat(c,model.output,feature_hidden);
                    if(built->t_feature_logits)built->mark_output(built->t_feature_logits);
                    auto * gw=const_cast<T *>(model.get_tensor("cls.weight"));
                    auto * gb=const_cast<T *>(model.get_tensor("cls.bias"));
                    if(gw&&gb){built->t_gate=ggml_sigmoid(c,ggml_add(c,ggml_mul_mat(c,gw,feature_hidden),gb));built->mark_output(built->t_gate);}
                }
            }
            if(r.workspace_limit_bytes&&llama_hl_workspace_bytes(backend)>=r.workspace_limit_bytes)llama_hl_clear_cache(backend);
            size_t used=llama_hl_workspace_bytes(backend);
            if(r.workspace_limit_bytes&&!built->fits(backend,r.workspace_limit_bytes-used)){
                llama_hl_clear_cache(backend);used=0;
                if(!built->fits(backend,r.workspace_limit_bytes))return GGML_STATUS_ALLOC_FAILED;
            }
            if(!built->allocate(backend))return GGML_STATUS_ALLOC_FAILED;
            if(r.workspace_limit_bytes&&ggml_backend_buffer_get_size(built->storage())>r.workspace_limit_bytes-used)return GGML_STATUS_ALLOC_FAILED;
            if(r.graph_cache_enabled) {
                std::lock_guard<std::mutex> lock(cache_mutex);
                auto [it,inserted]=graph_caches[backend].emplace(key,std::move(built));
                (void)inserted;g=it->second.get();
            } else {transient=std::move(built);g=transient.get();}
        }
        const auto inputs_started=Clock::now();
        out.setup_ms=ms(setup_started,inputs_started);
        if(resume||paired)ggml_backend_tensor_set(g->t_hidden_in,r.hidden.data(),0,r.hidden.size()*sizeof(float));
        if(!resume)ggml_backend_tensor_set(g->t_tokens,r.tokens.data(),0,r.tokens.size()*sizeof(llama_token));
        std::vector<int32_t> positions(n);std::vector<int64_t> rows(n);
        for(int i=0;i<n;++i){positions[i]=int32_t(r.begin)+i;rows[i]=positions[i];}
        for(unsigned i=0;i<history;++i)positions.push_back(int32_t(history_position(r,i)));
        ggml_backend_tensor_set(g->t_pos,positions.data(),0,positions.size()*sizeof(int32_t));
        ggml_backend_tensor_set(g->t_row_ids,rows.data(),0,rows.size()*sizeof(int64_t));
        std::vector<ggml_fp16_t> mask(size_t(padded)*n,ggml_fp32_to_fp16(-INFINITY));
        for(int i=0;i<n;++i)std::fill_n(mask.begin()+size_t(i)*padded,positions[i]+1,ggml_fp32_to_fp16(0));
        ggml_backend_tensor_set(g->t_causal_mask,mask.data(),0,mask.size()*sizeof(ggml_fp16_t));
        if(paired){
            std::array<int64_t,31> previous{};
            mask.assign(size_t(padded)*history,ggml_fp32_to_fp16(-INFINITY));
            for(unsigned i=0;i<history;++i){
                previous[i]=history_position(r,i);
                std::fill_n(mask.begin()+size_t(i)*padded,previous[i]+1,ggml_fp32_to_fp16(0));
            }
            ggml_backend_tensor_set(g->previous_row,previous.data(),0,history*sizeof(int64_t));
            ggml_backend_tensor_set(g->previous_mask,mask.data(),0,mask.size()*sizeof(ggml_fp16_t));
        }
        const auto graph_started=std::chrono::steady_clock::now();
        out.input_ms=ms(inputs_started,graph_started);
        const auto status=ggml_backend_graph_compute(backend,g->graph);
        ggml_backend_synchronize(backend);
        out.graph_compute_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-graph_started).count();
        if(status!=GGML_STATUS_SUCCESS)return status;
        const auto readback_started=std::chrono::steady_clock::now();
        if(g->t_hidden_out){out.hidden.resize(size_t(D)*n);ggml_backend_tensor_get(g->t_hidden_out,out.hidden.data(),0,out.hidden.size()*sizeof(float));}
        if(r.preview_r3){
            out.preview_q.resize(2*HD);out.preview_k.resize(2*HD);
            ggml_backend_tensor_get(g->t_preview_q,out.preview_q.data(),0,2*HD*sizeof(float));
            ggml_backend_tensor_get(g->t_preview_k,out.preview_k.data(),0,2*HD*sizeof(float));
        }
        if(g->t_logits){out.logits.resize(size_t(ggml_nelements(g->t_logits)));ggml_backend_tensor_get(g->t_logits,out.logits.data(),0,out.logits.size()*sizeof(float));}
        const auto feature_started=Clock::now();
        out.output_ms=ms(readback_started,feature_started);
        if(r.export_features) {
            if(g->t_feature_logits){
                const auto start=Clock::now();
                if(g->t_feature_logits==g->t_logits&&r.batch==1){
                    if(r.device_confidence&&r.current_round_features){
                        if(!r.device_confidence(g->t_logits,out.entropy,out.margin))return GGML_STATUS_FAILED;
                        out.gpu_confidence=true;
                    }else features(out.logits,out);
                }else{
                    std::vector<float> first(size_t(g->t_feature_logits->ne[0]));
                    ggml_backend_tensor_get(g->t_feature_logits,first.data(),0,first.size()*sizeof(float));
                    features(first,out);
                }
                out.confidence_ms=ms(start,Clock::now());
            }
            if(g->t_gate){float probability=0;ggml_backend_tensor_get(g->t_gate,&probability,0,sizeof(probability));out.exit_gate_prob=probability;}
            if(g->t_probe_q)out.far_attention_mass=far_mass(g->t_probe_q,g->t_probe_k,r.begin,r.batch);
            if(g->t_hidden_before){
                std::vector<float> previous(size_t(D)*n);ggml_backend_tensor_get(g->t_hidden_before,previous.data(),0,previous.size()*sizeof(float));
                double squared=0,scale=0;for(size_t i=0;i<previous.size();++i){const double d=double(out.hidden[i])-previous[i];squared+=d*d;scale+=double(previous[i])*previous[i];}
                out.hidden_delta=std::sqrt(squared/std::max(scale,1e-20));
            }
        }
        const auto kv_started=Clock::now();
        out.features_ms=ms(feature_started,kv_started);
        if(r.device_append&&!paired){
            // All K/V writes were fenced above. The owner will publish their
            // versions only if this exact append transaction is still current.
        }else if(r.transfer){
            // Prefix sums in words keep the singleton foreground and wider
            // recovery planes disjoint, even when the graph is reused.
            std::array<size_t,R+1> base{};
            auto width=[&](unsigned q){return paired&&q>=2?history:unsigned(n);};
            auto first=[&](unsigned q){return paired&&q>=2?r.previous_position:r.begin;};
            const unsigned transfer_begin=r.device_append?2u:r.r_begin;
            for(unsigned q=transfer_begin;q<plane_end;++q)base[q+1]=base[q]+size_t(width(q))*D*L*2;
            if(r.transfer_words!=base[plane_end])return GGML_STATUS_FAILED;
            for(unsigned q=transfer_begin;q<plane_end;++q){
                const size_t words=size_t(width(q))*D;
                for(int l=0;l<L;++l){
                    const auto & plane=planes[q*L+l];
                    auto * dst=r.transfer+base[q]+size_t(l)*2*words;
                    if(selected&&q>=2){
                        // Gather only the selected rows, coalescing consecutive positions.
                        for(unsigned i=0,j=0;i<history;i=j){
                            j=i+1;
                            while(j<history&&history_position(r,j)==history_position(r,i)+j-i)++j;
                            const size_t off=size_t(history_position(r,i))*D*2,bytes=size_t(j-i)*D*2;
                            ggml_backend_tensor_get_async(backend,plane.k,dst+i*D,off,bytes);
                            ggml_backend_tensor_get_async(backend,plane.v,dst+words+i*D,off,bytes);
                        }
                        continue;
                    }
                    const size_t offset=size_t(first(q))*D*2;
                    ggml_backend_tensor_get_async(backend,plane.k,dst,offset,words*2);
                    ggml_backend_tensor_get_async(backend,plane.v,dst+words,offset,words*2);
                }
            }
            ggml_backend_synchronize(backend);
            // Prefill publishes packed rows atomically. Other consumers still
            // require ordinary slices for checkpoints, continuation and E1.
            if(!r.prefill)for(unsigned i=0;i<std::max(unsigned(n),history);++i)for(unsigned q=transfer_begin;q<plane_end;++q){
                if(i>=width(q))continue;
                llama_hl_slice s;s.position=selected&&q>=2?history_position(r,i):first(q)+i;s.round=q+1;s.data.resize(L*D*2);
                for(int l=0;l<L*2;++l){
                    const auto * src=r.transfer+base[q]+(size_t(l)*width(q)+i)*D;
                    std::memcpy(s.data.data()+l*D,src,D*2);
                }
                out.slices.push_back(std::move(s));
            }
        }else if(r.prefill&&r.batch>1){
            // Each plane is contiguous along the position axis. Transfer a
            // span once, then transpose into the manager's per-position layout.
            out.slices.reserve(size_t(n)*R);
            for(unsigned p=r.begin;p<r.begin+r.batch;++p)for(unsigned q=0;q<R;++q)
                out.slices.push_back({p,q+1,std::vector<uint16_t>(size_t(L)*D*2)});
            std::vector<uint16_t> span(size_t(n)*D);
            for(unsigned q=0;q<R;++q)for(int l=0;l<L;++l)for(int v=0;v<2;++v){
                const auto & plane=planes[q*L+l];
                ggml_backend_tensor_get(v?plane.v:plane.k,span.data(),size_t(r.begin)*D*2,span.size()*2);
                for(int i=0;i<n;++i)std::memcpy(out.slices[i*R+q].data.data()+(2*l+v)*D,span.data()+i*D,D*2);
            }
        }else for(unsigned p=r.begin;p<r.begin+r.batch;++p)for(unsigned q=r.r_begin;q<r.r_end;++q) {
            llama_hl_slice s;s.position=p;s.round=q+1;s.data.resize(size_t(L)*D*2);
            for(int l=0;l<L;++l)if(!llama_hl_slice_io(planes[q*L+l],p,false,s.data.data()+l*D*2,s.data.data()+l*D*2+D))return GGML_STATUS_FAILED;
            out.slices.push_back(std::move(s));
        }
        const auto finished=Clock::now();
        out.kv_ms=ms(kv_started,finished);
        out.readback_ms=ms(readback_started,finished);
        return GGML_STATUS_SUCCESS;
    }catch(const std::exception &){return GGML_STATUS_FAILED;}
}
