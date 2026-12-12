#pragma once
#include "agent/agent_loop.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <memory>

namespace heteroloop {
// A vocabulary-only llama model. KV and decoding remain exclusively owned
// by the runtime. Never parse special tokens inside user or tool payloads.
class LlamaAgentCodec {
    using Sampler=std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)>;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model_{nullptr,llama_model_free};
    const llama_vocab * vocab_=nullptr;
    Sampler grammar_{nullptr,llama_sampler_free},greedy_{nullptr,llama_sampler_free};
    std::vector<llama_token_data> candidates_;
    std::string template_;
    unsigned capacity_;
    AgentTokens Encode(const std::string & s,bool bos,bool special) const {
        if(s.empty())return {};
        if(s.size()>1024*1024)throw std::invalid_argument("agent input too large");
        AgentTokens t(capacity_);
        const int n=llama_tokenize(vocab_,s.data(),int(s.size()),t.data(),int(t.size()),bos,special);
        if(n<=0)throw std::invalid_argument("agent tokenization or capacity");
        t.resize(size_t(n));return t;
    }
    std::string Render(bool first) const {
        const llama_chat_message messages[]={{"user","HL_PREVIOUS_USER"},{"assistant","HL_PREVIOUS_ACTION"},{"user","HL_NEW_REQUEST"}};
        std::string buf(16384,'\0');
        const int n=llama_chat_apply_template(template_.c_str(),messages+(first?2:0),first?1:3,true,buf.data(),int(buf.size()));
        if(n<=0||size_t(n)>buf.size())return {};
        buf.resize(size_t(n));
        if(!first){
            const std::string marker="HL_PREVIOUS_ACTION";
            const auto p=buf.find(marker);if(p==std::string::npos)return {};
            buf.erase(0,p+marker.size());
        }
        return buf.find("HL_NEW_REQUEST")==std::string::npos?std::string():buf;
    }
public:
    LlamaAgentCodec(const std::string & path,unsigned capacity):capacity_(capacity){
        auto params=llama_model_default_params();params.vocab_only=true;params.n_gpu_layers=0;
        model_.reset(llama_model_load_from_file(path.c_str(),params));
        if(!model_)throw std::runtime_error("agent vocabulary load failed");
        vocab_=llama_model_get_vocab(model_.get());
        const auto * tmpl=llama_model_chat_template(model_.get(),nullptr);
        if(tmpl)template_=tmpl;
        if(template_.empty()||Render(true).empty()||Render(false).empty())template_="chatml";
        greedy_.reset(llama_sampler_init_greedy());
        if(!vocab_||!greedy_)throw std::runtime_error("agent vocabulary or sampler unavailable");
    }
    bool fallback() const {return template_=="chatml";}
    AgentTokens Prompt(const AgentTokens & history,const std::string & user,const std::string & instructions) const {
        const bool first=history.empty();
        const auto rendered=Render(first);
        const std::string marker="HL_NEW_REQUEST";
        const auto at=rendered.find(marker);
        if(at==std::string::npos||user.empty())throw std::invalid_argument("invalid agent template or user turn");
        AgentTokens out=history;
        auto append=[&](const AgentTokens & tokens){out.insert(out.end(),tokens.begin(),tokens.end());};
        append(Encode(rendered.substr(0,at),first,true));
        append(Encode((first?instructions+"\n":"")+user,false,false));
        append(Encode(rendered.substr(at+marker.size()),false,true));
        return out;
    }
    AgentTokens Result(const Json & value) const {
        return Encode("\nResult: "+value.Dump()+"\nAction: ",false,false);
    }
    void Begin(const std::string & grammar){
        grammar_.reset(llama_sampler_init_grammar(vocab_,grammar.c_str(),"root"));
        if(!grammar_)throw std::runtime_error("invalid agent grammar");
    }
    int32_t Select(const std::vector<float> & logits){
        if(!grammar_||logits.size()!=size_t(llama_vocab_n_tokens(vocab_)))throw std::runtime_error("agent vocabulary mismatch");
        candidates_.resize(logits.size());
        for(size_t i=0;i<logits.size();++i)candidates_[i]={llama_token(i),logits[i],0};
        llama_token_data_array a{candidates_.data(),candidates_.size(),-1,false};
        llama_sampler_apply(grammar_.get(),&a);
        if(!a.size)throw std::runtime_error("empty grammar candidates");
        llama_sampler_apply(greedy_.get(),&a);
        if(a.selected<0||size_t(a.selected)>=a.size||!std::isfinite(a.data[a.selected].logit))
            throw std::runtime_error("no legal action token");
        const auto token=a.data[a.selected].id;
        if(llama_vocab_is_eog(vocab_,token))throw std::runtime_error("early EOG in action");
        llama_sampler_accept(grammar_.get(),token);
        return token;
    }
    std::string Piece(int32_t token) const {
        std::string piece(256,'\0');
        int n=llama_token_to_piece(vocab_,token,piece.data(),int(piece.size()),0,false);
        if(n<0&&n>=-65536){
            piece.resize(size_t(-n));n=llama_token_to_piece(vocab_,token,piece.data(),int(piece.size()),0,false);
        }
        if(n<=0)throw std::runtime_error("empty action piece");
        piece.resize(size_t(n));return piece;
    }
};
}
