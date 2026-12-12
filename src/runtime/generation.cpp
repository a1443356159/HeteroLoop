#include "runtime/generation.h"
#include <cmath>

namespace heteroloop {
GenerationResult Generate(HeteroLoopRuntime & runtime,const std::vector<int32_t> & prompt,
    const std::vector<int32_t> & tool_result,unsigned count,double window,const GenerationHooks & hooks) {
    if(prompt.empty()||!count||count>kContextLimit||!std::isfinite(window)||window<0||
       window>1000000||hooks.tool_call_tokens>kContextLimit||(hooks.tool_call_tokens&&tool_result.empty())||
       prompt.size()+tool_result.size()+hooks.tool_call_tokens>runtime.capacity()||!hooks.now_ms||!hooks.is_eog)
        throw std::invalid_argument("invalid generation request");
    if(!tool_result.empty()&&window>0&&!hooks.tool_wait)throw std::invalid_argument("tool wait hook required");
    uint64_t revision=0;
    AgentStage current=AgentStage::PLANNING;
    unsigned stage_position=0;
    auto event=[&](AgentStage stage,AgentEventKind kind,const std::string & call={}) {
        const auto now=hooks.now_ms();if(!std::isfinite(now)||now<0)throw std::runtime_error("generation clock");
        AgentEvent e;e.session_id="generate";e.turn_id=1;e.revision=++revision;
        e.monotonic_us=uint64_t(now*1000);e.stage=stage;e.kind=kind;e.call_id=call;
        if(kind==AgentEventKind::ToolIssued)e.predicted_window_us=uint64_t(window*1000);
        if(runtime.SubmitAgentEvent(e)!=EventDisposition::Accepted)throw std::runtime_error("generation event rejected");
        current=stage;stage_position=0;
        if(hooks.event)hooks.event(e);
    };
    auto strict=[&] {
        const auto s=runtime.snapshot();ReadContract read;read.end=s.length;read.round=4;read.prefix_epoch=s.prefix_epoch;
        if(runtime.EnsureRead(read,runtime.policy().strict_escalation_ms).action!=BarrierAction::Pass)
            throw std::runtime_error("generation Strict catch-up failed");
    };
    auto advance=[&](int32_t token) {
        if(hooks.observe)hooks.observe();
        RouterInput input;
        input.future_demand_probability=current==AgentStage::FINAL_RESPONSE?0:1;
        input.protect_output=hooks.protect_output&&hooks.protect_output(current,stage_position);
        auto step=runtime.AdvanceStep(token,input);
        if(step.status==StepStatus::Blocked){strict();step=runtime.AdvanceStep(token,input);}
        if(step.status!=StepStatus::Produced)throw std::runtime_error("generation token step failed");
        ++stage_position;
        return step.next_token;
    };
    event(AgentStage::PLANNING,AgentEventKind::StartRequest);
    int32_t next=0;
    for(auto token:prompt)next=advance(token);
    GenerationResult result;
    if(!tool_result.empty()) {
        if(hooks.tool_call_tokens){
            event(AgentStage::TOOL_CALL,AgentEventKind::StageChanged);
            // The first prediction comes from the last planning step. Feed
            // every emitted call token back exactly once, including the last.
            for(unsigned i=0;i<hooks.tool_call_tokens&&!hooks.is_eog(next);++i){
                result.tool_call.push_back(next);
                if(hooks.tool_call_output)hooks.tool_call_output(next,i);
                next=advance(next);
            }
            if(result.tool_call.empty()){
                result.stop_reason="eog_before_tool_call";
                event(AgentStage::TOOL_CALL,AgentEventKind::Close);
                return result;
            }
        }
        event(AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued,"provided-tool-result");
        if(hooks.tool_wait)hooks.tool_wait(window);
        event(AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned,"provided-tool-result");
        strict();
        for(auto token:tool_result){next=advance(token);++result.tool_prefill_tokens;}
    }
    event(AgentStage::FINAL_RESPONSE,AgentEventKind::StageChanged);
    for(unsigned i=0;i<count;++i) {
        if(hooks.is_eog(next)){result.stop_reason="eog";break;}
        result.tokens.push_back(next);if(hooks.output)hooks.output(next,i);
        if(i+1==count)break;
        if(runtime.snapshot().length>=runtime.capacity()){result.stop_reason="capacity";break;}
        next=advance(next); // feed the sampled output, never a fixed-history substitute
    }
    event(AgentStage::FINAL_RESPONSE,AgentEventKind::Close);
    return result;
}
std::string Utf8Display(const std::string & bytes) {
    std::string text;
    for(size_t i=0;i<bytes.size();) {
        const auto first=static_cast<unsigned char>(bytes[i]);unsigned n=0,cp=0;
        if(first<0x80){text+=bytes[i++];continue;}
        if(first>=0xc2&&first<=0xdf){n=2;cp=first&31;}
        else if(first>=0xe0&&first<=0xef){n=3;cp=first&15;}
        else if(first>=0xf0&&first<=0xf4){n=4;cp=first&7;}
        bool valid=n&&i+n<=bytes.size();
        for(unsigned j=1;valid&&j<n;++j){const auto c=static_cast<unsigned char>(bytes[i+j]);if((c&0xc0)!=0x80)valid=false;else cp=(cp<<6)|(c&63);}
        valid=valid&&cp<=0x10ffff&&!(cp>=0xd800&&cp<=0xdfff)&&!(n==3&&cp<0x800)&&!(n==4&&cp<0x10000);
        if(valid){text.append(bytes,i,n);i+=n;}else{text+="\xef\xbf\xbd";++i;}
    }
    return text;
}
}
