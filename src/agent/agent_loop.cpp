#include "agent/agent_loop.h"
#include "runtime/generation.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <stdexcept>

namespace heteroloop {
namespace {
bool identifier(const std::string & s){
    return !s.empty()&&s.size()<=64&&s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==std::string::npos;
}
const char * rule(ToolType t){
    switch(t){
        case ToolType::Integer:return "integer";
        case ToolType::String:return "string";
        case ToolType::Boolean:return "boolean";
    }
    throw std::invalid_argument("unsupported tool field");
}
// Frame exactly one JSON object, including braces inside split UTF-8 strings.
// Full parsing, duplicate-key rejection and schema validation follow framing.
struct Frame {
    std::string text;
    int depth=0;
    bool quoted=false,escaped=false,complete=false;
    bool final() const {return text.rfind("{\"final\":\"",0)==0;}
    void Append(const std::string & piece){
        if(piece.empty()||text.size()+piece.size()>65536)throw std::runtime_error("invalid action size or early EOG");
        for(const char c:piece){
            if(complete||(text.empty()&&c!='{'))throw std::runtime_error("expected one JSON action");
            text+=c;
            if(escaped){escaped=false;continue;}
            if(quoted&&c=='\\'){escaped=true;continue;}
            if(c=='"')quoted=!quoted;
            if(!quoted){
                if(c=='{'&&++depth>3)throw std::runtime_error("action nesting");
                if(c=='}'&&--depth==0)complete=true;
            }
        }
    }
};
}
void ToolRegistry::Add(std::string name,ToolSpec spec){
    if(!identifier(name)||!spec.execute||spec.parameters.size()>32||spec.description.size()>1024||
       Utf8Display(spec.description)!=spec.description)throw std::invalid_argument("invalid tool definition");
    for(const auto & field:spec.parameters){
        if(!identifier(field.first))throw std::invalid_argument("invalid tool parameter");
        (void)rule(field.second);
    }
    if(!tools_.emplace(std::move(name),std::move(spec)).second)throw std::invalid_argument("duplicate tool");
}
const ToolSpec & ToolRegistry::Validate(const ToolCall & call) const {
    const auto it=tools_.find(call.name);
    if(it==tools_.end())throw std::invalid_argument("unregistered tool");
    const auto & fields=it->second.parameters;
    if(fields.size()!=call.arguments.size())throw std::invalid_argument("tool argument count");
    for(const auto & field:fields){
        const auto & v=call.arguments.at(field.first);
        switch(field.second){
            case ToolType::Integer:{
                const double n=v.number();
                if(!std::isfinite(n)||std::floor(n)!=n||std::abs(n)>9999)throw std::invalid_argument("tool integer range");
                break;
            }
            case ToolType::Boolean:(void)v.boolean();break;
            case ToolType::String:if(v.string().size()>4096)throw std::invalid_argument("tool string length");break;
        }
    }
    return it->second;
}
std::string ToolRegistry::Instructions() const {
    // Render the very same names, field order and types as the constrained
    // decoder. No task data, worked examples or reference answers are used.
    std::string text="Return one JSON action at a time. Replace placeholders with actual values.\n";
    for(const auto & tool:tools_){
        text+="{\"tool\":\""+tool.first+"\",\"args\":{";
        bool first=true;
        for(const auto & f:tool.second.parameters){
            if(!first)text+=",";
            text+="\""+f.first+"\":<"+rule(f.second)+">";
            first=false;
        }
        text+="}} "+tool.second.description+"\n";
    }
    text+="Use each Result to choose the next action. Do not repeat a completed operation.\n";
    text+="When done, respond with {\"final\":\"<answer>\"}.";
    return text;
}
std::string ToolRegistry::Grammar(bool allow_tool,bool allow_final) const {
    std::string alternatives;
    auto add=[&](const std::string & s){if(!alternatives.empty())alternatives+=" | ";alternatives+=s;};
    if(allow_tool)for(const auto & tool:tools_){
        std::string branch=Json("{\"tool\":\""+tool.first+"\",\"args\":{").Dump();
        bool first=true;
        for(const auto & f:tool.second.parameters){
            branch+=" "+Json(std::string(first?"":",")+"\""+f.first+"\":").Dump()+" "+rule(f.second);
            first=false;
        }
        add(branch+" \"}}\"");
    }
    if(allow_final)add(R"gbnf("{\"final\":" string "}")gbnf");
    if(alternatives.empty())throw std::invalid_argument("no legal agent action");
    return "root ::= "+alternatives+R"gbnf(
integer ::= "-"? ("0" | [1-9] [0-9]{0,3})
boolean ::= "true" | "false"
string ::= "\"" ([^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
)gbnf";
}
AgentLoop::AgentLoop(HeteroLoopRuntime & rt,std::string session,ToolRegistry tools,AgentHooks hooks)
    :runtime_(rt),session_(std::move(session)),tools_(std::move(tools)),hooks_(std::move(hooks)){
    if(session_.empty()||!hooks_.now_ms||!hooks_.begin_action||!hooks_.select||!hooks_.piece||!hooks_.format_result)
        throw std::invalid_argument("agent hooks incomplete");
}
double AgentLoop::Now() const {
    const auto t=hooks_.now_ms();
    if(!std::isfinite(t)||t<0||t>=double(std::numeric_limits<uint64_t>::max())/1000)throw std::runtime_error("agent clock");
    return t;
}
void AgentLoop::Trace(const std::string & kind,Json::Object fields) const {
    if(!hooks_.telemetry)return;
    fields.emplace("session",session_);fields.emplace("turn",double(turn_));
    hooks_.telemetry->Emit(kind,Now(),std::move(fields));
}
void AgentLoop::Event(AgentStage stage,AgentEventKind kind,const std::string & id){
    AgentEvent e{session_,id,turn_,++revision_,uint64_t(Now()*1000),stage,kind};
    if(kind==AgentEventKind::ToolIssued)e.predicted_window_us=runtime_.joint_tool_window_us().value_or(0);
    if(runtime_.SubmitAgentEvent(e,kind==AgentEventKind::ToolIssued)!=EventDisposition::Accepted)throw std::runtime_error("agent event rejected");
    stage_=stage;
    Trace("agent_event",{{"kind",int(kind)},{"stage",int(stage)},{"revision",double(revision_)},
        {"call_id",id},{"predicted_window_us",double(e.predicted_window_us)}});
    if(hooks_.event)hooks_.event(e);
}
void AgentLoop::Observe(){
    if(hooks_.cancelled&&hooks_.cancelled())throw std::runtime_error("agent cancelled");
    if(hooks_.observe)hooks_.observe();
}
void AgentLoop::CheckHistory(){
    const auto s=runtime_.snapshot();
    ReadContract read;read.end=s.length;read.round=runtime_.max_depth();read.prefix_epoch=s.prefix_epoch;
    if(runtime_.selected_history())read.mode=ReadMode::SELECTED_HISTORY;
    if(runtime_.EnsureRead(read,runtime_.policy().strict_escalation_ms).action!=BarrierAction::Pass)
        throw std::runtime_error("agent history unavailable");
}
StepOutput AgentLoop::Step(int32_t token,bool protect,bool retain){
    Observe();RouterInput in;in.protect_output=protect;
    in.future_demand_probability=stage_!=AgentStage::FINAL_RESPONSE||retain?1:0;
    auto step=runtime_.AdvanceStep(token,in);
    if(step.status==StepStatus::Blocked){CheckHistory();step=runtime_.AdvanceStep(token,in);}
    if(step.status!=StepStatus::Produced||(protect&&step.result.request.r_end!=runtime_.max_depth()))
        throw std::runtime_error("agent input step failed");
    return step;
}
Json AgentLoop::Execute(const ToolCall & call,const ToolSpec & spec,unsigned timeout_ms){
    using namespace std::chrono;
    if(hooks_.cancelled&&hooks_.cancelled())throw std::runtime_error("agent cancelled");
    const auto deadline=steady_clock::now()+milliseconds(timeout_ms);
    std::atomic_bool stop{false};
    // Only the handler runs on this thread. All resource sampling, timers and
    // publication remain on the coordinator thread. Join before unwinding.
    auto pending=std::async(std::launch::async,[&]{return spec.execute(call,stop);});
    try{
        if(pending.wait_for(milliseconds(0))!=std::future_status::ready)runtime_.Tick(Now(),true);
        const auto interval=duration_cast<steady_clock::duration>(duration<double,std::milli>(runtime_.policy().epoch_ms));
        while(pending.wait_until(std::min(deadline,steady_clock::now()+interval))!=std::future_status::ready){
            if(steady_clock::now()>=deadline)throw std::runtime_error("tool timeout");
            Observe();runtime_.Tick(Now(),true);
        }
        if(steady_clock::now()>=deadline)throw std::runtime_error("tool timeout");
        if(hooks_.cancelled&&hooks_.cancelled())throw std::runtime_error("agent cancelled");
        return pending.get();
    }catch(...){stop.store(true);throw;}
}
AgentTurn AgentLoop::Run(const AgentTokens & prompt,const AgentOptions & options){
    if(closed_||running_||prompt.empty()||prompt.size()>=runtime_.capacity()||
       (options.retain_for_next_turn&&!options.reuse_prefix)||
       options.min_calls>options.max_calls||options.max_calls>32||!options.max_action_tokens||
       options.max_action_tokens>kContextLimit||!options.max_result_tokens||options.max_result_tokens>kContextLimit||
       !options.timeout_ms||options.timeout_ms>600000)throw std::invalid_argument("invalid agent turn or budget");
    (void)runtime_.PrefillWidth(1,options.prefill_batch);
    running_=true;++turn_;revision_=0;
    AgentTurn out;out.transcript=prompt;
    std::map<std::pair<std::string,std::string>,Json> results; // scoped to one user turn
    try{
        const auto started=Now();
        auto prefill=[&](bool result){
            const auto before=Now();
            const unsigned keep=runtime_.AlignPrompt(session_,out.transcript,options.reuse_prefix);
            if(!result)Event(AgentStage::PLANNING,AgentEventKind::StartRequest);
            const unsigned n=unsigned(out.transcript.size())-keep;
            out.reused+=keep;out.prefilled+=n;
            StepOutput step;unsigned graphs=0;
            for(unsigned p=keep;p<out.transcript.size();){
                ++graphs;
                if(options.prefill_batch==1||runtime_.snapshot().layout.segmented()){
                    step=Step(out.transcript[p++],true);continue;
                }
                Observe();
                const auto b=runtime_.PrefillWidth(unsigned(out.transcript.size())-p,options.prefill_batch);
                step=runtime_.Prefill(AgentTokens(out.transcript.begin()+p,out.transcript.begin()+p+b));
                if(step.status!=StepStatus::Produced)throw std::runtime_error("agent prefill failed");
                p+=b;
            }
            Trace("agent_prefill",{{"result",result},{"reused",int(keep)},{"evaluated",int(n)},
                {"length",int(out.transcript.size())},{"graphs",int(graphs)},{"batch_limit",int(options.prefill_batch)},
                {"elapsed_ms",Now()-before}});
            return step;
        };
        auto step=prefill(false);
        double returned=-1;
        for(;;){
            const bool can_call=out.calls<options.max_calls;
            const bool can_finish=out.calls>=options.min_calls;
            hooks_.begin_action(tools_.Grammar(can_call,can_finish));
            Frame frame;
            double free_start=0;
            unsigned free_tokens=0;
            for(unsigned i=0;!frame.complete;++i){
                if(i>=options.max_action_tokens||out.transcript.size()>=runtime_.capacity())
                    throw std::runtime_error("action budget or context exhausted");
                // This step's logits predict the NEXT piece. Protect the
                // discriminator and every possible argument before selection,
                // even when one BPE piece spans a delimiter and its value.
                const bool critical=!frame.final();
                const unsigned depth=step.result.request.r_end;
                if(critical&&depth!=runtime_.max_depth())throw std::logic_error("unprotected action field");
                if(hooks_.cancelled&&hooks_.cancelled())throw std::runtime_error("agent cancelled");
                const auto token=hooks_.select(step.result.logits);
                if(token<0||size_t(token)>=step.result.logits.size())throw std::runtime_error("invalid action token");
                frame.Append(hooks_.piece(token));out.transcript.push_back(token);
                ++out.generated;out.protected_predictions+=critical;
                Trace("agent_sample",{{"position",int(out.transcript.size()-1)},{"depth",int(depth)},
                    {"protected",critical},{"action",int(out.calls)},{"piece_index",int(i)},{"selected_id",int(token)}});
                if(!critical)++free_tokens;
                if(frame.final()&&stage_!=AgentStage::FINAL_RESPONSE){
                    Event(AgentStage::FINAL_RESPONSE,AgentEventKind::StageChanged);
                    free_start=Now();
                }
                else if(frame.text.rfind("{\"tool\":",0)==0&&stage_!=AgentStage::TOOL_CALL)
                    Event(AgentStage::TOOL_CALL,AgentEventKind::StageChanged);
                if(!frame.complete)step=Step(token,!frame.final(),options.retain_for_next_turn);
            }
            if(Utf8Display(frame.text)!=frame.text)throw std::runtime_error("invalid action UTF-8");
            const auto obj=Json::Parse(frame.text).object();
            if(frame.final()){
                if(!can_finish||obj.size()!=1)throw std::runtime_error("invalid final action");
                out.answer=obj.at("final").string();
                const auto answered=Now();
                if(options.retain_for_next_turn){
                    Observe();
                    const auto before=runtime_.snapshot();
                    CheckHistory();
                    const auto after=runtime_.snapshot();
                    const auto full=[](const Snapshot & s){
                        return s.layout.segmented()?s.full_output_prefix:s.exact_prefix[kRounds-1];
                    };
                    if(before.prefix_epoch!=after.prefix_epoch||after.length+1!=out.transcript.size()||
                       (!runtime_.selected_history()&&full(after)!=after.length))throw std::runtime_error("incomplete agent handoff");
                    Trace("agent_handoff",{{"length",int(after.length)},{"pending",int(before.length-full(before))},
                        {"exact_prefix",int(full(after))},{"selected_history",runtime_.selected_history()},{"elapsed_ms",Now()-answered}});
                }
                Trace("agent_turn",{{"calls",int(out.calls)},{"prefilled",int(out.prefilled)},{"reused",int(out.reused)},
                    {"executions",int(out.calls-out.cache_hits)},{"tool_cache_hits",int(out.cache_hits)},
                    {"result_tokens",int(out.result_tokens)},{"generated",int(out.generated)},
                    {"protected_predictions",int(out.protected_predictions)},{"prefix_reuse",options.reuse_prefix},
                    {"free_tokens",int(free_tokens)},{"free_ms",answered-free_start},
                    {"answer_ms",answered-started},{"retain_for_next_turn",options.retain_for_next_turn},
                    {"wall_ms",Now()-started},{"last_return_to_answer_ms",returned<0?Json():Json(answered-returned)}});
                running_=false;return out;
            }
            if(!can_call||stage_!=AgentStage::TOOL_CALL||obj.size()!=2)throw std::runtime_error("invalid tool action");
            const auto id=std::to_string(turn_)+"-"+std::to_string(out.calls+1);
            ToolCall call{session_,id,obj.at("tool").string(),turn_,obj.at("args").object()};
            const auto & spec=tools_.Validate(call);
            if(out.transcript.size()+options.max_result_tokens>=runtime_.capacity())
                throw std::runtime_error("insufficient context for tool result");
            const bool reusable=spec.pure&&options.reuse_tool_results;
            const auto key=std::make_pair(call.name,reusable?Json(call.arguments).Dump():std::string());
            const auto previous=results.find(key);
            const bool hit=previous!=results.end();
            // The brace was selected at full depth. Its KV can be repaired
            // during I/O. A cached result provides no such waiting window.
            step=Step(out.transcript.back(),hit);
            double wait=0;
            Json value;
            if(hit){
                value=previous->second;++out.cache_hits;returned=Now();
                Event(AgentStage::RESULT_REASONING,AgentEventKind::StageChanged);
            }else{
                Event(AgentStage::TOOL_WAIT,AgentEventKind::ToolIssued,id);
                const auto issued=Now();
                value=Execute(call,spec,options.timeout_ms);
                returned=Now();wait=returned-issued;
                Event(AgentStage::RESULT_REASONING,AgentEventKind::ToolReturned,id);
                if(reusable&&value.Dump().size()<=65536)results.emplace(key,value);
            }
            ++out.calls;Observe();
            auto result=hooks_.format_result(call,value);
            if(result.empty()||result.size()>options.max_result_tokens)throw std::runtime_error("invalid tool result size");
            out.result_tokens+=unsigned(result.size());
            out.transcript.insert(out.transcript.end(),result.begin(),result.end());
            const auto barrier=Now();
            if(options.reuse_prefix)CheckHistory();
            const auto ready=Now();
            Trace("agent_tool",{{"call_id",id},{"name",call.name},{"result_tokens",int(result.size())},
                {"cache_hit",hit},{"wait_ms",wait},{"strict_ms",runtime_.selected_history()?0.0:ready-barrier},
                {"history_check_ms",ready-barrier},{"history_rebuilt",!options.reuse_prefix}});
            step=prefill(true);
        }
    }catch(...){closed_=true;running_=false;runtime_.Cancel();throw;}
}
void AgentLoop::Close(){
    if(running_)throw std::logic_error("agent turn in progress");
    if(closed_)return;
    closed_=true;
    if(turn_)Event(stage_,AgentEventKind::Close);
    else runtime_.Cancel();
}
} // namespace heteroloop
