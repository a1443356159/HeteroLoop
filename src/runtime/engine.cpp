#include "runtime/engine.h"
#include "runtime/r2_pipeline.h"
#include <algorithm>
#include <chrono>
#include <cmath>

namespace heteroloop {
// Debt ids and session graph ids start at 1. Cancellation of a background
// job must never revoke an unrelated suspended foreground transaction.
static uint64_t SecondaryId(uint64_t debt_id){return (uint64_t{1}<<63)|debt_id;}
RuntimeConfig HeteroLoopRuntime::Normalize(RuntimeConfig c) {
    const FeatureFlags defaults;
    // Preserve the old embedding API, per field; new code should use c.policy.
    if(c.flags.adaptive_depth!=defaults.adaptive_depth)c.policy.adaptive_depth=c.flags.adaptive_depth;
    if(c.flags.demand_admission!=defaults.demand_admission)c.policy.demand_admission=c.flags.demand_admission;
    if(c.flags.resource_admission!=defaults.resource_admission)c.policy.resource_admission=c.flags.resource_admission;
    if(c.flags.hetero_repair!=defaults.hetero_repair)c.policy.hetero_repair=c.flags.hetero_repair;
    if(c.flags.htp_full!=defaults.htp_full)c.policy.htp_full=c.flags.htp_full;
    if(c.flags.profile_only!=defaults.profile_only)c.policy.profile_only=c.flags.profile_only;
    c.policy.allow_b8=c.policy.allow_b8||c.allow_b8;c.policy.Validate();c.flags=c.policy.Flags();c.allow_b8=c.policy.allow_b8;
    c.token_exit.Validate();
    if(c.select_history&&!c.consumer)throw std::invalid_argument("history selector requires a consumer policy");
    if(c.consumer){
        c.consumer->Validate();
        if(c.consumer->selected_history()&&(!c.token_exit.enabled||c.token_exit.min_depth<2||
           c.token_exit.history_repair!="incremental"||c.policy.barrier_mode_override!="auto"||
           c.policy.affinity_mode=="gpu_only"||!c.flags.hetero_repair||c.policy.timing_policy!="demand_aware"))
            throw std::invalid_argument("selected lookahead requires adaptive R2+, primary demand-aware recovery and auto history");
        if(c.consumer->lookahead&&c.select_history)throw std::invalid_argument("conflicting KV selectors");
        if(c.policy.barrier_mode_override=="best_available")
            throw std::invalid_argument("consumer recovery requires bounded or strict reads");
    }
    if(c.forecast_chunk&&!c.token_exit.joint_scheduling)throw std::invalid_argument("chunk forecast requires joint scheduling");
    if(c.token_exit.enabled&&(!c.policy.adaptive_depth||c.policy.fixed_output_depth||c.policy.htp_full))throw std::invalid_argument("token exit requires adaptive custom policy without a fixed depth");
    if(c.token_exit.enabled&&c.token_exit.min_depth==1&&!c.policy.allow_r1_exit)throw std::invalid_argument("R1 token exit requires allow_r1_exit");
    return c;
}
HeteroLoopRuntime::HeteroLoopRuntime(Profile p,std::unique_ptr<ExecutionBackend> htp,std::unique_ptr<ExecutionBackend> gpu,RuntimeConfig config)
    :profile_(p),config_(Normalize(config)),coordinator_thread_(std::this_thread::get_id()),memory_(config.physical_memory?config.physical_memory:std::make_shared<PhysicalMemoryLedger>(config.mem_available,4*1024*MiB,uint64_t(config_.policy.mem_floor_mib)*MiB)),coordinator_(p,config_.policy,gpu&&gpu->produces_reference()) {
    try {
        if(!htp||!gpu||htp->reference_domain()!=gpu->reference_domain())throw std::invalid_argument("paired backend reference domain mismatch");
        const auto & layout=profile_.layout();
        if(config_.consumer){
            if(layout.segmented())throw std::invalid_argument("KV consumers require per-loop Ouro");
            remaining_=config_.consumer->budget;
            if(config_.consumer->lookahead){
                if(config_.consumer->lookahead->projection!=JointProjection::Compact&&htp->reference_domain()!=ReferenceDomain::CUDA)
                    throw std::invalid_argument("wide joint projections require CUDA");
                // CUDA pairing imports two independently stamped read sets.
                // Enable the manager's resident-row path for every live entry point.
                if(htp->reference_domain()==ReferenceDomain::CUDA){
                    config_.reuse_snapshot_rows=true;
                    config_.capture_device_snapshots=true;
                }
                auto lease=memory_->Reserve("lookahead.sketch",64*1024+uint64_t(config_.consumer->lookahead->window)*1152);
                if(!lease)throw std::runtime_error("RESOURCE_EXHAUSTED");
                resident_.push_back(*lease);
            }
            if(config_.telemetry)config_.telemetry->Emit("consumer_config",0,config_.consumer->ToJson().object());
        }
        if(!(htp->layout()==layout)||!(gpu->layout()==layout))throw std::invalid_argument("model/profile geometry mismatch");
        if(config_.token_exit.enabled&&(layout.segmented()!=(config_.token_exit.signals=="latent")||
           config_.token_exit.min_depth>layout.loops))throw std::invalid_argument("incompatible exit signals or loop budget");
        if(layout.segmented()&&(config_.policy.fixed_output_depth>layout.loops||
           config_.token_exit.history_repair!="incremental"||
           (config_.policy.barrier_mode_override!="auto"&&config_.policy.barrier_mode_override!="strict")))
            throw std::invalid_argument("segmented execution requires incremental native recovery");
        if(config_.telemetry)config_.telemetry->Emit("runtime_contract",0,{{"reference_domain",ReferenceDomainName(htp->reference_domain())},{"secondary_reference",gpu->produces_reference()},
            {"execution_mode",config_.token_exit.enabled?"token_confidence":"planned_depth"},
            {"chunk_router_active",config_.token_exit.enabled?config_.token_exit.chunk_router:config_.policy.adaptive_depth&&!config_.policy.fixed_output_depth}});
        if(config_.telemetry)config_.telemetry->Emit("policy_config",0,config_.policy.ToJson().object());
        if(config_.telemetry&&config_.token_exit.enabled)config_.telemetry->Emit("token_exit_config",0,config_.token_exit.ToJson().object());
        const auto kv_bytes=layout.bytes(config.capacity,config.words_per_layer);
        if(config_.telemetry)config_.telemetry->Emit("model_layout",0,{
            {"prelude",int(layout.prelude)},{"core",int(layout.core)},{"coda",int(layout.coda)},
            {"loops",int(layout.loops)},{"cache",layout.last()?"last_loop":"per_loop"},
            {"checkpoint_words",int(layout.checkpoint_words())},{"kv_bytes",double(kv_bytes)}});
        for(const auto & entry:{std::pair<std::string,uint64_t>{"kv.master",kv_bytes},{"hidden.pool",config.hidden_pool_bytes}}) {
            auto lease=memory_->Reserve(entry.first,entry.second);if(!lease)throw std::runtime_error("RESOURCE_EXHAUSTED");resident_.push_back(*lease);
        }
        kv_=std::make_unique<KvManager>(config.capacity,config.words_per_layer,
            config_.capture_device_snapshots||layout.segmented()?memory_:nullptr,64,htp->reference_domain(),layout,config_.reuse_snapshot_rows,selected_history());
        pool_=std::make_unique<HiddenStatePool>(config.hidden_pool_bytes,layout.checkpoint_words()*sizeof(float));
        htp_=std::make_unique<HtpOwner>(std::move(htp),*kv_);
        gpu_=std::make_unique<AdrenoWorker>(std::move(gpu),*htp_,*pool_,8,config_.policy);
        session_=std::make_unique<InferenceSession>(*htp_,*kv_,config_.policy,memory_);
    }catch(...){
        gpu_.reset();htp_.reset();pool_.reset();kv_.reset();
        for(auto l:resident_)memory_->Release(l,true);
        resident_.clear();throw;
    }
}
HeteroLoopRuntime::~HeteroLoopRuntime() {
    cancelled_=true;kv_->Close();session_->Cancel();
    if(pending_)gpu_->Cancel(SecondaryId(pending_->job));
    PollCompletion(true);
    gpu_.reset(); // drain/fence GPU and its owner completions before destroying the owner
    for(const auto & c:checkpoints_)pool_->Release(c.second.lease);
    htp_.reset();session_.reset();pool_.reset();kv_.reset();
    for(auto l:resident_)memory_->Release(l,true);
}
void HeteroLoopRuntime::CheckCoordinator() const {if(std::this_thread::get_id()!=coordinator_thread_)throw std::logic_error("coordinator writer thread");}
unsigned HeteroLoopRuntime::pending_debt() const {
    CheckCoordinator();
    if(!profile_.layout().segmented())return coordinator_.debt.pending_rounds();
    // Overwriting shared KV can reopen positions that originally exited at
    // full depth, including positions with no entry in the original debt queue.
    const auto s=kv_->AcquireSnapshot();unsigned n=0;
    for(unsigned i=0;i<s.length;++i)n+=s.layout.loops-s.modules[i].ready;
    return n;
}
Features HeteroLoopRuntime::LatestFeatures() const {
    CheckCoordinator();const auto s=kv_->AcquireSnapshot();
    if(latest_features_&&features_epoch_==s.prefix_epoch&&latest_features_->observed_position<s.length)return *latest_features_;
    return {};
}
unsigned HeteroLoopRuntime::recovery_depth() const {
    CheckCoordinator();
    const auto ceiling=config_.consumer?config_.consumer->max_target_depth:max_depth();
    if(config_.token_exit.enabled){
        if(coordinator_.agent.stage()==AgentStage::TOOL_CALL)return std::min(ceiling,config_.token_exit.tool_call_kv_depth);
        if(coordinator_.agent.stage()==AgentStage::FINAL_RESPONSE)return std::min(ceiling,config_.token_exit.final_response_kv_depth);
    }
    return ceiling;
}
std::optional<uint64_t> HeteroLoopRuntime::joint_tool_window_us() const {
    CheckCoordinator();
    if(!config_.token_exit.joint_scheduling)return std::nullopt;
    if(coordinator_.agent.stage()!=AgentStage::TOOL_CALL||!chunk_.forecast())return 0;
    return uint64_t(chunk_.forecast()->predicted_tool_window_ms*1000);
}
unsigned HeteroLoopRuntime::AlignPrompt(const std::string & session,const std::vector<int32_t> & prompt,bool reuse){
    CheckCoordinator();
    if(cancelled_||session.empty()||(!tokens_.empty()&&session_id_!=session)||
       coordinator_.agent.stage()==AgentStage::TOOL_WAIT)throw std::logic_error("invalid prompt boundary");
    if(prompt.empty()||prompt.size()>config_.capacity)throw std::invalid_argument("invalid prompt length");
    if(gate_)gate_->revoked->store(true);
    PollCompletion(true);
    unsigned keep=0;
    htp_->Control([&](KvManager & kv){keep=kv.RetainPrompt(prompt,reuse);}).get();
    if(keep<tokens_.size())session_->DiscardOldReceipts();
    tokens_.resize(keep);
    // No provisional repair, confidence observation or prediction from the
    // discarded suffix can cross into another turn. Device weights stay hot.
    TrimCheckpoints(true);coordinator_.RestartPrompt();chunk_={};lookahead_={};
    latest_features_.reset();features_epoch_=0;queued_targets_.clear();waiting_read_.reset();future_deep_=false;
    return keep;
}
EventDisposition HeteroLoopRuntime::SubmitAgentEvent(const AgentEvent & e,bool defer_tool_tick) {
    CheckCoordinator();
    const auto old_stage=coordinator_.agent.stage();
    if(cancelled_&&e.kind==AgentEventKind::StartRequest)return EventDisposition::Stale;
    auto status=coordinator_.agent.SubmitAgentEvent(e,now_);if(status!=EventDisposition::Accepted)return status;
    session_id_=e.session_id;
    if(config_.consumer&&e.kind==AgentEventKind::StartRequest){
        if(gate_)gate_->revoked->store(true);
        PollCompletion(true);queued_targets_.clear();
        remaining_=config_.consumer->budget;optional_exhausted_=false;lookahead_={};
        if(config_.telemetry)config_.telemetry->Emit("consumer_turn",e.monotonic_us/1000.0,{{"session",session_id_},
            {"turn",double(e.turn_id)},{"rounds",int(remaining_.rounds)},{"service_ms",remaining_.service_ms}});
    }
    if(old_stage!=e.stage||e.kind==AgentEventKind::StartRequest){
        // Replan unsent work against the new reader and deadline. A graph
        // already executing still drains through the normal completion path.
        if(gate_)gate_->revoked->store(true);
        chunk_={};waiting_read_.reset();future_deep_=false;
    }
    if(e.kind==AgentEventKind::Cancel||e.kind==AgentEventKind::Close){Cancel();return status;}
    const bool deep=e.stage==AgentStage::PLANNING||e.stage==AgentStage::RESULT_REASONING||e.stage==AgentStage::TOOL_WAIT;
    coordinator_.debt.SetDemand(config_.policy.timing_policy!="demand_aware"||!config_.flags.demand_admission||deep);
    if(deep)coordinator_.debt.RequireStrict();
    if(config_.telemetry)config_.telemetry->Emit("stage_budget",e.monotonic_us/1000.0,{
        {"stage",int(e.stage)},{"optional_kv_depth",int(recovery_depth())},
        {"remaining_window_ms",coordinator_.agent.RemainingWindowMs(e.monotonic_us/1000.0)},
        {"early_tool_return",e.kind==AgentEventKind::ToolReturned&&coordinator_.agent.early_tool_return()}});
    // Start the actual tool before preparing optional recovery snapshots.
    const auto at=std::max(now_,e.monotonic_us/1000.0);
    if(defer_tool_tick&&e.kind==AgentEventKind::ToolIssued)now_=at;
    else Tick(at,true);
    return status;
}
StagedResult HeteroLoopRuntime::ProbeReference(int32_t token) {
    return Probe(token,{});
}
StagedResult HeteroLoopRuntime::PreviewMixed(int32_t token,uint64_t epoch){
    return Probe(token,epoch);
}
StagedResult HeteroLoopRuntime::Probe(int32_t token,std::optional<uint64_t> mixed_epoch) {
    CheckCoordinator();PollCompletion();StagedResult unavailable;
    unavailable.reference_domain=kv_->reference_domain();unavailable.status=BackendStatus::UNAVAILABLE;
    if(cancelled_||config_.flags.profile_only||!device_admission_open_||memory_->urgent()||coordinator_.qos.tier()==QoS::URGENT)return unavailable;
    const auto s=kv_->AcquireSnapshot();if(s.length>=config_.capacity)return unavailable;
    ReadContract read;read.end=s.length;read.round=max_depth();read.prefix_epoch=s.prefix_epoch;
    GraphRequest request;request.id=++next_job_;request.begin=s.length;request.end=s.length+1;
    request.r_end=max_depth();request.tokens={token};request.device_generation=htp_->generation();ConfigureGraph(request,config_.policy);
    auto strict_policy=config_.policy;strict_policy.barrier_mode_override="strict";
    KvReadView view;
    if(mixed_epoch){
        if(pending_||htp_pending_||s.layout.segmented())return unavailable;
        view.request=kv_->PreparePreview(std::move(request),*mixed_epoch);
    }else if(s.layout.segmented()){
        if(s.full_output_prefix!=s.length)return unavailable;
        view.request=kv_->PrepareModule(std::move(request),ModuleTask::Decode);
        if(view.request&&view.request->snapshot.commit_seq!=s.commit_seq){kv_->Cancel(*view.request);return unavailable;}
    }else if(kv_->HasNativeStorage()){
        // Verification needs every physical row, including device hits.
        // Only the primary owner may export them; normal decode stays resident.
        htp_->Control([&](KvManager & kv){view=kv.AcquireRead(std::move(request),read,strict_policy,false);}).get();
    }else view=kv_->AcquireRead(std::move(request),read,strict_policy,false);
    if(!view.request)return unavailable;
    struct Cancel {KvManager & kv;GraphRequest request;~Cancel(){kv.Cancel(request);}} cancel{*kv_,*view.request};
    auto result=htp_->Submit(std::move(*view.request)).get();
    result.hidden.clear();result.slices.clear();
    if(mixed_epoch)result.exact_dependency=false;
    return result;
}
std::vector<KvTarget> HeteroLoopRuntime::ConsumerTargets(const Snapshot & s,unsigned depth,bool background,double probability) const {
    if(background&&config_.consumer->lookahead&&coordinator_.agent.stage()!=AgentStage::TOOL_WAIT){
        const auto hit=lookahead_.Predict(*config_.consumer->lookahead,s);
        if(!hit||depth!=4)return {};
        return {{hit->position,depth}};
    }
    Features previous;
    if(latest_features_&&features_epoch_==s.prefix_epoch&&latest_features_->observed_position<s.length)
        previous=*latest_features_;
    const KvConsumerSignals signals{s.length,std::min(depth,config_.consumer->max_target_depth),coordinator_.agent.stage(),qos(),background,
        s.exact_prefix,previous,probability,coordinator_.agent.RemainingWindowMs(now_),remaining_};
    return SelectKvTargets(*config_.consumer,signals,config_.select_history);
}
void HeteroLoopRuntime::ReserveOptional(unsigned n,double ms,const char * lane){
    remaining_.Reserve(n,ms);work_.optional_reserved+=n;work_.optional_predicted_ms+=ms;
    if(config_.telemetry)config_.telemetry->Emit("consumer_reserve",now_,{{"lane",lane},
        {"rounds",int(n)},{"predicted_ms",ms},{"rounds_left",int(remaining_.rounds)},{"ms_left",remaining_.service_ms}});
}
void HeteroLoopRuntime::SettleOptional(double predicted,const StagedResult & result){
    remaining_.Settle(predicted,result.backend_wall_ms);
    if(std::isfinite(result.backend_wall_ms)&&result.backend_wall_ms>=0)work_.optional_backend_ms+=result.backend_wall_ms;
    if(config_.telemetry)config_.telemetry->Emit("consumer_settle",now_,{{"predicted_ms",predicted},
        {"backend_ms",std::isfinite(result.backend_wall_ms)?Json(result.backend_wall_ms):Json()},
        {"rounds_left",int(remaining_.rounds)},{"ms_left",remaining_.service_ms}});
}
ChunkEstimate HeteroLoopRuntime::EstimateChunk(const Snapshot & s,const RouterInput & input) const {
    ChunkContext ctx;
    ctx.stage=input.stage;
    ctx.resources=ResourceContext(now_,s.length);
    ctx.sparse_selection=config_.consumer&&(config_.consumer->dependencies.truncated()||
        config_.consumer->max_target_depth<max_depth()||config_.select_history);
    if(config_.forecast_chunk){
        ChunkSignals signals;
        signals.position=s.length;signals.stage=input.stage;signals.exact_prefix=s.exact_prefix;
        signals.layout=s.layout;signals.full_output_prefix=s.layout.segmented()?s.full_output_prefix:s.exact_prefix[max_depth()-1];
        signals.qos=ctx.resources.qos;signals.evidence_known=ctx.resources.probe_known;
        signals.rho_htp=std::isfinite(rho_htp_)&&rho_htp_>0?rho_htp_:1;
        if(latest_features_&&features_epoch_==s.prefix_epoch&&latest_features_->observed_position<s.length)
            signals.previous=*latest_features_;
        ctx.forecast=config_.forecast_chunk(signals);
    }else{
        ctx.forecast.future_demand_probability=input.future_demand_probability;
        if(input.stage==AgentStage::TOOL_CALL)
            ctx.forecast.predicted_tool_window_ms=config_.token_exit.predicted_tool_window_ms;
    }
    ctx.recovery_busy=gate_||waiting_read_||!queued_targets_.empty();
    ctx.full_history_on_gap=config_.token_exit.history_repair!="incremental";
    ctx.resources.secondary_available=!gpu_->circuit_open();
    ctx.secondary_delay_ms=std::max(0.0,next_gpu_ms_-now_);
    if(ctx.resources.qos==QoS::YELLOW&&!ctx.resources.probe_known)
        ctx.optional_delay_ms=std::max(0.0,next_optional_ms_-now_);
    ctx.free_checkpoints=pool_->Counts()[static_cast<size_t>(LeaseState::Free)];
    ctx.resume_depth.resize(s.length);
    for(const auto & c:checkpoints_)if(c.first<s.length)ctx.resume_depth[c.first]=ResumeDepth(s,c.first);
    return coordinator_.EstimateChunk(s,ctx);
}
void HeteroLoopRuntime::TraceChunk(const ChunkEstimate & e,const RouterInput & in,unsigned first,unsigned actual) const {
    Json::Array candidates;
    for(unsigned d=config_.token_exit.min_depth;d<=max_depth();++d){
        const auto & c=e.costs[d-1];
        candidates.emplace_back(Json::Object{
            {"depth",int(d)},{"eligible",d>=chunk_.eligible_floor()},{"decode_ms",c.decode_ms},{"depth_profiled",c.depth_profiled},
            {"mandatory_rounds",int(c.mandatory_rounds)},{"mandatory_ms",c.mandatory_ms},
            {"future_rounds",int(c.future_rounds)},{"replay_rounds",int(c.replay_rounds)},
            {"future_ms",c.future_ms},{"masked_ms",c.masked_ms},{"window_reason",c.window_reason},
            {"primary_batches",int(c.primary_batches)},{"secondary_batches",int(c.secondary_batches)},
            {"expected_stall_ms",c.expected_stall_ms},{"risk_ms",c.risk_ms},{"score_ms",c.score_ms}});
    }
    config_.telemetry->Emit("chunk_plan",now_,{
        {"session",session_id_},{"position",int(in.position)},{"stage",int(in.stage)},
        {"forecast_source",config_.forecast_chunk?"callback":"stage_hint"},
        {"optional_rounds_left",config_.consumer?Json(int(remaining_.rounds)):Json()},
        {"optional_ms_left",config_.consumer?Json(remaining_.service_ms):Json()},
        {"future_demand_probability",e.forecast.future_demand_probability},
        {"predicted_tool_window_ms",e.forecast.predicted_tool_window_ms},{"budget_ms",e.budget_ms},
        {"exit_risk_supplied",bool(e.forecast.exit_risk)},{"pending_rounds",int(in.pending_debt)},
        {"closure_rounds",int(e.closure_rounds)},{"resource_qos",int(in.qos)},{"qos_reason",qos_reason()},
        {"evidence_known",coordinator_.qos.evidence_known()},{"primary_inflation",e.inflation},
        {"cost_calibrated",false},{"quality_calibrated",false},{"candidates",std::move(candidates)},
        {"default_depth",int(first)},{"actual_depth",int(actual)},{"guard_escalated",actual>first}});
}
unsigned HeteroLoopRuntime::PrefillWidth(unsigned remaining,unsigned limit) const {
    CheckCoordinator();
    const bool cuda=kv_->reference_domain()==ReferenceDomain::CUDA;
    if(!limit||limit>(cuda?128u:4u))throw std::invalid_argument("prefill batch outside device limits");
    if(!remaining)return 0;
    if(profile_.layout().segmented()||qos()>=QoS::RED)return 1;
    const auto b=std::min(limit,remaining);
    return !cuda&&b==3?2:b;
}
StepOutput HeteroLoopRuntime::Prefill(const std::vector<int32_t> & inputs){
    CheckCoordinator();PollCompletion();
    if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
    const auto s=kv_->AcquireSnapshot();
    const auto n=unsigned(inputs.size());
    const auto stage=coordinator_.agent.stage();
    if(s.layout.segmented()||inputs.empty()||inputs.size()>config_.capacity-s.length||
       PrefillWidth(n,n)!=n||(stage!=AgentStage::PLANNING&&stage!=AgentStage::RESULT_REASONING))
        throw std::invalid_argument("invalid prompt span");
    if(!device_admission_open_||memory_->urgent()||qos()==QoS::URGENT||config_.flags.profile_only)
        return {StepStatus::Blocked,0,0,{}};
    GraphRequest r;r.id=++next_job_;r.prefill=true;r.tokens=inputs;r.begin=s.length;r.end=s.length+n;
    r.device_generation=htp_->generation();r.snapshot.reference_domain=s.reference_domain;
    r.export_hidden=false;ConfigureGraph(r,config_.policy);
    ReadContract read;read.end=s.length;read.round=kRounds;read.prefix_epoch=s.prefix_epoch;
    auto strict=config_.policy;strict.allow_calibrated_gpu_strict=false;
    if(selected_history())read.mode=ReadMode::SELECTED_HISTORY;
    else strict.barrier_mode_override="strict";
    // Allow for the returned FP16 planes, bulk transfer scratch and a single vocabulary projection.
    static std::atomic<uint64_t> serial{0};
    auto lease=memory_->Reserve("prefill.staging."+std::to_string(++serial),
        (kv_->HasNativeStorage()?4:uint64_t(n)+4)*MiB);
    if(!lease)return {StepStatus::Blocked,0,0,{}};
    auto charge=std::shared_ptr<void>(new MemoryLease(*lease),[mem=memory_](void * p){
        auto * l=static_cast<MemoryLease *>(p);mem->Release(*l,true);delete l;
    });
    const auto prep=std::chrono::steady_clock::now();
    auto view=kv_->AcquireRead(std::move(r),read,strict,true);
    const double prepare_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-prep).count();
    if(!view.request)return {StepStatus::Blocked,0,0,{}};
    struct Cancel {KvManager & kv;const GraphRequest & r;~Cancel(){kv.Cancel(r);}} cancel{*kv_,*view.request};
    auto x=htp_->Submit(*view.request).get();
    if(x.status!=BackendStatus::OK||x.logits.empty()||
       !std::all_of(x.logits.begin(),x.logits.end(),[](float f){return std::isfinite(f);}))
        return {StepStatus::Error,0,0,{}};
    const int32_t next=int32_t(std::max_element(x.logits.begin(),x.logits.end())-x.logits.begin());
    // Move the large staging buffer through the normal publication channel.
    StagedResult payload;payload.request=x.request;payload.slices=std::move(x.slices);
    payload.device_published=x.device_published;
    const bool packed=bool(x.packed_prefill);
    payload.packed_prefill=std::move(x.packed_prefill);payload.packed_words=x.packed_words;x.packed_words=0;
    payload.status=x.status;payload.numeric=x.numeric;payload.reference_domain=x.reference_domain;
    payload.staging_visible=x.staging_visible;
    const auto publish=std::chrono::steady_clock::now();
    if(htp_->Commit(std::move(payload)).get()!=CommitStatus::Committed)return {StepStatus::Error,0,0,{}};
    x.publish_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-publish).count();
    x.prepare_ms+=prepare_ms;
    const auto seq=kv_->Receipt(*view.request).value().commit_seq;
    x.request.snapshot_rows.reset();x.request.snapshot_slices.reset();x.request.snapshot_reservation.reset();
    x.request.kv_transaction.reset();x.host_reservation=std::move(charge);
    tokens_.insert(tokens_.end(),inputs.begin(),inputs.end());chunk_={};latest_features_.reset();
    work_.foreground+=n*kRounds;work_.committed_foreground+=n*kRounds;
    if(config_.telemetry)config_.telemetry->Emit("prefill_batch",now_,{{"begin",int(s.length)},{"tokens",int(n)},
        {"depth",int(kRounds)},{"packed",packed},{"native_append",x.device_published},
        {"graph_ms",x.graph_compute_ms},{"backend_ms",x.backend_wall_ms},
        {"readback_ms",x.readback_ms},{"import_ms",x.import_ms},{"workspace_ms",x.workspace_ms}});
    return {StepStatus::Produced,next,seq,std::move(x)};
}
StepOutput HeteroLoopRuntime::AdvanceStep(int32_t token,RouterInput input,const KvConsumerDemand * demand) {
    CheckCoordinator();PollCompletion();
    if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
    if(config_.flags.profile_only)return {StepStatus::Blocked,0,0,{}};
    if(!device_admission_open_||memory_->urgent()||coordinator_.qos.tier()==QoS::URGENT)return {StepStatus::Blocked,0,0,{}};
    auto s=kv_->AcquireSnapshot();
    if(s.length>=config_.capacity||coordinator_.agent.stage()==AgentStage::TOOL_WAIT)return {StepStatus::Blocked,0,0,{}};
    if(demand&&selected_history())throw std::invalid_argument("explicit demand conflicts with selected lookahead");
    if(demand){
        if(demand->owner!=s.owner||demand->epoch!=s.prefix_epoch||demand->end!=s.length)
            return {StepStatus::Blocked,0,0,{}};
        if(s.layout.segmented())throw std::invalid_argument("explicit KV consumer requires per-loop Ouro");
        (void)KvRecoveryPlanner::Plan(s,demand->targets,config_.policy.max_span_len,demand->dependencies);
    }
    input.position=s.length;input.stage=coordinator_.agent.stage();input.qos=coordinator_.qos.tier();input.pending_debt=pending_debt();
    if(!input.features.valid)input.features=LatestFeatures();
    if(!config_.token_exit.joint_scheduling)
        future_deep_=input.future_demand_probability>=config_.policy.future_demand_threshold;
    const bool token_exit=config_.token_exit.enabled;
    const bool protected_stage=config_.policy.stage_prior_enabled&&(input.stage==AgentStage::PLANNING||input.stage==AgentStage::RESULT_REASONING);
    auto step_policy=config_.token_exit;
    // Explicit protocol fields do not train the calm/danger state of the
    // next free-form chunk. Their mandatory depth is unrelated to confidence.
    const bool guarded=token_exit&&step_policy.chunk_router&&!input.protect_output;
    auto proposal=chunk_;
    const bool force_full=protected_stage||input.protect_output;
    std::optional<ChunkEstimate> joint;
    if(guarded){
        if(step_policy.joint_scheduling&&input.has_cost_estimate)throw std::invalid_argument("conflicting chunk cost sources");
        if(step_policy.joint_scheduling&&!force_full&&proposal.AtBoundary(input,config_.policy))
            joint=EstimateChunk(s,input);
        step_policy.min_depth=proposal.Plan(input,step_policy.min_depth,config_.policy,joint?&*joint:nullptr,max_depth());
        if(proposal.forecast())input.future_demand_probability=proposal.forecast()->future_demand_probability;
    }
    const bool modules=s.layout.segmented();
    auto decision=token_exit?ExitDecision{force_full?max_depth():step_policy.min_depth,max_depth(),false,input.stage!=AgentStage::TOOL_WAIT}:coordinator_.PlanStep(input,false);
    if(!decision.decode_allowed)return {StepStatus::Blocked,0,0,{}};
    if(modules){
        decision.target_kv_depth=max_depth();
        decision.target_out_depth=std::min(max_depth(),decision.target_out_depth);
        // Only the explicitly guarded/fixed path may consume mixed readouts.
        bool require_full=force_full||decision.target_out_depth==max_depth();
        for(unsigned p=0;p<s.length;++p)require_full=require_full||!s.modules[p].output;
        if(require_full&&!EnsureOutputs(s.length,s.prefix_epoch))return {StepStatus::Blocked,0,0,{}};
    }
    const bool low_risk=input.stage!=AgentStage::PLANNING&&input.stage!=AgentStage::RESULT_REASONING&&
        !input.protect_output&&input.features.valid&&input.features.calibrated_low_risk&&!input.features.protected_slot&&
        GuardAllowsShallow(input.features,s.length,config_.policy);
    std::optional<KvConsumerDemand> automatic;
    if(config_.consumer&&s.length&&!demand&&!selected_history()){
        const auto depth=decision.target_out_depth;
        // Protected fields and current-token continuation always require the
        // native prefix. Never ask a predictor to grant this permission.
        if(!low_risk||token_exit||config_.policy.htp_full||config_.policy.barrier_mode_override=="strict")
            automatic.emplace(s,std::vector<KvTarget>{{s.length-1,depth}});
        else automatic.emplace(s,ConsumerTargets(s,depth,false,input.future_demand_probability),
                               config_.consumer->dependencies);
        demand=&*automatic;
    }
    auto mode=low_risk?ReadMode::BEST_AVAILABLE:ReadMode::STRICT_RECOVERY;
    if(selected_history()){
        mode=ReadMode::SELECTED_HISTORY;
        if(config_.telemetry)config_.telemetry->Emit("kv_consumer",now_,{{"end",int(s.length)},
            {"stage",int(input.stage)},{"round",int(decision.target_out_depth)},{"strict",false},
            {"dependency","selected"},{"source","token_guard"},{"calibrated",false},{"protected",force_full}});
    }
    if(demand&&s.length){
        const auto depth=decision.target_out_depth;
        const bool allow_mixed=demand->dependencies.truncated()&&low_risk&&!token_exit&&
            !config_.policy.htp_full&&config_.policy.barrier_mode_override!="strict";
        mode=ReadMode::STRICT_RECOVERY;
        if(allow_mixed){
            // Complete only selected rounds that this graph can consume.
            // No competing update may be in flight while materializing holes.
            if(!config_.consumer)PollCompletion(true);
            auto targets=demand->targets;
            for(auto & t:targets)t.round=std::min(t.round,depth);
            const bool ready=EnsureTargets(targets,s.prefix_epoch,demand->dependencies)&&
                             PrepareFallbacks(s.length,depth,s.prefix_epoch);
            if(!ready&&!config_.consumer)return {StepStatus::Blocked,0,0,{}};
            if(ready){
                ReadContract read;read.prefix_epoch=s.prefix_epoch;read.end=s.length;read.round=depth;
                read.mode=ReadMode::BOUNDED_APPROX;read.low_risk_calibrated=true;
                if(kv_->CheckRead(read,config_.policy).action==BarrierAction::Pass)mode=read.mode;
            }
        }
        // Protected or uncalibrated reads, a rejected bound, and guarded
        // token continuations always get native history for the required round.
        // Adaptive execution owns the initial Strict read as well as every
        // continuation. Its configured incremental/full/restart policy applies.
        if(mode==ReadMode::STRICT_RECOVERY&&!(automatic&&token_exit)&&s.exact_prefix[depth-1]<s.length&&
           !EnsureTargets({{s.length-1,depth}},s.prefix_epoch))
            return {StepStatus::Blocked,0,0,{}};
        if(config_.telemetry)config_.telemetry->Emit("kv_consumer",now_,{{"end",int(s.length)},
            {"source",!automatic?"explicit":input.protect_output?"protected":token_exit?"token_guard":"router"},
            {"stage",int(input.stage)},{"qos",int(input.qos)},{"calibrated",low_risk},
            {"fallback",allow_mixed&&mode==ReadMode::STRICT_RECOVERY},
            {"round",int(depth)},{"dependency",demand->dependencies.name()},
            {"target_count",int(demand->targets.size())},{"strict",mode==ReadMode::STRICT_RECOVERY}});
    }
    bool suspended=false,started=false;
    auto trace=[&](const StagedResult & result,const TokenExitDecision & d){
        if(d.reason!="history_not_ready_or_changed"){
            started=true;
            work_.foreground+=result.request.r_end-result.request.r_begin;
            if(result.request.modules){
                work_.prelude_calls+=result.request.r_begin==0;
                work_.coda_calls+=!result.output_kv.empty();
                work_.head_calls+=!result.logits.empty();
            }
            if(suspended){++work_.resumed;suspended=false;}
        }
        if(!config_.telemetry)return;
        auto finite=[](double v){return std::isfinite(v)?Json(v):Json();};const auto & f=result.features;
        config_.telemetry->Emit("token_exit_decision",now_,{{"position",int(result.request.begin)},
            {"session",session_id_},
            {"round_begin",int(result.request.r_begin)},{"depth",int(result.request.r_end)},{"exit",d.exit},{"reason",d.reason},
            {"entropy",finite(f.logits_entropy)},{"margin",finite(f.top1_top2_margin)},{"gate",finite(f.exit_gate_prob)},
            {"hidden_delta",finite(f.hidden_delta)},{"far_attention",finite(f.far_attention_mass)},
            {"graph_compute_ms_cumulative",result.graph_compute_ms},{"quality_calibrated",false},{"output_committed",false}});
    };
    auto restore=[&](const ReadContract & read){
        if(!read.end)return false;
        if(started){++work_.paused;suspended=true;}
        if(config_.consumer&&config_.telemetry)config_.telemetry->Emit("consumer_guard",now_,{
            {"end",int(read.end)},{"round",int(read.round)},{"continuation",started},{"strict",true}});
        return EnsureTargets({{read.end-1,read.round}},read.prefix_epoch);
    };
    auto admitted=[this]{return !cancelled_&&device_admission_open_&&!memory_->urgent()&&coordinator_.qos.tier()!=QoS::URGENT;};
    InferenceSession::R2Launch launch;
    const bool predicted=input.stage==AgentStage::TOOL_CALL||input.future_demand_probability>=config_.policy.future_demand_threshold;
    const bool can_preview=config_.consumer&&config_.consumer->lookahead&&(s.reference_domain==ReferenceDomain::CUDA?
        kv_->HasNativeStorage()&&config_.policy.affinity_mode!="gpu_only":
        gpu_->produces_reference()&&config_.policy.affinity_mode!="htp_only");
    if(selected_history()){
        // A final answer can escalate in this turn even with no handoff.
        // The current token's continuation can only see already published rows.
        if(can_preview&&!force_full&&decision.target_out_depth==2&&input.qos<QoS::RED&&
           remaining_.rounds>=config_.consumer->max_target_depth-2&&remaining_.service_ms>0&&!optional_exhausted_)
            launch=[this](const GraphRequest & r){return LaunchSelected(r);};
    }else if(can_preview&&config_.flags.hetero_repair&&
       (!demand||automatic)&&!force_full&&input.stage!=AgentStage::PLANNING&&input.stage!=AgentStage::RESULT_REASONING&&
       recovery_depth()==4&&decision.target_out_depth==2&&mode==ReadMode::STRICT_RECOVERY&&
       input.qos<QoS::RED&&remaining_.rounds>=2&&remaining_.service_ms>0&&config_.policy.timing_policy!="on_demand"&&
       (!config_.flags.demand_admission||predicted))
        launch=[this,horizon=input.steps_to_strict](const GraphRequest & r){return LaunchLookahead(r,horizon);};
    auto out=modules?session_->AdvanceModules({session_id_,s.prefix_epoch,s.length},token,decision.target_out_depth,
        force_full?TokenExitPolicy{}:step_policy,trace,admitted,restore):
        token_exit?session_->AdvanceAdaptiveStep({session_id_,s.prefix_epoch,s.length},token,step_policy,!force_full,trace,admitted,restore,launch):
        session_->AdvanceStep({session_id_,s.prefix_epoch,s.length},token,decision.target_out_depth,mode,
                              low_risk&&mode!=ReadMode::STRICT_RECOVERY,launch);
    if(out.status!=StepStatus::Produced)return out;
    if(input.protect_output)chunk_={};
    if(step_policy.joint_scheduling)
        future_deep_=input.future_demand_probability>=config_.policy.future_demand_threshold;
    if(!token_exit)(void)coordinator_.PlanStep(input);
    const auto actual_depth=out.result.request.r_end;
    unsigned native_depth=actual_depth;
    if(demand||selected_history()){
        const auto published=kv_->AcquireSnapshot();
        native_depth=0;
        while(native_depth<actual_depth&&strict_slot(published.slots[s.length][native_depth]))++native_depth;
        out.result.exact_dependency=native_depth==actual_depth;
    }
    if(guarded){
        const bool calm=!force_full&&CheckTokenConfidence(config_.token_exit,out.result.features,s.length,actual_depth).exit;
        proposal.Observe(actual_depth,calm,config_.policy);
        chunk_=proposal;
        if(config_.telemetry&&joint)TraceChunk(*joint,input,step_policy.min_depth,actual_depth);
        if(config_.telemetry)config_.telemetry->Emit("chunk_commit",now_,{
            {"session",session_id_},{"position",int(s.length)},{"chunk_begin",int(chunk_.begin())},
            {"stage",int(input.stage)},{"default_depth",int(step_policy.min_depth)},{"actual_depth",int(actual_depth)},
            {"protected",force_full},{"guard_escalated",!force_full&&actual_depth>step_policy.min_depth},
            {"cost_estimate_supplied",input.has_cost_estimate||bool(joint)},{"joint_chunk_active",bool(chunk_.forecast())},
            {"optional_kv_depth",int(recovery_depth())},
            {"quality_calibrated",false}});
    }
    if(!token_exit&&!modules)work_.foreground+=actual_depth;
    work_.committed_foreground+=actual_depth;
    if(token_exit&&config_.telemetry)config_.telemetry->Emit("token_output_commit",now_,{
        {"session",session_id_},{"position",int(s.length)},{"depth",int(actual_depth)},
        {"commit_seq",double(out.commit_seq)},{"next_token",int(out.next_token)},{"quality_calibrated",false},
        {"native_depth",int(native_depth)},{"selected_history",selected_history()}});
    latest_features_=out.result.features;features_epoch_=s.prefix_epoch;
    if(config_.telemetry){const auto & f=out.result.features;
        auto finite=[](double v){return std::isfinite(v)?Json(v):Json();};
        config_.telemetry->Emit("model_features",now_,{{"position",int(s.length)},{"computed_depth",int(f.computed_depth)},
            {"valid",f.valid},{"calibrated_low_risk",f.calibrated_low_risk},{"entropy",finite(f.logits_entropy)},
            {"margin",finite(f.top1_top2_margin)},{"exit_gate_prob",finite(f.exit_gate_prob)},
            {"far_attention_mass",finite(f.far_attention_mass)},{"router_feature_position",int(input.features.observed_position)},
            {"router_feature_valid",input.features.valid},{"output_depth",int(actual_depth)}});
    }
    tokens_.push_back(token);
    if(native_depth<max_depth()) {
        if(selected_history()){
            if(launch&&actual_depth==2&&native_depth==2){
                auto lease=pool_->Reserve(s.prefix_epoch);
                if(lease){
                    pool_->Write(*lease,out.result.hidden);
                    checkpoints_.emplace(s.length,Checkpoint{*lease,2,out.result.hidden.size(),out.commit_seq,s.prefix_epoch});
                }
            }
        }else if(native_depth<decision.target_kv_depth) {
            // A high-depth output using mixed history still has native debt.
            // Never tag the mixed final hidden with a shallower exact stamp.
            if(native_depth==actual_depth){
                auto lease=pool_->Reserve(s.prefix_epoch);if(lease){pool_->Write(*lease,out.result.hidden);checkpoints_.emplace(s.length,Checkpoint{*lease,actual_depth,out.result.hidden.size(),out.commit_seq,s.prefix_epoch});}
            }
            coordinator_.debt.Register(s.length,native_depth,decision.target_kv_depth,s.prefix_epoch,
                token_exit||native_depth!=actual_depth?ReadMode::STRICT_RECOVERY:mode,now_,now_+1000);
        }
        if(!modules&&actual_depth<max_depth()&&!out.result.request.device_append){
            const auto fallback=std::chrono::steady_clock::now();
            htp_->Control([p=s.length,d=actual_depth](KvManager & kv){
                for(unsigned q=d+1;q<=4;++q)if(!kv.Materialize(p,p+1,q))throw std::runtime_error("missing fallback source");
            }).get();
            out.result.decode.materialize=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-fallback).count();
        }
        if(selected_history())work_.fallback_copies+=max_depth()-actual_depth;
        coordinator_.debt.SetDemand(config_.policy.timing_policy!="demand_aware"||!config_.flags.demand_admission||input.stage!=AgentStage::FINAL_RESPONSE||future_deep_);
    }
    if(launch&&actual_depth==2&&native_depth==2){
        lookahead_.Observe(*config_.consumer->lookahead,s.length,s.prefix_epoch,out.commit_seq,
                           out.result.preview_q,out.result.preview_k);
        if(config_.telemetry)config_.telemetry->Emit("lookahead_observe",now_,{{"position",int(s.length)},
            {"query_dims",int(out.result.preview_q.size())},{"key_dims",int(out.result.preview_k.size())},
            {"version",double(out.commit_seq)}});
        if(s.reference_domain==ReferenceDomain::HEXAGON)Tick(now_,true);
    }
    if(config_.observe_decode)config_.observe_decode(out.result,decision.target_out_depth);
    if(config_.policy.timing_policy=="immediate"||config_.policy.timing_policy=="periodic"||config_.policy.timing_policy=="fixed_lag")Tick(now_,true);
    return out;
}
StagedResult HeteroLoopRuntime::LaunchSelected(const GraphRequest & current){
    const auto solo=[&]{return htp_->Submit(current).get();};
    const auto & s=current.snapshot;
    if(gate_||waiting_read_||pending_||htp_pending_||optional_exhausted_||!device_admission_open_||
       memory_->urgent()||s.exact_prefix[1]!=s.length)return solo();
    auto ctx=ResourceContext(now_,s.length);
    if(ctx.qos>=QoS::RED||(ctx.qos==QoS::YELLOW&&!ctx.probe_known&&now_<next_optional_ms_))return solo();
    const auto & policy=*config_.consumer->lookahead;
    const unsigned depth=std::min(config_.consumer->max_target_depth,recovery_depth());
    if(depth<3)return solo();
    auto ranked=lookahead_.Rank(policy,s);
    ranked.erase(std::remove_if(ranked.begin(),ranked.end(),[&](const LookaheadHit & h){
        return ResumeDepth(s,h.position)!=2;
    }),ranked.end());
    const unsigned limit=std::min({unsigned(ranked.size()),policy.max_paired_rows,
        config_.policy.span_coalescing?config_.policy.max_span_len:1u,remaining_.rounds/(depth-2)});
    if(!limit)return solo();
    ctx.secondary_available=false;ctx.deep_demand=true;ctx.joint_cuda=ctx.selected_cuda=true;
    ctx.joint_projection=policy.projection;ctx.resumable_tokens=limit;
    // Size admission by useful rows, charge traffic through the current context.
    RecoveryJob job;job.begin=s.length-limit;job.end=s.length;job.current_depth=2;
    job.target_depth=depth;job.prefix_epoch=s.prefix_epoch;
    const auto plan=coordinator_.PlanRecovery(job,ctx);
    const auto cost=plan.batch*(depth-2);
    if(plan.action!=Affinity::HTP_REPAIR||!plan.batch||plan.batch>limit||!remaining_.Fits(cost,plan.predicted_ms)){
        if(plan.budget_rejections)++work_.budget_holds;
        return solo();
    }
    const auto lease=memory_->Reserve("repair.selected",plan.staging_bytes);
    if(!lease)return solo();
    struct Release {PhysicalMemoryLedger & ledger;MemoryLease lease;~Release(){ledger.Release(lease,true);}} release{*memory_,*lease};
    const unsigned candidates=unsigned(ranked.size());
    ranked.resize(plan.batch);
    std::sort(ranked.begin(),ranked.end(),[](const auto & a,const auto & b){return a.position<b.position;});
    GraphRequest r;r.id=(uint64_t{1}<<62)|++next_job_;r.device_generation=htp_->generation();
    r.begin=ranked.front().position;r.end=ranked.back().position+1;r.r_begin=2;r.r_end=depth;
    r.recovery=r.skip_tok_embd=r.skip_lm_head=true;r.export_hidden=false;
    r.joint_projection=policy.projection;ConfigureGraph(r,config_.policy);
    std::vector<KvResumeBoundary> stamps;
    Json::Array positions,scores;
    for(const auto & hit:ranked){
        const auto & c=checkpoints_.at(hit.position);
        if(c.words!=s.layout.hidden)return solo();
        const auto h=pool_->Read(c.lease);
        r.hidden.insert(r.hidden.end(),h.begin(),h.begin()+c.words);
        r.selected.push_back(hit.position);stamps.push_back({hit.position,2,c.version,c.epoch});
        positions.emplace_back(int(hit.position));scores.emplace_back(hit.score);
    }
    const auto old=kv_->PrepareRecovery(std::move(r),stamps,true);
    struct Ticket {KvManager & kv;const GraphRequest & request;~Ticket(){kv.Cancel(request);}} ticket{*kv_,old};
    memory_->Fence(*lease);ReserveOptional(cost,plan.predicted_ms,"selected");
    auto pair=htp_->RunPairedR2(current,old);
    auto & x=pair.first;auto & y=pair.second;
    SettleOptional(plan.predicted_ms,x);
    if(ctx.qos==QoS::YELLOW&&!ctx.probe_known)next_optional_ms_=now_+config_.policy.yellow_batch_gap_ms;
    const bool ok=x.status==BackendStatus::OK&&y.status==BackendStatus::OK&&y.staging_visible&&
        htp_->Commit(std::move(y)).get()==CommitStatus::Committed;
    RecordRepair(old,false,false,ok);
    unsigned approximate=0;
    if(ok){
        const auto after=kv_->AcquireSnapshot();
        for(auto p:old.selected){
            approximate+=!strict_slot(after.slots[p][depth-1]);
            pool_->Release(checkpoints_.at(p).lease);checkpoints_.erase(p);
        }
        work_.truncated_rounds+=cost;work_.approximate_targets+=approximate;
    }
    if(config_.telemetry)config_.telemetry->Emit("selected_pair",now_,{{"current",int(s.length)},
        {"stage",int(coordinator_.agent.stage())},{"query_position",int(s.length-1)},{"depth",int(depth)},
        {"observations",int(ranked.front().observations)},{"candidates",int(candidates)},
        {"positions",std::move(positions)},{"scores",std::move(scores)},{"rows",int(plan.batch)},
        {"approximate",int(approximate)},{"committed",ok},{"graph_ms",x.graph_compute_ms}});
    if(!ok)throw std::runtime_error("selected KV transaction failed");
    return std::move(x);
}
StagedResult HeteroLoopRuntime::LaunchLookahead(const GraphRequest & current,unsigned steps_to_strict){
    const auto solo=[&]{return htp_->Submit(current).get();};
    const auto & s=current.snapshot;
    if(s.reference_domain!=ReferenceDomain::CUDA||!kv_->HasNativeStorage()||gate_||waiting_read_||
       !queued_targets_.empty()||optional_exhausted_||memory_->urgent()||!device_admission_open_)return solo();
    std::optional<LookaheadHit> below;
    const auto hit=lookahead_.Predict(*config_.consumer->lookahead,s,&below);
    if(!hit){
        if(below&&config_.telemetry)config_.telemetry->Emit("lookahead_hold",now_,{
            {"current",int(s.length)},{"target",int(below->position)},{"score",below->score},
            {"observations",int(below->observations)},{"reason","below_threshold"}});
        return solo();
    }
    // Full closure to hit->position necessarily includes this exact frontier.
    // Never skip a dependency, even when a later position scores much higher.
    auto ctx=ResourceContext(now_,s.length);
    if(ctx.qos>=QoS::RED||(ctx.qos==QoS::YELLOW&&!ctx.probe_known&&now_<next_optional_ms_))return solo();
    const auto projection=config_.consumer->lookahead->projection;
    const auto resource_cap=ctx.qos==QoS::YELLOW?(ctx.probe_known?2u:1u):kMaxWideRepairs;
    const auto limit=std::min({resource_cap,config_.consumer->lookahead->max_paired_rows,JointLimit(projection,config_.policy.max_gpu_batch),
        config_.policy.span_coalescing?config_.policy.max_span_len:1u,remaining_.rounds/2});
    const auto lookup=[&](unsigned pos)->std::optional<KvResumeBoundary>{
        const auto i=checkpoints_.find(pos);
        if(i==checkpoints_.end())return {};
        const auto & c=i->second;
        return KvResumeBoundary{pos,c.depth,c.version,c.epoch};
    };
    const auto gap=R2ReadySpan::LeadingR3(s,hit->position+1,remaining_.rounds,lookup);
    const auto span=R2ReadySpan::Inspect(s,hit->position+1,limit,lookup);
    const unsigned p=span.begin;
    if((!span.ready&&!gap)||!config_.policy.TimingReady(p,s.length,false,false,true))return solo();
    // Consuming every new H2 immediately starves wider batches. Bound
    // intentional deferral by head age, never by a future token's contents.
    const bool collect=config_.policy.timing_policy!="immediate"&&s.length-p<limit;
    const unsigned width=gap?std::min({gap,limit,kMaxJointRepairs}):span.Width(limit,steps_to_strict,collect);
    if(!width){
        if(config_.telemetry)config_.telemetry->Emit("lookahead_collect",now_,{
            {"current",int(s.length)},{"frontier",int(p)},{"ready",int(span.ready)},
            {"limit",int(limit)},{"steps_to_strict",int(steps_to_strict)}});
        return solo();
    }
    // An R3 exit leaves a different frontier for R4. Spend at most one
    // additional standalone launch this step to unblock future joint graphs.
    // The pending foreground ticket reads only R1/R2 and stays valid.
    ctx.strict=true;ctx.secondary_available=false;ctx.resumable_tokens=width;ctx.deep_demand=true;ctx.joint_cuda=!gap;
    if(!gap)ctx.joint_projection=projection;
    RecoveryJob job;job.begin=p;job.end=p+width;job.prefix_epoch=s.prefix_epoch;job.current_depth=gap?3:2;job.target_depth=4;
    const auto plan=coordinator_.PlanRecovery(job,ctx);
    if(config_.telemetry)config_.telemetry->Emit("lookahead_plan",now_,{
        {"current",int(s.length)},{"target",int(hit->position)},{"score",hit->score},{"observations",int(hit->observations)},
        {"frontier",int(p)},{"ready",int(width)},{"leading_r3",int(gap)},{"queued",int(s.length-p)},{"admitted",plan.action==Affinity::HTP_REPAIR?int(plan.batch):0},
        {"reason",plan.reason},{"predicted_ms",plan.predicted_ms},{"resource_qos",int(ctx.qos)}});
    const auto cost=plan.batch*(4-job.current_depth);
    if(plan.action!=Affinity::HTP_REPAIR||!plan.batch||plan.batch>width||!remaining_.Fits(cost,plan.predicted_ms)){
        if(plan.budget_rejections)++work_.budget_holds;
        return solo();
    }
    auto r=RepairRequest(p,p+plan.batch,4);
    if(!r.recovery||r.r_begin!=job.current_depth)return solo();
    if(!gap)r.joint_projection=projection;
    r.export_hidden=false;r.id|=uint64_t{1}<<62;
    const auto lease=memory_->Reserve("repair.paired",plan.staging_bytes);
    if(!lease)return solo();
    struct Release {PhysicalMemoryLedger & ledger;MemoryLease lease;~Release(){ledger.Release(lease,true);}} release{*memory_,*lease};
    const auto old=PrepareRequest(std::move(r),true);
    struct Ticket {KvManager & kv;const GraphRequest & request;~Ticket(){kv.Cancel(request);}} ticket{*kv_,old};
    memory_->Fence(*lease);
    ReserveOptional(cost,plan.predicted_ms,gap?"align_r4":"paired");
    std::pair<StagedResult,StagedResult> pair;
    if(gap)pair.second=htp_->Submit(old).get();
    else pair=htp_->RunPairedR2(current,old);
    auto & x=pair.first;auto & y=pair.second;
    // Charge the entire shared graph conservatively, never a guessed marginal cost.
    SettleOptional(plan.predicted_ms,gap?y:x);
    if(!ctx.probe_known&&ctx.qos==QoS::YELLOW)next_optional_ms_=now_+config_.policy.yellow_batch_gap_ms;
    bool exact=false;
    const bool ok=(gap||x.status==BackendStatus::OK)&&y.status==BackendStatus::OK&&y.staging_visible&&
        htp_->Commit(y).get()==CommitStatus::Committed&&AcceptRepair(y.request,y.hidden,{},exact)&&exact;
    RecordRepair(old,false,false,ok);
    if(config_.telemetry)config_.telemetry->Emit(gap?"lookahead_align":"lookahead_pair",now_,{{"current",int(s.length)},
        {"projection",JointName(old.joint_projection)},{"scalar_bitwise_required",old.joint_projection!=JointProjection::Native},
        {"target",int(hit->position)},{"recovered",int(p)},{"rows",int(plan.batch)},{"exact",ok},{"graph_ms",(gap?y:x).graph_compute_ms}});
    if(ok)ReconcileDebt();
    if(gap)return solo();
    return std::move(pair.first);
}
GraphRequest HeteroLoopRuntime::RecoveryRequest(unsigned begin,unsigned end) {
    GraphRequest r;r.id=++next_job_;r.begin=begin;r.end=end;r.device_generation=htp_->generation();
    const auto i=checkpoints_.find(begin);
    if(i==checkpoints_.end())throw std::runtime_error("checkpoint unavailable");
    r.r_begin=i->second.depth;r.recovery=true;r.skip_tok_embd=true;r.skip_lm_head=true;
    for(unsigned p=begin;p<end;++p){const auto & c=checkpoints_.at(p);if(c.depth!=r.r_begin)throw std::runtime_error("incompatible checkpoints");auto hidden=pool_->Read(c.lease);hidden.resize(c.words);r.hidden.insert(r.hidden.end(),hidden.begin(),hidden.end());}
    ConfigureGraph(r,config_.policy);return r;
}
GraphRequest HeteroLoopRuntime::RepairRequest(unsigned begin,unsigned end,unsigned target) {
    const auto i=checkpoints_.find(begin);auto s=kv_->AcquireSnapshot();GraphRequest r;
    bool resume=i!=checkpoints_.end()&&i->second.depth<target;
    for(unsigned p=begin;resume&&p<end;++p)resume=ResumeDepth(s,p)==i->second.depth;
    if(resume)r=RecoveryRequest(begin,end);
    else {
        // Replay fixed committed token inputs. Never sample or emit a second output/tool call.
        r.id=++next_job_;r.begin=begin;r.end=end;r.device_generation=htp_->generation();r.fixed_token_replay=true;
        for(unsigned p=begin;p<end;++p)r.tokens.push_back(tokens_.at(p));
    }
    r.r_end=target;ConfigureGraph(r,config_.policy);return r;
}
GraphRequest HeteroLoopRuntime::PrepareRequest(GraphRequest r,bool primary) {
    std::vector<KvResumeBoundary> boundaries;
    if(r.recovery)for(unsigned p=r.begin;p<r.end;++p){const auto & c=checkpoints_.at(p);boundaries.push_back({p,c.depth,c.version,c.epoch});}
    auto prepare=[&](KvManager & kv){
        if(r.recovery)return kv.PrepareRecovery(std::move(r),boundaries,primary);
        return kv.Prepare(std::move(r),primary&&kv.HasNativeStorage());
    };
    if(primary||!kv_->HasNativeStorage())return prepare(*kv_);
    GraphRequest frozen;
    htp_->Control([&](KvManager & kv){frozen=prepare(kv);}).get();
    return frozen;
}
std::optional<GraphRequest> HeteroLoopRuntime::PrepareModuleRepair(unsigned p,unsigned target,bool full,bool secondary){
    GraphRequest r;r.id=secondary?SecondaryId(0):++next_job_;r.begin=p;r.end=p+1;r.r_end=target;
    r.device_generation=htp_->generation();ConfigureGraph(r,config_.policy);
    const auto s=kv_->AcquireSnapshot();
    std::optional<ModuleResume> resume;
    if(const auto depth=ResumeDepth(s,p)){
        const auto & cp=checkpoints_.at(p);
        resume=ModuleResume{{p,depth,cp.version,cp.epoch},pool_->Read(cp.lease)};
    }
    return kv_->PrepareModule(std::move(r),full?ModuleTask::FullRepair:ModuleTask::CoreRepair,{},nullptr,std::move(resume));
}
bool HeteroLoopRuntime::RepairModule(unsigned p,unsigned target,bool full){
    auto r=PrepareModuleRepair(p,target,full);if(!r)return false;
    auto result=htp_->Submit(*r).get();
    const bool committed=htp_->Commit(result).get()==CommitStatus::Committed;
    if(result.status==BackendStatus::OK)RecordRepair(*r,false,true,committed);
    if(!committed)return false;
    if(full){
        const auto cp=checkpoints_.find(p);
        if(cp!=checkpoints_.end()){pool_->Release(cp->second.lease);checkpoints_.erase(cp);}
    }else if(!Promote(*r,result.hidden))return false;
    if(config_.telemetry)config_.telemetry->Emit("module_repair",now_,{
        {"position",int(p)},{"resume_depth",int(r->r_begin)},{"target_depth",int(target)},
        {"fixed_token_replay",r->fixed_token_replay},{"coda_rebuilt",full},
        {"full_output_prefix",int(kv_->AcquireSnapshot().full_output_prefix)}});
    return true;
}
bool HeteroLoopRuntime::EnsureOutputs(unsigned end,uint64_t epoch){
    if(pending_)gpu_->Cancel(SecondaryId(pending_->job));
    PollCompletion(true);
    auto s=kv_->AcquireSnapshot();
    if(s.prefix_epoch!=epoch||end>s.length)return false;
    for(unsigned p=s.full_output_prefix;p<end;++p){
        if(cancelled_||!device_admission_open_||memory_->urgent()||config_.flags.profile_only||
           coordinator_.qos.tier()==QoS::URGENT||!RepairModule(p,max_depth(),true)){
            ReconcileDebt();return false;
        }
    }
    ReconcileDebt();s=kv_->AcquireSnapshot();
    return s.prefix_epoch==epoch&&s.full_output_prefix>=end;
}
bool HeteroLoopRuntime::PrepareFallbacks(unsigned end,unsigned depth,uint64_t epoch){
    CheckCoordinator();PollCompletion();
    if(cancelled_||pending_||htp_pending_||config_.flags.profile_only||!device_admission_open_||
       memory_->urgent()||qos()==QoS::URGENT)return false;
    std::optional<unsigned> count;
    htp_->Control([&](KvManager & store){count=store.FillMissing(end,depth,epoch);}).get();
    if(!count)return false;
    work_.fallback_copies+=*count;
    if(*count&&config_.telemetry)config_.telemetry->Emit("kv_fallback",now_,{
        {"end",int(end)},{"depth",int(depth)},{"copies",int(*count)},{"prefix_epoch",double(epoch)}});
    return true;
}
unsigned HeteroLoopRuntime::StrictWidth(unsigned begin,unsigned end,unsigned ready,unsigned target) const {
    if(end-begin<2||!ready||config_.policy.strict_batch==1||kv_->reference_domain()!=ReferenceDomain::CUDA||
       profile_.layout().segmented()||qos()>=QoS::RED)return 1;
    const auto cap=qos()==QoS::YELLOW?(coordinator_.qos.evidence_known()?2u:1u):32u;
    auto limit=std::min({cap,config_.policy.strict_batch,end-begin});
    if(limit<2)return 1;
    // Earlier commits (especially fixed-input replay) may invalidate a later
    // checkpoint. Only consume a live homogeneous prefix of the planned span.
    const auto s=kv_->AcquireSnapshot();
    if(s.exact_prefix[ready]!=begin||s.exact_prefix[target-1]!=begin||ResumeDepth(s,begin)!=ready)return 1;
    const auto words=checkpoints_.at(begin).words;
    const uint64_t slice=uint64_t(kPhysicalLayers)*config_.words_per_layer*sizeof(uint16_t);
    const uint64_t prefix=config_.capture_device_snapshots?uint64_t(begin)*target*slice:0;
    const uint64_t row=(target-ready+unsigned(config_.capture_device_snapshots))*slice+2*words*sizeof(float);
    const auto available=memory_->headroom();
    while(limit>1&&prefix+row*limit>available)--limit;
    unsigned n=1;
    while(n<limit&&ResumeDepth(s,begin+n)==ready&&checkpoints_.at(begin+n).words==words)++n;
    return n;
}
bool HeteroLoopRuntime::Repair(unsigned p,unsigned target,KvDependencies dep,std::chrono::steady_clock::time_point wait_started,unsigned width) {
    if(profile_.layout().segmented())return RepairModule(p,target,false);
    const auto started=std::chrono::steady_clock::now();
    auto r=RepairRequest(p,p+width,target);
    if(width>1){
        if(!r.recovery||dep.truncated())return false;
        r.partial_prefill=true;
    }
    const bool optional=config_.consumer&&dep.truncated();
    double predicted=0;
    if(optional){
        auto ctx=ResourceContext(now_,unsigned(tokens_.size()));
        ctx.secondary_available=false;ctx.htp_busy=true;ctx.strict=true;
        ctx.resumable_tokens=unsigned(r.recovery);
        RecoveryJob job;job.begin=p;job.end=p+1;job.current_depth=r.r_begin;job.target_depth=target;
        const auto plan=coordinator_.PlanRecovery(job,ctx);
        predicted=plan.predicted_ms;
        const double waited=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wait_started).count();
        if(plan.action!=Affinity::HTP_REPAIR||waited+predicted>config_.consumer->max_wait_ms){
            ++work_.budget_holds;
            if(config_.telemetry)config_.telemetry->Emit("consumer_hold",now_,{{"begin",int(p)},
                {"reason",plan.action!=Affinity::HTP_REPAIR?plan.reason:"wait_budget"},{"wait_ms",waited}});
            return false;
        }
    }
    const uint64_t slice=uint64_t(kPhysicalLayers)*config_.words_per_layer*sizeof(uint16_t);
    const auto snapshot=config_.capture_device_snapshots?(uint64_t(p)*target+width*unsigned(r.recovery))*slice:0;
    const auto staged=width*(target-r.r_begin)*slice+(r.partial_prefill?2*r.hidden.size()*sizeof(float):0);
    if(memory_->headroom()<snapshot+staged)return false;
    auto memory=memory_->Reserve("repair.sync",staged);if(!memory)return false;
    struct Release {PhysicalMemoryLedger & ledger;MemoryLease lease;~Release(){ledger.Release(lease,true);}} release{*memory_,*memory};
    auto request=PrepareRequest(std::move(r),true);
    if(optional){
        const auto waited=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wait_started).count();
        if(waited+predicted>config_.consumer->max_wait_ms){
            kv_->Cancel(request);++work_.budget_holds;return false;
        }
        ReserveOptional(target-request.r_begin,predicted,"sync");
    }
    auto result=htp_->Submit(std::move(request)).get();
    if(optional)SettleOptional(predicted,result);
    const auto done=result.request;
    const auto hidden=result.hidden;
    const auto graph_ms=result.graph_compute_ms;
    const bool executed=result.status==BackendStatus::OK;
    if(!dep.truncated()&&executed)work_.strict_rounds+=width*(target-done.r_begin);
    // Move the large FP16 planes through the owner exactly once. Keep only the
    // ticket and output hidden matrix for per-position checkpoint promotion.
    const bool committed=htp_->Commit(std::move(result)).get()==CommitStatus::Committed;
    if(executed)RecordRepair(done,false,true,committed);
    bool exact=false;
    if(!committed||!AcceptRepair(done,hidden,dep,exact))return false;
    if(config_.telemetry)config_.telemetry->Emit("recovery_complete",now_,{{"lane","primary"},{"begin",int(p)},{"end",int(p+width)},
        {"partial_prefill",done.partial_prefill},{"graph_ms",graph_ms},
        {"wall_ms",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count()},
        {"round_begin",int(done.r_begin)},{"depth",int(target)},{"fixed_token_replay",done.fixed_token_replay},
        {"strict_catchup",!dep.truncated()},{"dependency",dep.name()},{"native_exact",exact},{"reference_domain",ReferenceDomainName(kv_->reference_domain())}});
    return true;
}
bool HeteroLoopRuntime::AcceptRepair(const GraphRequest & r,const std::vector<float> & hidden,KvDependencies dep,bool & exact){
    exact=Promote(r,hidden);
    if(!dep.truncated())return exact;
    // Keep the last valid native hidden for a future Strict upgrade. A mixed
    // result satisfies a compute goal, never a native checkpoint or frontier.
    const auto receipt=kv_->Receipt(r);
    const auto s=kv_->AcquireSnapshot();
    if(!receipt||receipt->status!=CommitStatus::Committed)return false;
    for(unsigned p=r.begin;p<r.end;++p){
        const auto & cell=s.slots[p][r.r_end-1];
        if(!cell.valid||!cell.computed||cell.version!=receipt->commit_seq||
           cell.epoch!=s.prefix_epoch||cell.numeric!=NumericClass::REFERENCE)return false;
    }
    work_.truncated_rounds+=(r.end-r.begin)*(r.r_end-r.r_begin);
    if(!exact)work_.approximate_targets+=r.end-r.begin;
    return true;
}
bool HeteroLoopRuntime::Promote(const GraphRequest & r,const std::vector<float> & hidden){
    const auto receipt=kv_->Receipt(r);
    if(!receipt||receipt->status!=CommitStatus::Committed||r.begin>=r.end)return false;
    const auto s=kv_->AcquireSnapshot();
    for(unsigned p=r.begin;p<r.end;++p){
        const auto & slot=s.slots[p][r.r_end-1];
        if(!strict_slot(slot)||slot.version!=receipt->commit_seq||slot.epoch!=s.prefix_epoch)return false;
    }
    const auto words=hidden.size()/(r.end-r.begin);
    const bool retain=!cancelled_&&!memory_->urgent()&&coordinator_.qos.tier()!=QoS::URGENT&&
        (r.r_end<max_depth()||(s.layout.segmented()&&s.modules[r.begin].output_depth!=max_depth()))&&
        words&&words<=s.layout.checkpoint_words()&&words*(r.end-r.begin)==hidden.size()&&
        std::all_of(hidden.begin(),hidden.end(),[](float x){return std::isfinite(x);});
    for(unsigned p=r.begin;p<r.end;++p){
        const auto i=checkpoints_.find(p);
        if(i!=checkpoints_.end()){pool_->Release(i->second.lease);checkpoints_.erase(i);}
        // A missing lease remains replayable. Never use a stale lower boundary.
        if(retain)if(auto lease=pool_->Reserve(s.prefix_epoch)){
            const auto first=hidden.begin()+(p-r.begin)*words;
            pool_->Write(*lease,{first,first+words});
            checkpoints_.emplace(p,Checkpoint{*lease,r.r_end,words,receipt->commit_seq,s.prefix_epoch});
        }
    }
    return true;
}
bool HeteroLoopRuntime::QueueTargets(std::vector<KvTarget> targets,uint64_t epoch,KvDependencies dep){
    CheckCoordinator();
    if(selected_history())return false;
    const auto s=kv_->AcquireSnapshot();
    if(cancelled_||s.prefix_epoch!=epoch||!config_.flags.hetero_repair||config_.flags.profile_only)return false;
    if(KvRecoveryPlanner::Plan(s,targets,config_.policy.max_span_len,dep).spans.empty())targets.clear();
    queued_dependencies_=dep;
    queued_targets_=std::move(targets);
    if(!queued_targets_.empty())Tick(now_,true);
    return true;
}
bool HeteroLoopRuntime::EnsureTargets(const std::vector<KvTarget> & targets,uint64_t epoch,KvDependencies dep){
    CheckCoordinator();
    const auto admitted=[&]{return !cancelled_&&device_admission_open_&&!memory_->urgent()&&
        !config_.flags.profile_only&&coordinator_.qos.tier()!=QoS::URGENT;};
    if(!admitted())return false;
    auto s=kv_->AcquireSnapshot();
    if(s.prefix_epoch!=epoch)return false;
    const auto limit=config_.policy.span_coalescing?config_.policy.max_span_len:1u;
    const auto initial=KvRecoveryPlanner::Plan(s,targets,limit,dep);
    if(initial.spans.empty())return true;
    if(selected_history())return false;
    // Measure actual coordinator stalls, including any device drain. Never
    // add waiting times to backend service times or to executed token-rounds.
    const auto started=std::chrono::steady_clock::now();
    struct TrackWait {
        std::chrono::steady_clock::time_point start;
        double & total;
        ~TrackWait(){total+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();}
    } wait{started,dep.truncated()?work_.optional_wait_ms:work_.strict_wait_ms};
    if(config_.consumer&&dep.truncated()){
        // Never queue a speculative wait behind a running device graph.
        PollCompletion();
        if(gate_||qos()>=QoS::RED||!remaining_.rounds||!remaining_.service_ms||!config_.consumer->max_wait_ms||
           (qos()==QoS::YELLOW&&!coordinator_.qos.evidence_known()&&now_<next_optional_ms_)){
            ++work_.budget_holds;return false;
        }
    }
    // A completion racing with demand may satisfy part or all of it.
    if(pending_){
        const auto & first=initial.spans.front();
        const bool join=!dep.truncated()&&!s.layout.segmented()&&gpu_->produces_reference()&&
            gate_&&!gate_->dependencies.truncated()&&!gate_->revoked->load()&&
            pending_->begin==first.begin&&pending_->end<=first.end&&
            pending_->depth>first.ready_depth&&pending_->depth<=first.target_depth;
        if(!join)gpu_->Cancel(SecondaryId(pending_->job));
        else if(config_.telemetry)config_.telemetry->Emit("recovery_join",now_,{
            {"begin",int(pending_->begin)},{"end",int(pending_->end)},{"depth",int(pending_->depth)}});
    }
    PollCompletion(true);
    s=kv_->AcquireSnapshot();
    if(s.prefix_epoch!=epoch)return false;
    const auto plan=KvRecoveryPlanner::Plan(s,targets,limit,dep);
    if(config_.telemetry)config_.telemetry->Emit("kv_recovery_plan",now_,{{"session",session_id_},
        {"requested_missing",int(plan.requested_missing)},{"closure_missing",int(plan.closure_missing)},
        {"spans",int(plan.spans.size())},{"target_count",int(targets.size())},
        {"dependency",dep.name()},{"full_missing",int(plan.full_missing)}});
    if(dep.truncated()){
        // An earlier correction can invalidate a later selected position that
        // was already computed. Replan from the authoritative snapshot.
        auto next=plan;
        for(unsigned i=0;!next.spans.empty()&&i<s.length;++i){
            const auto & span=next.spans.front();
            if(!admitted()||!PrepareFallbacks(span.begin,span.target_depth,epoch)||
               !Repair(span.begin,span.target_depth,dep,started)){
                ReconcileDebt();return false;
            }
            ReconcileDebt();s=kv_->AcquireSnapshot();
            if(s.prefix_epoch!=epoch)return false;
            next=KvRecoveryPlanner::Plan(s,targets,limit,dep);
        }
        return next.spans.empty();
    }
    if(s.layout.last()){
        // Re-read the frontier after each overwrite. A previously complete
        // suffix can disappear even at a shallower target depth.
        for(unsigned i=0;i<s.length;++i){
            const auto next=KvRecoveryPlanner::Plan(s,targets,1);
            if(next.spans.empty())break;
            const auto & first=next.spans.front();
            if(!admitted()||!Repair(first.begin,first.target_depth)){ReconcileDebt();return false;}
            ReconcileDebt();s=kv_->AcquireSnapshot();
        }
        return s.prefix_epoch==epoch&&KvRecoveryPlanner::Plan(s,targets,1).spans.empty();
    }
    for(const auto & span:plan.spans)for(unsigned p=span.begin;p<span.end;){
        const auto width=StrictWidth(p,span.end,span.ready_depth,span.target_depth);
        if(!admitted()||!Repair(p,span.target_depth,dep,started,width)){
            ReconcileDebt();
            return false;
        }
        p+=width;
    }
    ReconcileDebt();
    s=kv_->AcquireSnapshot();
    return s.prefix_epoch==epoch&&KvRecoveryPlanner::Plan(s,targets,limit).spans.empty();
}
BarrierDecision HeteroLoopRuntime::EnsureRead(const ReadContract & requested,double blocked_ms,double hard) {
    CheckCoordinator();PollCompletion();if(cancelled_)return {BarrierAction::Blocked,0,0};
    auto contract=requested;
    const auto stage=coordinator_.agent.stage();
    if(!selected_history()&&(stage==AgentStage::PLANNING||stage==AgentStage::RESULT_REASONING)){
        contract.mode=ReadMode::STRICT_RECOVERY;
        contract.low_risk_calibrated=contract.allow_cross_backend=false;
    }
    auto decision=kv_->CheckRead(contract,config_.policy,blocked_ms,hard);
    if(config_.telemetry)config_.telemetry->Emit("barrier_check",now_,{{"action",int(decision.action)},{"blocked_ms",blocked_ms}});
    const bool stopped=!device_admission_open_||memory_->urgent()||coordinator_.qos.tier()==QoS::URGENT;
    const auto mode=coordinator_.barrier.Effective(contract).mode;
    const bool waiting=!stopped&&decision.action==BarrierAction::Blocked&&contract.end&&
        (mode==ReadMode::STRICT_RECOVERY?contract.hidden_reference:contract.low_risk_calibrated);
    const bool same=waiting&&waiting_read_&&waiting_read_->contract.end==contract.end&&
        waiting_read_->contract.round==contract.round&&waiting_read_->contract.prefix_epoch==contract.prefix_epoch&&
        waiting_read_->contract.allow_cross_backend==contract.allow_cross_backend&&
        waiting_read_->contract.low_risk_calibrated==contract.low_risk_calibrated&&
        coordinator_.barrier.Effective(waiting_read_->contract).mode==mode;
    if(!same&&gate_&&gate_->blocked_read)gate_->revoked->store(true);
    if(waiting){
        const double until=now_+(hard-blocked_ms);
        waiting_read_=WaitingRead{contract,same?std::min(until,waiting_read_->expires_ms):until};
        Tick(now_,true);
    }else waiting_read_.reset();
    if(stopped&&decision.action==BarrierAction::HtpCatchUp)
        return {BarrierAction::Blocked,decision.first_gap,decision.debt};
    if(decision.action!=BarrierAction::HtpCatchUp||selected_history())return decision;
    if(contract.end&&!(profile_.layout().segmented()?EnsureOutputs(contract.end,contract.prefix_epoch):
         EnsureTargets({{contract.end-1,contract.round}},contract.prefix_epoch)))
        return {BarrierAction::Blocked,decision.first_gap,decision.debt};
    return kv_->CheckRead(contract,config_.policy,blocked_ms,hard);
}
unsigned HeteroLoopRuntime::ResumeDepth(const Snapshot & s,unsigned p) const {
    const auto i=checkpoints_.find(p);
    if(p>=s.length||i==checkpoints_.end())return 0;
    const auto & c=i->second;
    const auto & slot=s.slots[p][c.depth-1];
    return c.epoch==s.prefix_epoch&&strict_slot(slot)&&slot.version==c.version&&slot.epoch==c.epoch?c.depth:0;
}
void HeteroLoopRuntime::ReconcileDebt(){
    const auto s=kv_->AcquireSnapshot();
    coordinator_.debt.Reconcile(s);
    for(auto i=checkpoints_.begin();i!=checkpoints_.end();){
        const auto & c=i->second;
        if(ResumeDepth(s,i->first)){++i;continue;}
        pool_->Release(c.lease);i=checkpoints_.erase(i);++work_.stale_checkpoints;
    }
}
void HeteroLoopRuntime::TrimCheckpoints(bool all){
    // Dropping a resume input never clears the debt or the committed token.
    auto drop=[&](auto i){
        pool_->Release(i->second.lease);++work_.evicted_checkpoints;
        return checkpoints_.erase(i);
    };
    if(all){
        while(!checkpoints_.empty())drop(checkpoints_.begin());
        return;
    }
    for(const auto & j:coordinator_.debt.jobs())if(j.state==DebtState::REUSE_DORMANT){
        auto i=checkpoints_.lower_bound(j.begin);
        while(i!=checkpoints_.end()&&i->first<j.end)i=drop(i);
    }
}
void HeteroLoopRuntime::ObserveResources(const ResourceSample & sample) {
    CheckCoordinator();
    if(sample.now_ms<now_)throw std::invalid_argument("stale resource clock");
    const auto detected=std::chrono::steady_clock::now();
    const auto previous=coordinator_.qos.tier();
    const auto tier=coordinator_.qos.Update(sample);
    memory_->ObserveMemAvailable(sample.mem_available);
    const bool known=coordinator_.qos.evidence_known();
    last_idle_=tier==QoS::GREEN&&!sample.foreground_active&&known;
    rho_htp_=sample.rho_htp;
    gpu_->SetQoS(tier,last_idle_,known);
    if(gate_){
        const auto & g=*gate_;
        const auto & p=config_.policy;
        const bool secondary=g.plan.action==Affinity::GPU_BACKFILL;
        const double cost=secondary?g.plan.predicted_ms:g.plan.predicted_ms*std::max(1.0,rho_htp_)/g.inflation;
        const bool over=tier==QoS::YELLOW&&p.resource_admission&&!g.blocked_read&&
            ((p.yellow_max_batch_ms&&cost>p.yellow_max_batch_ms)||
             (p.yellow_max_kv_mib&&g.plan.kv_bytes>p.yellow_max_kv_mib*MiB));
        const bool oversized=tier==QoS::YELLOW&&!PolicyGuard::AllowBatch(g.plan.batch,tier,false,false,known);
        const bool revoke=oversized||over||memory_->urgent()||tier==QoS::URGENT||(tier==QoS::RED&&(secondary||!g.blocked_read||g.plan.batch!=1))||
            (g.plan.batch==8&&!last_idle_);
        if(revoke&&!g.revoked->exchange(true)&&config_.telemetry)
            config_.telemetry->Emit("recovery_revoke",sample.now_ms,{{"lane",secondary?"secondary":"primary"},
                {"qos",int(tier)},{"qos_reason",qos_reason()},{"over_yellow_limit",over}});
    }
    if(config_.telemetry&&tier>=QoS::RED&&tier>previous){
        const double stop=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-detected).count();
        if(gate_&&!pressure_since_)pressure_since_=detected;
        config_.telemetry->Emit("pressure_stop",sample.now_ms,{{"qos",int(tier)},{"stop_dispatch_ms",stop},
            {"pending_batch",bool(gate_)},{"qos_reason",qos_reason()}});
    }
    // Workspace leases stay charged until the device fence is observed, including URGENT/cancel.
    if(tier==QoS::URGENT&&pending_)gpu_->Cancel(SecondaryId(pending_->job));
    const bool urgent=sample.low_memory||memory_->urgent();
    if(urgent||sample.mem_available<uint64_t(config_.policy.mem_reopen_mib)*MiB){
        if(config_.reuse_snapshot_rows)kv_->TrimSnapshotCache();
        TrimCheckpoints(urgent);
    }
    Tick(sample.now_ms,true);
}
void HeteroLoopRuntime::RecordRepair(const GraphRequest & r,bool secondary,bool synchronous,bool committed){
    const unsigned rounds=r.row_count()*(r.r_end-r.r_begin);
    if(r.modules){
        work_.prelude_calls+=r.r_begin==0;
        work_.coda_calls+=r.modules->task==ModuleTask::FullRepair;
    }
    if(synchronous)work_.catchup+=rounds;
    else if(secondary)work_.background_secondary+=rounds;
    else work_.background_primary+=rounds;
    if(r.fixed_token_replay)work_.replay+=rounds;
    if(!committed)work_.discarded_repair+=rounds;
}
RecoveryWork HeteroLoopRuntime::FinishMeasurements(){
    CheckCoordinator();
    PollCompletion(true);
    const auto stats=kv_->Stats();
    const auto & w=work_;
    if(config_.telemetry&&profile_.layout().segmented()){
        const auto s=kv_->AcquireSnapshot();
        config_.telemetry->Emit("module_work",now_,{{"session",session_id_},
            {"prelude_calls",double(w.prelude_calls)},{"coda_calls",double(w.coda_calls)},{"head_calls",double(w.head_calls)},
            {"pending_core_rounds",int(pending_debt())},{"core_prefix",int(s.exact_prefix[max_depth()-1])},
            {"full_output_prefix",int(s.full_output_prefix)},{"pending_outputs",int(s.length-s.full_output_prefix)}});
    }
    if(config_.telemetry)config_.telemetry->Emit("kv_work",now_,{
        {"consumer_enabled",bool(config_.consumer)},{"optional_reserved_rounds",double(w.optional_reserved)},
        {"optional_predicted_ms",w.optional_predicted_ms},{"optional_backend_ms",w.optional_backend_ms},
        {"optional_wait_ms",w.optional_wait_ms},{"budget_holds",double(w.budget_holds)},
        {"strict_repair_rounds",double(w.strict_rounds)},{"strict_wait_ms",w.strict_wait_ms},
        {"session",session_id_},{"token_confidence",config_.token_exit.enabled},
        {"foreground_rounds",double(w.foreground)},{"committed_foreground_rounds",double(w.committed_foreground)},
        {"discarded_foreground_rounds",double(w.foreground-w.committed_foreground)},
        {"catchup_rounds",double(w.catchup)},{"background_primary_rounds",double(w.background_primary)},
        {"background_secondary_rounds",double(w.background_secondary)},{"fixed_replay_rounds",double(w.replay)},
        {"discarded_repair_rounds",double(w.discarded_repair)},{"history_pauses",double(w.paused)},{"history_resumes",double(w.resumed)},
        {"invalidated_computed",double(stats.invalidated_computed)},{"invalidated_copies",double(stats.invalidated_copies)},
        {"preserved_replay_slots",double(stats.preserved_replay_slots)},
        {"snapshot_rows_reused",double(stats.snapshot_rows_reused)},{"snapshot_rows_copied",double(stats.snapshot_rows_copied)},
        {"resident_reads",double(stats.resident_reads)},{"resident_misses",double(stats.resident_misses)},
        {"native_prefill_tokens",double(stats.native_prefill_tokens)},{"native_decode_tokens",double(stats.native_decode_tokens)},
        {"exported_tokens",double(stats.exported_tokens)},
        {"host_kv_payload_bytes",double(stats.host_payload_bytes)},
        {"evicted_checkpoints",double(w.evicted_checkpoints)},{"stale_checkpoints",double(w.stale_checkpoints)},
        {"live_checkpoints",double(checkpoints_.size())},
        {"fallback_copies",double(w.fallback_copies)},{"truncated_rounds",double(w.truncated_rounds)},
        {"approximate_targets",double(w.approximate_targets)},
        {"total_rounds",double(w.foreground+w.catchup+w.background_primary+w.background_secondary)}});
    return w;
}
void HeteroLoopRuntime::FinishRecoveryGate(){
    if(!gate_)return;
    if(coordinator_.qos.tier()==QoS::YELLOW&&!coordinator_.qos.evidence_known())
        next_optional_ms_=now_+config_.policy.yellow_batch_gap_ms;
    if(pressure_since_&&config_.telemetry){
        const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-*pressure_since_).count();
        config_.telemetry->Emit("pressure_drained",now_,{{"drain_observed_ms",ms},
            {"lane",gate_->plan.action==Affinity::GPU_BACKFILL?"secondary":"primary"}});
    }
    pressure_since_.reset();gate_.reset();
}
void HeteroLoopRuntime::PollCompletion(bool wait) {
    if(htp_pending_) {
        auto & h=*htp_pending_;
        if(!h.committed&&(wait||h.staged.wait_for(std::chrono::milliseconds(0))==std::future_status::ready)){
            auto result=h.staged.get();
            if(config_.consumer&&!gate_->blocked_read)SettleOptional(gate_->plan.predicted_ms,result);
            if(result.status==BackendStatus::OK){
                RecordRepair(result.request,false,false,true);
                h.executed_rounds=(h.end-h.begin)*(result.request.r_end-result.request.r_begin);
                if(gate_->blocked_read)work_.strict_rounds+=h.executed_rounds;
            }
            if(!h.job){
                h.boundary.begin=h.begin;h.boundary.end=h.end;
                h.boundary.r_begin=result.request.r_begin;
                h.boundary.r_end=result.request.r_end;h.boundary.kv_transaction=result.request.kv_transaction;
                // Segmented publication validates both FP32 states. Keep the
                // result intact until the owner's commit has completed.
                if(result.request.modules)h.hidden=result.hidden;
                else h.hidden=std::move(result.hidden);
            }
            h.committed=htp_->Commit(std::move(result));
        }
        if(h.committed&&(wait||h.committed->wait_for(std::chrono::milliseconds(0))==std::future_status::ready)) {
            const auto committed=h.committed->get();
            if(committed!=CommitStatus::Committed)work_.discarded_repair+=h.executed_rounds;
            if(!h.job){
                bool exact=false;
                if(committed==CommitStatus::Committed&&AcceptRepair(h.boundary,h.hidden,gate_->dependencies,exact)){
                    ReconcileDebt();
                    if(config_.telemetry)config_.telemetry->Emit("recovery_complete",now_,{{"lane","primary"},{"begin",int(h.begin)},
                        {"end",int(h.end)},{"depth",int(h.boundary.r_end)},{"explicit_targets",h.explicit_targets},
                        {"dependency",gate_->dependencies.name()},{"native_exact",exact}});
                }
            }else if(committed==CommitStatus::Committed){
                const auto s=kv_->AcquireSnapshot();bool exact=true;
                for(unsigned p=h.begin;p<h.end;++p)exact=exact&&strict_slot(s.slots[p][3]);
                if(config_.telemetry)config_.telemetry->Emit("recovery_complete",now_,{{"lane","primary"},{"begin",int(h.begin)},{"end",int(h.end)},{"native_exact",exact},{"reference_domain",ReferenceDomainName(s.reference_domain)}});
                coordinator_.debt.Advance(h.job,h.end,exact);
                for(unsigned p=h.begin;p<h.end;++p){auto i=checkpoints_.find(p);if(i!=checkpoints_.end()){pool_->Release(i->second.lease);checkpoints_.erase(i);}}
            }else coordinator_.debt.Transition(h.job,cancelled_?DebtState::CANCELLED_REUSED:DebtState::READY_COALESCED);
            if(h.memory.id)memory_->Release(h.memory,true);
            htp_pending_.reset();FinishRecoveryGate();
        }
    }
    if(!pending_)return;
    if(!wait&&pending_->future.wait_for(std::chrono::milliseconds(0))!=std::future_status::ready)return;
    auto completion=pending_->future.get();const auto id=pending_->job;
    if(config_.consumer&&!gate_->blocked_read)SettleOptional(gate_->plan.predicted_ms,completion.staged);
    if(gate_->blocked_read&&completion.executed)
        work_.strict_rounds+=(pending_->end-pending_->begin)*(completion.staged.request.r_end-completion.staged.request.r_begin);
    if(completion.executed)RecordRepair(completion.staged.request,true,false,completion.commit==CommitStatus::Committed);
    const auto & jobs=coordinator_.debt.jobs();auto job=std::find_if(jobs.begin(),jobs.end(),[id](const RecoveryJob & j){return j.id==id;});
    if(!id){
        const auto & r=completion.staged.request;
        bool exact=false;
        if(completion.commit==CommitStatus::Committed&&AcceptRepair(r,completion.staged.hidden,gate_->dependencies,exact)){
            ReconcileDebt();
            if(config_.telemetry)config_.telemetry->Emit("recovery_complete",now_,{{"lane","secondary"},{"begin",int(r.begin)},
                {"end",int(r.end)},{"depth",int(r.r_end)},{"explicit_targets",pending_->explicit_targets},
                {"dependency",gate_->dependencies.name()},{"native_exact",exact}});
        }
    }else if(job!=jobs.end()&&(job->state==DebtState::DISPATCHED_GPU||job->state==DebtState::DISPATCHED_HTP)) {
        if(completion.commit==CommitStatus::Committed){
            const auto s=kv_->AcquireSnapshot();bool exact=true;
            const auto completed_begin=job->begin;
            for(unsigned p=job->begin;p<pending_->end;++p)exact=exact&&strict_slot(s.slots[p][3]);
            if(config_.telemetry)config_.telemetry->Emit("recovery_complete",now_,{{"lane","secondary"},{"begin",int(job->begin)},{"end",int(pending_->end)},{"native_exact",exact},{"reference_domain",ReferenceDomainName(s.reference_domain)}});
            coordinator_.debt.Advance(id,pending_->end,exact);
            if(exact)for(unsigned p=completed_begin;p<pending_->end;++p){auto i=checkpoints_.find(p);if(i!=checkpoints_.end()){pool_->Release(i->second.lease);checkpoints_.erase(i);}}
        }
        else coordinator_.debt.Transition(id,cancelled_?DebtState::CANCELLED_REUSED:DebtState::READY_COALESCED);
    }
    if(pending_->memory.id)memory_->Release(pending_->memory,true);
    pending_.reset();FinishRecoveryGate();
}
AdmissionContext HeteroLoopRuntime::ResourceContext(double now,unsigned length) const {
    AdmissionContext ctx;
    ctx.now_ms=now;ctx.qos=coordinator_.qos.tier();
    ctx.idle=last_idle_;ctx.allow_b8=config_.allow_b8;ctx.context_length=length;
    ctx.capture_snapshot=config_.capture_device_snapshots;
    ctx.probe_known=coordinator_.qos.evidence_known();
    ctx.headroom_bytes=memory_->headroom();
    ctx.words_per_layer=config_.words_per_layer;
    ctx.secondary_available=now>=next_gpu_ms_&&!gpu_->circuit_open();
    ctx.rho_htp=rho_htp_;
    if(config_.consumer)ctx.allowance=remaining_;
    return ctx;
}
void HeteroLoopRuntime::Tick(double now,bool event) {
    CheckCoordinator();
    if(!std::isfinite(now)||now<now_)throw std::invalid_argument("invalid runtime clock");
    now_=now;
    if(waiting_read_&&now>=waiting_read_->expires_ms){
        if(gate_&&gate_->blocked_read)gate_->revoked->store(true);
        waiting_read_.reset();
    }
    PollCompletion();
    // A turn cannot acquire more speculative credits by polling, changing
    // stages or submitting another hint. Blocked readers still take priority.
    if(selected_history())return; // The only producer of optional jobs is LaunchSelected.
    if(optional_exhausted_&&!waiting_read_)return;
    ReconcileDebt();
    if(cancelled_||pending_||htp_pending_||!device_admission_open_||coordinator_.qos.tier()==QoS::URGENT||!coordinator_.EpochDue(now,event))return;
    if(!config_.flags.hetero_repair)return; // No optional background work in B1; Strict still catches up.
    if(memory_->urgent()||config_.flags.profile_only)return;
    auto s=kv_->AcquireSnapshot();
    std::optional<RecoveryJob> job;
    std::optional<KvTarget> reader;
    bool calibrated=false;
    if(waiting_read_){
        // Recheck the whole contract, including bounded ancestry and coda.
        const auto & c=waiting_read_->contract;
        const auto check=coordinator_.barrier.Check(s,c);
        if(check.action==BarrierAction::Pass||check.action==BarrierAction::Conflict)waiting_read_.reset();
        else{
            reader=KvTarget{c.end-1,c.round};
            calibrated=config_.policy.allow_calibrated_gpu_strict&&c.low_risk_calibrated&&c.allow_cross_backend&&
                coordinator_.barrier.Effective(c).mode==ReadMode::STRICT_RECOVERY;
            // Extend only this local planning view. The authoritative native
            // frontier is never advanced by a calibrated cross-backend slot.
            if(calibrated)for(unsigned q=0;q<c.round;++q){
                auto & n=s.exact_prefix[q];
                while(n<c.end&&closed_slot(s.slots[n][q])&&s.slots[n][q].epoch==c.prefix_epoch)++n;
            }
        }
    }
    const bool explicit_request=!reader&&!queued_targets_.empty();
    const auto stage=coordinator_.agent.stage();
    const bool wait=stage==AgentStage::TOOL_WAIT;
    const bool predicted=wait||stage==AgentStage::TOOL_CALL||future_deep_;
    const bool automatic=config_.consumer&&!reader&&!explicit_request;
    const bool preview=automatic&&config_.consumer->lookahead&&!wait;
    // During AR, CUDA has one optional causal span in the foreground graph.
    // No concurrent speculative launch may race for its prefix or budget.
    if(preview&&s.reference_domain==ReferenceDomain::CUDA)return;
    if(automatic&&config_.consumer->lookahead&&wait&&coordinator_.agent.RemainingWindowMs(now)<=0)return;
    if(automatic&&(!s.length||(!wait&&config_.consumer->tool_wait_only)||
        stage==AgentStage::PLANNING||stage==AgentStage::RESULT_REASONING||
        (config_.flags.demand_admission&&!predicted)))return;
    // A pending read always plans the full closure, independent of the
    // caller's speculative target set. Capture this policy per in-flight batch.
    const auto dep=explicit_request?queued_dependencies_:automatic?config_.consumer->dependencies:KvDependencies{};
    const unsigned ceiling=recovery_depth();
    if(reader||explicit_request||automatic||((ceiling<max_depth()||s.layout.segmented())&&s.length)){
        const auto targets=explicit_request?queued_targets_:automatic?
            ConsumerTargets(s,ceiling,true,wait?1.0:chunk_.forecast()?chunk_.forecast()->future_demand_probability:double(predicted)):
            std::vector<KvTarget>{reader.value_or(KvTarget{s.length-1,ceiling})};
        const auto plan=KvRecoveryPlanner::Plan(s,targets,
            config_.policy.span_coalescing?config_.policy.max_span_len:1u,dep);
        if(plan.spans.empty()){
            if(automatic&&(!remaining_.rounds||!remaining_.service_ms))optional_exhausted_=true;
            if(explicit_request)queued_targets_.clear();
            return;
        }
        // id 0 denotes a planned closure batch. Do not claim a full R4
        // debt completion for a partial target. Reconcile from real frontiers.
        const auto & span=plan.spans.front();
        if(automatic&&config_.telemetry)config_.telemetry->Emit("consumer_plan",now_,{
            {"end",int(s.length)},{"stage",int(stage)},{"depth",int(ceiling)},{"dependency",dep.name()},
            {"target_count",int(targets.size())},{"requested_missing",int(plan.requested_missing)},
            {"closure_missing",int(plan.closure_missing)},{"full_missing",int(plan.full_missing)},
            {"next_begin",int(span.begin)},{"next_depth",int(span.target_depth)},
            {"rounds_left",int(remaining_.rounds)},{"ms_left",remaining_.service_ms}});
        job.emplace();job->prefix_epoch=s.prefix_epoch;job->begin=span.begin;job->end=span.end;
        job->current_depth=span.ready_depth;job->target_depth=span.target_depth;
        if(s.layout.segmented())job->end=job->begin+1;
    }else job=coordinator_.debt.Next(s.exact_prefix[max_depth()-1],now);
    if(!job)return;
    const bool deep_read=explicit_request||reader||stage==AgentStage::PLANNING||stage==AgentStage::RESULT_REASONING;
    if(!config_.policy.TimingReady(job->begin,s.length,wait,deep_read,predicted))return;
    auto ctx=ResourceContext(now,s.length);
    ctx.strict=job->policy==ReadMode::STRICT_RECOVERY;
    ctx.calibrated_strict=calibrated;
    ctx.tool_wait=coordinator_.agent.stage()==AgentStage::TOOL_WAIT;ctx.htp_busy=!ctx.tool_wait;ctx.deep_demand=ctx.tool_wait||coordinator_.agent.stage()==AgentStage::RESULT_REASONING||coordinator_.agent.stage()==AgentStage::TOOL_CALL;
    ctx.deep_demand=ctx.deep_demand||future_deep_||reader||explicit_request;
    ctx.remaining_window_ms=coordinator_.agent.RemainingWindowMs(now);
    ctx.need=reader?RecoveryNeed::BlockedRead:
        coordinator_.agent.tool_deadline_known()?RecoveryNeed::ToolDeadline:RecoveryNeed::Optional;
    // A batch with a missing boundary is replayed in full. Cost each
    // candidate with the same prefix of compatible checkpoints as RepairRequest.
    unsigned resumable=0;
    for(unsigned p=job->begin;p<job->end;++p){
        const auto depth=ResumeDepth(s,p);
        if(!depth||depth>=job->target_depth)break;
        if(!resumable)job->current_depth=depth;
        if(depth!=job->current_depth)break;
        ++resumable;
    }
    ctx.resumable_tokens=resumable;
    if(!ctx.probe_known&&ctx.qos==QoS::YELLOW&&!reader&&now<next_optional_ms_)return;
    if(config_.policy.timing_policy!="demand_aware")ctx.deep_demand=true;
    const auto plan=coordinator_.PlanRecovery(*job,ctx);
    if(plan.budget_rejections&&plan.action==Affinity::DEFER_HOLD){
        ++work_.budget_holds;
        if(!remaining_.rounds||!remaining_.service_ms)optional_exhausted_=true;
    }
    if(config_.telemetry)config_.telemetry->Emit("recovery_admission",now_,{
        {"begin",int(job->begin)},{"span_end",int(job->end)},{"target_depth",int(job->target_depth)},
        {"action",int(plan.action)},{"reason",plan.reason},{"resource_qos",int(ctx.qos)},{"qos_reason",qos_reason()},
        {"evidence_known",ctx.probe_known},
        {"blocked_read",ctx.need==RecoveryNeed::BlockedRead},{"remaining_window_ms",ctx.remaining_window_ms},
        {"batch",plan.staging_bytes?int(plan.batch):0},{"predicted_ms",plan.predicted_ms},{"utility",plan.utility},
        {"headroom_bytes",double(ctx.headroom_bytes)},{"kv_bytes",double(plan.kv_bytes)},
        {"snapshot_bytes",double(plan.snapshot_bytes)},{"staging_bytes",double(plan.staging_bytes)},
        {"memory_rejections",int(plan.memory_rejections)},{"occupancy_rejections",int(plan.occupancy_rejections)},
        {"traffic_rejections",int(plan.traffic_rejections)},{"deadline_rejections",int(plan.deadline_rejections)},
        {"budget_rejections",int(plan.budget_rejections)}});
    if(plan.action==Affinity::DROP_TO_REUSE){coordinator_.debt.Transition(job->id,DebtState::REUSE_DORMANT);return;}
    if(plan.action==Affinity::DEFER_HOLD)return;
    // An uncalibrated secondary must never publish native HTP KV. Leave
    // optional work for Tool-Wait or the reader instead of stalling decode.
    if(preview&&plan.action!=Affinity::GPU_BACKFILL)return;
    const unsigned end=std::min(job->end,job->begin+plan.batch);
    if(dep.truncated()&&!PrepareFallbacks(job->begin,job->target_depth,s.prefix_epoch))return;
    auto dispatched=[&]{
        if(config_.consumer&&!reader){
            const unsigned resume=plan.batch<=resumable?job->current_depth:0;
            ReserveOptional(plan.batch*(job->target_depth-resume),plan.predicted_ms,
                            plan.action==Affinity::HTP_REPAIR?"primary":"secondary");
        }
        if(config_.telemetry)config_.telemetry->Emit("recovery_dispatch",now_,{
        {"begin",int(job->begin)},{"end",int(end)},{"target_depth",int(job->target_depth)},
        {"dependency",dep.name()},
        {"source",reader?"reader":explicit_request?"explicit":automatic?"consumer":job->id?"debt":"stage"},
        {"blocked_read",ctx.need==RecoveryNeed::BlockedRead},{"tool_deadline_known",coordinator_.agent.tool_deadline_known()},
        {"resource_qos",int(ctx.qos)},{"resumable_tokens",int(resumable)},
        {"remaining_window_ms",ctx.remaining_window_ms},{"lane",plan.action==Affinity::HTP_REPAIR?"primary":"secondary"}});};
    const RecoveryGate gate{std::make_shared<std::atomic_bool>(false),plan,ctx.need==RecoveryNeed::BlockedRead,
        std::max(1.0,ctx.rho_htp),dep};
    if(s.layout.segmented()){
        const bool secondary=plan.action==Affinity::GPU_BACKFILL;
        auto ticket=PrepareModuleRepair(job->begin,job->target_depth,false,secondary);
        if(!ticket)return;
        // The immutable module ticket owns its ledger reservation until the last fence.
        try{
            if(secondary){
                std::vector<HiddenLease> leases;
                if(ticket->recovery)leases.push_back(checkpoints_.at(job->begin).lease);
                pending_=Pending{0,end,{},gpu_->SubmitBorrowed(*ticket,std::move(leases),gate.revoked),explicit_request};
                next_gpu_ms_=now+(config_.flags.resource_admission&&ctx.qos==QoS::YELLOW?config_.policy.yellow_batch_gap_ms:0);
            }else{
                htp_pending_=HtpPending{0,job->begin,end,htp_->Submit(*ticket,gate.revoked),{},0,{},{},explicit_request,{}};
            }
            gate_=gate;
        }catch(...){kv_->Cancel(*ticket);throw;}
        dispatched();return;
    }
    auto request=RepairRequest(job->begin,end,job->target_depth);
    const uint64_t staged_bytes=uint64_t(end-job->begin)*kPhysicalLayers*config_.words_per_layer*
        sizeof(uint16_t)*(request.r_end-request.r_begin);
    // A changed resume boundary must be replanned with its actual cost.
    if(staged_bytes!=plan.staging_bytes)return;
    auto memory=memory_->Reserve("repair.batch."+std::to_string(job->id),staged_bytes);
    if(!memory)return;
    if(plan.action==Affinity::HTP_REPAIR){
        try{
            request=PrepareRequest(std::move(request),true);
            memory_->Fence(*memory);
            htp_pending_=HtpPending{job->id,job->begin,end,htp_->Submit(std::move(request),gate.revoked),{},0,{},{},explicit_request,*memory};
            gate_=gate;
        }catch(...){memory_->Release(*memory,true);throw;}
        if(job->id)coordinator_.debt.Transition(job->id,DebtState::DISPATCHED_HTP);
        dispatched();
        return;
    }
    std::vector<HiddenLease> hidden;
    try{
        request.id=SecondaryId(job->id);request.idle_evidence=last_idle_;request.allow_b8=config_.allow_b8;
        if(!request.recovery&&config_.telemetry)config_.telemetry->Emit("recovery_rebuild",now_,{
            {"lane","secondary"},{"begin",int(job->begin)},{"end",int(end)},{"reason","missing_stale_or_incompatible_checkpoint"},{"fixed_token_replay",true}});
        for(unsigned p=job->begin;request.recovery&&p<end;++p)hidden.push_back(checkpoints_.at(p).lease);
        request=PrepareRequest(std::move(request));
        memory_->Fence(*memory);
        pending_=Pending{job->id,end,*memory,gpu_->SubmitBorrowed(std::move(request),std::move(hidden),gate.revoked),
            explicit_request,job->begin,job->target_depth};
        gate_=gate;
    }catch(...){
        htp_->CancelJob(SecondaryId(job->id));
        memory_->Release(*memory,true);
        return;
    }
    next_gpu_ms_=now+(config_.flags.resource_admission&&ctx.qos==QoS::YELLOW?config_.policy.yellow_batch_gap_ms:0);
    if(job->id)coordinator_.debt.Transition(job->id,DebtState::DISPATCHED_GPU);
    dispatched();
}
void HeteroLoopRuntime::Cancel(){
    CheckCoordinator();
    if(gate_)gate_->revoked->store(true);
    cancelled_=true;kv_->Close();session_->Cancel();if(pending_)gpu_->Cancel(SecondaryId(pending_->job));
    queued_targets_.clear();waiting_read_.reset();
    for(const auto & c:checkpoints_)pool_->Release(c.second.lease);
    checkpoints_.clear();
    for(const auto & j:coordinator_.debt.jobs())if(j.state==DebtState::REGISTERED||j.state==DebtState::READY_COALESCED||j.state==DebtState::REUSE_DORMANT)coordinator_.debt.Transition(j.id,DebtState::CANCELLED_REUSED);
}
bool HeteroLoopRuntime::ResetBackend(){
    CheckCoordinator();if(pending_)gpu_->Cancel(SecondaryId(pending_->job));PollCompletion(true);
    if(!htp_->Reset().get())return false;
    latest_features_.reset();features_epoch_=0;queued_targets_.clear();waiting_read_.reset();chunk_={};
    future_deep_=false;
    coordinator_.debt.InvalidatePrefix(kv_->AcquireSnapshot().prefix_epoch);
    for(const auto & c:checkpoints_)pool_->Release(c.second.lease);
    checkpoints_.clear();
    return true;
}
} // namespace heteroloop
