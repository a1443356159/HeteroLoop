#pragma once
#include "runtime/policy.h"
#include "scheduler/kv_consumer.h"
#include <optional>
namespace heteroloop {
enum class CliTarget { Replay, Android, Cuda };
enum class DeviceMode { Unit, Equivalence, QoS, ToolWait, Matrix, WeightAudit, Generate, Baseline, Accuracy, Agent, Throughput };
struct CliConfig {
    CliTarget target=CliTarget::Replay;
    std::string profile="profiles/plk110_sm8850_ouro14_q4.json",trace="B",load="Idle",output;
    std::string model,prompt_file,foreground_socket,cl_cache=".cl_cache";
    std::string tool_result_file,htp_baseline;
    unsigned max_new_tokens=32,tool_call_tokens=0;
    unsigned warmup_tokens=2,measure_tokens=8;
    unsigned cuda_device=0,cuda_vram_floor_mib=512,max_examples=128;
    std::string dataset_file;
    std::string token_exit_file;
    std::optional<KvConsumerPolicy> consumer;
    std::string accuracy_kind="completion";
    std::string e1_recovery_lane="primary";
    std::string baseline_order="reference_first";
    std::string experiment="ablation";
    bool ablation_explicit=false;
    unsigned ablation=5,capacity=2048;
    double tool_window_ms=-1,probe_timeout_ms=1000;
    bool matrix=false,help=false,reuse_prefix=true;
    bool reuse_tool_results=true;
    bool agent_handoff=false;
    unsigned agent_trials=0;
    unsigned prefill_batch=1;
    std::string throughput_path,decode_control;
    DeviceMode mode=DeviceMode::Unit;
    Json::Object file_values,overrides;
    PolicyConfig Effective(unsigned arm) const;
};
std::vector<std::string> CommandLineUtf8(int argc,char ** argv);
CliConfig ParseCli(const std::vector<std::string> &,CliTarget);
DeviceMode ParseDeviceMode(const std::string &);
const char * DeviceModeName(DeviceMode);
std::string CliHelp(CliTarget);
}
