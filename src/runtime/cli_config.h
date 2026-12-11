#pragma once
#include "runtime/policy.h"
namespace heteroloop {
enum class CliTarget { Replay, Android };
enum class DeviceMode { Unit, Equivalence, QoS, ToolWait, Matrix, WeightAudit, Generate, Baseline };
struct CliConfig {
    std::string profile="profiles/plk110_sm8850_ouro14_q4.json",trace="B",load="Idle",output;
    std::string model,prompt_file,foreground_socket,cl_cache=".cl_cache";
    std::string tool_result_file;
    unsigned max_new_tokens=32;
    unsigned warmup_tokens=2,measure_tokens=8;
    std::string baseline_order="reference_first";
    std::string experiment="ablation";
    bool ablation_explicit=false;
    unsigned ablation=5,capacity=2048;
    double tool_window_ms=-1,probe_timeout_ms=1000;
    bool matrix=false,help=false;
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
