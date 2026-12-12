#pragma once
#include "runtime/cli_config.h"
#include "runtime/engine.h"
namespace heteroloop {
constexpr unsigned kLoopArms=8;
constexpr unsigned kRecoveryTrials=6;
constexpr unsigned kWideTrials=5;
struct WideExample {
    std::string id;
    std::vector<int32_t> prefix,inputs,targets;
};
void RunCudaWideSuite(const CliConfig &,const std::vector<WideExample> &,TelemetryEmitter &,bool timed);
void RunCudaRecoverySuite(const CliConfig &,const Profile &,const std::vector<int32_t> &,TelemetryEmitter &);
void RunCudaThroughput(const CliConfig &,const Profile &,const std::vector<int32_t> &,TelemetryEmitter &);
struct NativeSample {int32_t token;double backend_ms,admission_ms;};
using NativeStep=std::function<NativeSample(const std::vector<int32_t> &,unsigned)>;
void RunCudaLoopSuite(const CliConfig &,const std::vector<int32_t> &,TelemetryEmitter &,const NativeStep &);
}
