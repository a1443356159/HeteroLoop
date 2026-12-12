#pragma once
#include "runtime/cli_config.h"
#include "runtime/engine.h"
namespace heteroloop {
void RunCudaThroughput(const CliConfig &,const Profile &,const std::vector<int32_t> &,TelemetryEmitter &);
using NativeStep=std::function<int32_t(const std::vector<int32_t> &,unsigned)>;
void RunCudaLoopSuite(const CliConfig &,const std::vector<int32_t> &,TelemetryEmitter &,const NativeStep &);
}
