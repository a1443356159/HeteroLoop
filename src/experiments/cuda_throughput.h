#pragma once
#include "runtime/cli_config.h"
#include "runtime/engine.h"
namespace heteroloop {
void RunCudaThroughput(const CliConfig &,const Profile &,const std::vector<int32_t> &,TelemetryEmitter &);
}
