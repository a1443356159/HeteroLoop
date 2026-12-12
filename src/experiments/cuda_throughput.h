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
// Keep only scalar counters on the timed path, never a reference to KV or logits.
struct DecodeSample {
    DecodeTimings d;
    int32_t prediction=0;
    unsigned depth=0;
    double wall=0,tick=0,graph=0,backend=0,queue=0,workspace=0,import=0,prepare=0,publish=0;
    DecodeSample()=default;
    DecodeSample(const StepOutput &,double duration,double clock_ms);
    void Emit(TelemetryEmitter &,const std::string & arm,const std::string & id,unsigned trial,unsigned pos) const;
};
void RunCudaDecodeProfile(const CliConfig &,const Profile &,const std::vector<WideExample> &,TelemetryEmitter &);
void RunCudaWideSuite(const CliConfig &,const std::vector<WideExample> &,TelemetryEmitter &,bool timed);
void RunCudaRecoverySuite(const CliConfig &,const Profile &,const std::vector<int32_t> &,TelemetryEmitter &);
void RunCudaThroughput(const CliConfig &,const Profile &,const std::vector<int32_t> &,TelemetryEmitter &);
struct NativeSample {int32_t token;double backend_ms,admission_ms;};
using NativeStep=std::function<NativeSample(const std::vector<int32_t> &,unsigned)>;
void RunCudaLoopSuite(const CliConfig &,const std::vector<int32_t> &,TelemetryEmitter &,const NativeStep &);
}
