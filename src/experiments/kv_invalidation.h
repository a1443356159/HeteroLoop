#pragma once
#include "runtime/htp_owner.h"
#include "telemetry/json.h"

namespace heteroloop {
// A disposable CUDA-only diagnostic. No experimental cache is returned to a session.
Json MeasureKvInvalidation(std::unique_ptr<ExecutionBackend>,std::shared_ptr<PhysicalMemoryLedger>,
    const PolicyConfig &,unsigned capacity,unsigned words_per_layer,
    const std::vector<int32_t> & prompt,int32_t target,unsigned source);
}
