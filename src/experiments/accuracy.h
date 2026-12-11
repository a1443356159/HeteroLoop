#pragma once
#include "telemetry/json.h"
#include <cstdint>
#include <string>
#include <vector>

namespace heteroloop {
struct AccuracyExample {std::string id,prompt,completion;};
std::vector<AccuracyExample> LoadAccuracyDataset(const std::string &,unsigned limit);
// Fixed-history conditional next-token evaluation. No sampled trajectory is
// substituted for the gold continuation, and no task/Agent EM is claimed.
class AccuracyMetrics {
public:
    Json Add(const std::vector<float> & reference,const std::vector<float> & candidate,int32_t target);
    Json Summary() const;
private:
    uint64_t tokens_=0,values_=0,agreement_=0,reference_correct_=0,candidate_correct_=0;
    double reference_nll_=0,candidate_nll_=0,kl_=0,squared_=0,max_abs_=0;
};
}
