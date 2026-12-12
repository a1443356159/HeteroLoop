#pragma once
#include "runtime/types.h"
#include "telemetry/json.h"
#include <optional>

namespace heteroloop {
class Profile {
public:
    static Profile Load(const std::string & path);
    static Profile FromJson(Json);
    const ModelLayout & layout() const {return layout_;}
    double FixedBlock(unsigned length,bool output) const;
    std::optional<double> GetProfile(const std::string & key) const;
    double HtpRound(unsigned length) const;
    double GpuBatch(unsigned length, unsigned batch) const;
    double staging_ms() const;
private:
    Json data_;
    ModelLayout layout_;
};
} // namespace heteroloop
