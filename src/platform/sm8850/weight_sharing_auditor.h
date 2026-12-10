#pragma once
#include "telemetry/json.h"
#include <array>
#include <functional>
namespace heteroloop {
struct WeightAuditCheck {bool known=false,passed=false;std::string evidence="backend does not expose evidence";};
struct WeightAuditReport {
    std::array<WeightAuditCheck,4> checks{};
    bool scheme_b() const;
    Json ToJson() const;
};
class WeightSharingAuditor {
public:
    // Read-only queries only: no test allocation, tensor writes, or graph submission.
    using Query=std::function<WeightAuditCheck()>;
    static WeightAuditReport Inspect(const std::array<Query,4> & queries={});
};
}
