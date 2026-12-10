#include "platform/sm8850/weight_sharing_auditor.h"
namespace heteroloop {
bool WeightAuditReport::scheme_b() const {for(const auto & c:checks)if(!c.known||!c.passed)return false;return true;}
Json WeightAuditReport::ToJson() const {
    Json::Array a;const char * names[]={"htp_repack_buffer_exposed","shared_handle_dual_mappable","opencl_npu_q4_0_layout","htp_no_hidden_weight_copy"};
    for(size_t i=0;i<checks.size();++i)a.emplace_back(Json::Object{{"condition",names[i]},{"known",checks[i].known},{"passed",checks[i].known&&checks[i].passed},{"evidence",checks[i].evidence}});
    return Json::Object{{"mode","weight_audit"},{"scheme",scheme_b()?"B":"A"},{"read_only",true},{"checks",std::move(a)}};
}
WeightAuditReport WeightSharingAuditor::Inspect(const std::array<Query,4> & queries) {
    WeightAuditReport r;
    for(size_t i=0;i<queries.size();++i) {
        if(queries[i]) {
            try{r.checks[i]=queries[i]();}catch(const std::exception & e){r.checks[i]={false,false,e.what()};}
        }
    }
    return r;
}
}
