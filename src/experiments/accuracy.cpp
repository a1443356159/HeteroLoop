#include "experiments/accuracy.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace heteroloop {
std::vector<AccuracyExample> LoadAccuracyDataset(const std::string & name,unsigned limit) {
    if(!limit)throw std::invalid_argument("accuracy example limit");
    const auto path=std::filesystem::u8path(name);
    if(std::filesystem::file_size(path)>64*1024*1024)throw std::invalid_argument("accuracy dataset exceeds 64MiB");
    std::ifstream input(path);if(!input)throw std::runtime_error("cannot read accuracy dataset");
    std::vector<AccuracyExample> rows;std::set<std::string> ids;std::string line;
    while(rows.size()<limit&&std::getline(input,line)) {
        if(line.empty())continue;
        if(line.size()>1024*1024)throw std::invalid_argument("accuracy record exceeds 1MiB");
        if(rows.empty()&&line.compare(0,3,"\xef\xbb\xbf")==0)line.erase(0,3);
        const auto j=Json::Parse(line);
        if(j.object().size()!=3)throw std::invalid_argument("accuracy fields must be id/prompt/completion");
        AccuracyExample row{j.at("id").string(),j.at("prompt").string(),j.at("completion").string()};
        if(row.id.empty()||row.prompt.empty()||row.completion.empty()||!ids.insert(row.id).second)
            throw std::invalid_argument("empty/duplicate accuracy example");
        rows.push_back(std::move(row));
    }
    if(rows.empty())throw std::invalid_argument("empty accuracy dataset");
    return rows;
}
namespace {
double log_normalizer(const std::vector<float> & values) {
    for(float v:values)if(!std::isfinite(v))throw std::invalid_argument("nonfinite accuracy logits");
    const double maximum=*std::max_element(values.begin(),values.end());double total=0;
    for(float v:values)total+=std::exp(double(v)-maximum);
    return maximum+std::log(total);
}
Json finite(double value){return std::isfinite(value)?Json(value):Json();}
}
Json AccuracyMetrics::Add(const std::vector<float> & ref,const std::vector<float> & candidate,int32_t target) {
    if(ref.empty()||ref.size()!=candidate.size()||target<0||size_t(target)>=ref.size())throw std::invalid_argument("accuracy logits/target shape");
    const auto rz=log_normalizer(ref),cz=log_normalizer(candidate);
    const auto rp=int32_t(std::max_element(ref.begin(),ref.end())-ref.begin());
    const auto cp=int32_t(std::max_element(candidate.begin(),candidate.end())-candidate.begin());
    double kl=0,squared=0,maximum=0;
    for(size_t i=0;i<ref.size();++i){
        const double delta=double(candidate[i])-ref[i];squared+=delta*delta;maximum=std::max(maximum,std::abs(delta));
        kl+=std::exp(double(ref[i])-rz)*((double(ref[i])-rz)-(double(candidate[i])-cz));
    }
    kl=std::max(0.0,kl);const auto rn=rz-ref[size_t(target)],cn=cz-candidate[size_t(target)];
    ++tokens_;values_+=ref.size();agreement_+=rp==cp;reference_correct_+=rp==target;candidate_correct_+=cp==target;
    reference_nll_+=rn;candidate_nll_+=cn;kl_+=kl;squared_+=squared;max_abs_=std::max(max_abs_,maximum);
    return Json::Object{{"target",int(target)},{"reference_top1",int(rp)},{"candidate_top1",int(cp)},
        {"reference_nll",rn},{"candidate_nll",cn},{"kl_reference_to_candidate",kl},
        {"logit_max_abs",maximum},{"logit_rmse",std::sqrt(squared/ref.size())},{"top1_agreement",rp==cp}};
}
Json AccuracyMetrics::Summary() const {
    if(!tokens_)throw std::logic_error("no scored accuracy tokens");
    return Json::Object{{"teacher_forced",true},{"scored_tokens",double(tokens_)},{"top1_agreement",double(agreement_)/tokens_},
        {"reference_token_accuracy",double(reference_correct_)/tokens_},{"candidate_token_accuracy",double(candidate_correct_)/tokens_},
        {"reference_mean_nll",reference_nll_/tokens_},{"candidate_mean_nll",candidate_nll_/tokens_},
        {"reference_perplexity",finite(std::exp(reference_nll_/tokens_))},{"candidate_perplexity",finite(std::exp(candidate_nll_/tokens_))},
        {"mean_kl_reference_to_candidate",kl_/tokens_},{"logit_max_abs",max_abs_},{"logit_rmse",std::sqrt(squared_/values_)}};
}
}
