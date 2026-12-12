#pragma once
#include "runtime/backend.h"
#include "runtime/token_exit.h"

namespace heteroloop {
// Prefix tensors are frozen by KvManager. For last_loop only core[0] is
// populated, regardless of the depth currently stored at that position.
struct ModuleRow {
    std::vector<uint16_t> input,output;
    std::array<std::vector<uint16_t>,kRounds> core;
};
struct ModuleInputs {
    std::shared_ptr<void> charge;
    ModuleTask task=ModuleTask::Decode;
    unsigned width=0;
    TokenExitPolicy guard;
    std::vector<ModuleRow> prefix;
    std::vector<KVSlice> unpublished;
    std::vector<uint16_t> input_kv;
};
struct ModuleActivation {
    std::vector<float> hidden;
    std::vector<uint16_t> kv;
};
// Synchronous primitives execute exclusively on the existing admitted worker.
// The adapter owns loop boundaries, latent gating and the one final readout.
class RecurrentModelAdapter : public ExecutionBackend {
public:
    RecurrentModelAdapter(ModelLayout l,ReferenceDomain d,bool native=true):ExecutionBackend(d,native),layout_(l){
        l.Validate();if(!l.segmented())throw std::invalid_argument("expected segmented model");
    }
    ModelLayout layout() const final {return layout_;}
    static double LatentDistance(const std::vector<float> &,const std::vector<float> &);
protected:
    virtual ModuleActivation RunPrelude(const GraphRequest &)=0;
    virtual ModuleActivation RunCore(const GraphRequest &,unsigned round,const std::vector<float> & input,
                                     const std::vector<float> & state)=0;
    virtual ModuleActivation RunCoda(const GraphRequest &,const std::vector<float> & state)=0;
    virtual std::vector<float> RunHead(const std::vector<float> &)=0;
private:
    StagedResult Execute(const GraphRequest &) final;
    ModelLayout layout_;
};
}
