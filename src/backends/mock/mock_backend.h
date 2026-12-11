#pragma once
#include "runtime/backend.h"
#include "runtime/profile.h"
#include <atomic>
#include <functional>
#include <mutex>
#include <memory>
#include <set>

namespace heteroloop {
enum class MockFault { None, SyncFail, Timeout, StaleGeneration, PrefixMutation, EarlyToolReturn, EarlyVisibility };
struct MockProbe {
    std::mutex mutex;
    std::vector<uint64_t> order;
    std::vector<std::vector<int32_t>> token_batches;
    std::vector<std::thread::id> threads;
    std::atomic<unsigned> active{0}, max_active{0}, workspace_releases{0};
    std::atomic<unsigned> graph_builds{0},graph_hits{0},dmabuf_transfers{0},staging_transfers{0};
    std::atomic<MockFault> next_fault{MockFault::None};
    std::atomic<unsigned> wall_delay_ms{0};
    std::function<void()> on_execute;
    std::function<void(const GraphRequest &,StagedResult &)> transform_result;
};
class MockBackend : public ExecutionBackend {
public:
    MockBackend(Profile, bool gpu, std::shared_ptr<MockProbe> probe, unsigned words_per_layer = 4,ReferenceDomain domain=ReferenceDomain::HEXAGON,bool secondary_reference=false);
    static std::vector<float> MathHidden(int32_t token,unsigned position,unsigned depth);
    static uint16_t MathKV(int32_t token,unsigned position,unsigned round,unsigned word);
protected:
    void BindOwner(std::thread::id) override;
    StagedResult Execute(const GraphRequest &) override;
    bool Reset(uint64_t) override;
    void ReleaseWorkspace() override;
    void Shutdown() override;
private:
    void AssertOwner() const;
    Profile profile_;bool gpu_;std::shared_ptr<MockProbe> probe_;unsigned width_;
    std::thread::id owner_{};uint64_t generation_=1;
    std::set<std::string> graphs_;
};
class MockHTPBackend final : public MockBackend {
public: MockHTPBackend(Profile p,std::shared_ptr<MockProbe> s,unsigned w=4):MockBackend(std::move(p),false,std::move(s),w){}
};
class MockAdrenoBackend final : public MockBackend {
public: MockAdrenoBackend(Profile p,std::shared_ptr<MockProbe> s,unsigned w=4):MockBackend(std::move(p),true,std::move(s),w){}
};
} // namespace heteroloop
