#pragma once
#include "runtime/backend.h"
#include <functional>

namespace heteroloop {
// Stable, host-buildable seam. The patched backend is injected, never downloaded at configure time.
struct LlamaCppHooks {
    std::function<void()> initialize;
    std::function<StagedResult(const GraphRequest &)> run;
    std::function<bool(uint64_t)> reset;
    std::function<void()> release_workspace,shutdown;
    std::function<std::vector<uint8_t>(const GraphRequest &)> resident;
    std::function<NativeKvExport()> native_storage;
    std::function<StagedResult(const GraphRequest &,StagedResult &)> paired;
    std::function<NativeKvTail()> native_tail;
};
class LlamaCppAdapter final : public ExecutionBackend {
public:
    explicit LlamaCppAdapter(LlamaCppHooks,bool gpu=false,ReferenceDomain domain=ReferenceDomain::HEXAGON,bool secondary_reference=false);
protected:
    void BindOwner(std::thread::id) override;
    StagedResult Execute(const GraphRequest &) override;
    StagedResult ExecuteWithPrevious(const GraphRequest &,StagedResult &) override;
    NativeKvExport NativeStorage() override {
        AssertOwner();return !gpu_&&hooks_.native_storage?hooks_.native_storage():NativeKvExport{};
    }
    NativeKvTail NativeTail() override {
        AssertOwner();return !gpu_&&hooks_.native_tail?hooks_.native_tail():NativeKvTail{};
    }
    std::vector<uint8_t> ResidentRows(const GraphRequest & r) override {
        AssertOwner();return !gpu_&&hooks_.resident?hooks_.resident(r):std::vector<uint8_t>{};
    }
    bool Reset(uint64_t) override;
    void ReleaseWorkspace() override;
    void Shutdown() override;
private:
    void AssertOwner() const;
    LlamaCppHooks hooks_;bool gpu_;std::thread::id owner_{};
};
} // namespace heteroloop
