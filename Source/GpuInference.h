#pragma once
#include "FastEnhancerBackend.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace dereverb
{
enum class GpuProvider { none, cuda, directML, coreML, migraphX, openVino, tensorRT };
// Discovery creates no model/session and submits no GPU work.
GpuProvider availableGpuProvider() noexcept;
const char* gpuProviderName(GpuProvider) noexcept;

class GpuController final
{
public:
    struct Slot;
    explicit GpuController(GpuProvider,std::string cacheDirectory={});
    ~GpuController();
    void setEnabled(bool);
    bool isRequested() const noexcept { return requested.load(); }
    bool isLoading() const noexcept;
    bool hasFailed() const noexcept { return failed.load(); }
    std::string status() const;
    void fail(const std::string&);
    std::shared_ptr<Slot> add(FastEnhancerFactory);
    const GpuProvider provider;
    const std::string cacheDirectory;
private:
    void run();
    std::atomic<bool> requested{false}, failed{false};
    mutable std::mutex mutex;
    std::condition_variable wake;
    std::vector<std::weak_ptr<Slot>> slots;
    std::string error;
    bool stopping=false;
    std::thread loader;
};

// CPU and GPU must implement exact stream-state transfer and identical timing.
std::unique_ptr<EnhancementBackend> makeGpuSwitchingBackend(
    std::unique_ptr<EnhancementBackend> cpu, FastEnhancerFactory gpu,
    std::shared_ptr<GpuController>);
}
