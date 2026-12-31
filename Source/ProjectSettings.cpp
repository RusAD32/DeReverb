#include "ProjectSettings.h"
#include "ReaperHost.h"
#include <mutex>

namespace dereverb
{
// The host may connect or destroy a plug-in off the message thread. Keep
// registry access brief and never hold its lock across a host call.
struct ProjectSettings::Endpoint
{
    static inline std::mutex mutex;
    static inline std::vector<std::weak_ptr<Endpoint>> members;
    std::shared_ptr<ReaperHost> host;
    bool registered = false;

    // Only the message thread sends or consumes these values.
    void* destination = nullptr;
    std::optional<Values> incoming;

    void* project() const
    {
        std::shared_ptr<ReaperHost> owner;
        {
            const std::lock_guard lock (mutex);
            owner = host;
        }
        // REAPER inserts the FX into its track after VST3 initialization.
        // Query the live parent on demand. Never dereference a project handle.
        return owner ? owner->getReaperParent (3) : nullptr;
    }
};

ProjectSettings::ProjectSettings() : endpoint (std::make_shared<Endpoint>()) {}

void ProjectSettings::setIHostApplication (Steinberg::FUnknown* host)
{
    void* raw = nullptr;
    std::shared_ptr<ReaperHost> next;
    if (host && host->queryInterface (reaperHostId, &raw) == Steinberg::kResultOk && raw)
        next.reset (static_cast<ReaperHost*> (raw), [] (ReaperHost* ref) { ref->release(); });

    const std::lock_guard lock (Endpoint::mutex);
    if (next && ! endpoint->registered)
    {
        std::erase_if (Endpoint::members, [] (const auto& member) { return member.expired(); });
        Endpoint::members.push_back (endpoint);
        endpoint->registered = true;
    }
    endpoint->host.swap (next);
}

bool ProjectSettings::available() const { return endpoint->project() != nullptr; }

int ProjectSettings::send (Values settings)
{
    const auto key = endpoint->project();
    if (! key) return 0;
    std::vector<std::shared_ptr<Endpoint>> peers;
    {
        const std::lock_guard lock (Endpoint::mutex);
        for (auto& weak : Endpoint::members)
            if (auto peer = weak.lock()) peers.push_back (std::move (peer));
    }
    int count = 0;
    endpoint->incoming.reset();
    for (auto& peer : peers)
    {
        if (peer == endpoint || peer->project() != key) continue;
        peer->destination = key;
        peer->incoming = settings;
        ++count;
    }
    return count;
}

std::optional<ProjectSettings::Values> ProjectSettings::take()
{
    // One empty check on the existing message timer when idle. A track
    // moved to another project before delivery must not inherit the update.
    if (! endpoint->incoming) return {};
    auto result = std::exchange (endpoint->incoming, std::nullopt);
    return endpoint->project() == endpoint->destination ? result : std::nullopt;
}
}
