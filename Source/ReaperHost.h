#pragma once
#include <pluginterfaces/base/funknown.h>

namespace dereverb
{
// REAPER VST3 extension ABI, https://github.com/justinfrankel/reaper-sdk/blob/main/sdk/reaper_vst3_interfaces.h
struct ReaperHost : Steinberg::FUnknown
{
    virtual void* PLUGIN_API getReaperApi (const char*) = 0;
    virtual void* PLUGIN_API getReaperParent (Steinberg::uint32) = 0;
    virtual void* PLUGIN_API reaperExtended (Steinberg::uint32, void*, void*, void*) = 0;
};
inline constexpr Steinberg::TUID reaperHostId = INLINE_UID (0x79655E36, 0x77EE4267, 0xA573FEF7, 0x4912C27C);
}
