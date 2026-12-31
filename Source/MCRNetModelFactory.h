#pragma once
#include "CpuRuntime.h"
#include "ModelOrder.h"
#include <mcrnet/Inference.h>
#include <mcrnet/MCRNetHistory.h>
#include <DeReverbModels.h>
#include <DeReverbPreview.h>
#include <stdexcept>
#include <utility>

namespace dereverb
{
static_assert (LargeHistory::preview == 94, "Maximum needs the 94-hop MCRNet streaming engine");
inline RoomWeights embeddedRoomWeights()
{
    using namespace DeReverbModels;
    return { { room_broad_bin, room_broad_binSize }, { room_delay_bin, room_delay_binSize },
             { room_adaptive_bin, room_adaptive_binSize },
             { room_delay_quality_a_bin, room_delay_quality_a_binSize },
             { room_delay_quality_b_bin, room_delay_quality_b_binSize } };
}

inline mcrnet::Model embeddedModel (int index)
{
    using namespace DeReverbModels;
    const auto slot = static_cast<RoomModel> (index);
    switch (slot)
    {
        case RoomModel::wide:
            return { slot, { mcrsn_wide_127500_onnx, mcrsn_wide_127500_onnxSize }, "Wide MCRNet RIR 127.5k", widePreview };
        case RoomModel::alternate:
            return { slot, { mcrsn_wide_alt_122500_onnx, mcrsn_wide_alt_122500_onnxSize }, "Wide MCRNet RIR 144/256 122.5k", alternatePreview };
        case RoomModel::fast:
            return { slot, { mcrsn_compact_140000_onnx, mcrsn_compact_140000_onnxSize }, "Compact MCRNet RIR 140k" };
        case RoomModel::large:
            return { slot, { mcrsn_large_rir_77500_onnx, mcrsn_large_rir_77500_onnxSize }, "Large MCRNet RIR 77.5k" };
        default: throw std::runtime_error("Unknown embedded model");
    }
}

// A factory creates independent streams for a single prepared model.
inline BackendFactory makeEmbeddedFactory (int mode, int threads = 0, SilenceTail tail = {},
    std::shared_ptr<GpuController> gpu = {}, CpuRuntime runtime = defaultCpuRuntime,
    std::shared_ptr<CpuSharing> sharing = {})
{
    return mcrnet::makeFactory (embeddedModel (mode), runtime, threads, std::move (tail), std::move (gpu),
                                std::move (sharing));
}

inline BackendFactory makeEmbeddedGpuFactory (int mode, GpuProvider provider, int threads = 0,
                                               SilenceTail tail = {}, mcrnet::GpuOptions options = {})
{
    return mcrnet::makeDeviceFactory (embeddedModel (mode), provider, threads, std::move (tail), std::move (options));
}
}
