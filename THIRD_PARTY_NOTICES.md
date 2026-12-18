# Third-party notices

For copyright concerns about DeReverb or its training data, see the
[contact notice](Licenses/Copyright-Contact.txt).

## Embedded models and training data

The current build uses RusAD's Compact MCRNet 130k, Wide MCRNet 120k,
alternate Wide MCRNet 115k, Large Joint MCRNet 75k and three room estimators.
The [training credits](Licenses/TrainingData/TrainingData.txt)
identify the voice recordings, room responses, authors, preparation steps
and source terms. [License texts](Licenses/TrainingData/) accompany the credits.
The software licenses below apply to their respective components.

**You must comply with [Section 2 of the Langswap Dialogs OpenRAIL license](Licenses/TrainingData/LangswapOpenRAIL.md#2-use-restrictions-attachment-a)
when using these models or their outputs.** Section 3 requires anyone distributing
a covered derivative to supply the complete license to every recipient and
require them to comply with Section 2. Keep the full text with any such copy.

### Release considerations

The project used these sources for noncommercial research. NUS-48E specifies
research use only. [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut)
has separate terms for its recordings. Permission to release trained weights
for general plug-in use remains unconfirmed for both. Check the noncommercial
and ShareAlike conditions identified in the credits, including rights in the
underlying performances, and verify the individual OpenAIR venue terms before
public distribution. The notices do not provide that clearance.

## NUS-48E research acknowledgment

The research behind Models A, B, C and D used sung and spoken recordings
from NUS-48E, developed at the Sound and Music Computing Laboratory,
National University of Singapore.

Zhiyan Duan, Haotian Fang, Bo Li, Khe Chai Sim and Ye Wang.
[The NUS Sung and Spoken Lyrics Corpus: A Quantitative Comparison of Singing and Speech](https://doi.org/10.1109/APSIPA.2013.6694316).
APSIPA Annual Summit and Conference, 2013.

## VST 3 SDK

Copyright © 2025 Steinberg Media Technologies GmbH.
The [MIT license](Licenses/VST3-MIT.txt) accompanies the SDK notices.

## FastEnhancer (0.8 comparison build)

Copyright (c) 2025 AHN Sung Hwan. MIT license.
<https://github.com/aask1357/fastenhancer>

Source revision: `85d98a689a85b956dec384f258b075859ca50263`.
Full license: `Licenses/FastEnhancer-MIT.txt`.
The native C++ frontend adapts the author's periodic Hann STFT/ISTFT and
explicit recurrent-cache inference contract. The 0.8 comparison used Fresh
Small step 64000 and an earlier causal TCN at step 96000. The current
four-model build embeds neither of those checkpoints.

## DPDFNet

DPDFNet by Daniel Rika, Nino Sapir and Ido Gus / Ceva Inc.
<https://github.com/ceva-ip/DPDFNet>
<https://huggingface.co/Ceva-IP/DPDFNet>

The historical `dpdfnet2_48khz_hr.onnx` and `dpdfnet8_48khz_hr.onnx` checkpoints are published under Apache-2.0. They are not embedded in the current build.
The native backend and independent validation script adapt the upstream
normalization-state initialization, Vorbis window, and streaming STFT/ISTFT
procedure. The native implementation adds left startup padding and explicit
model-delay accounting; it does not copy the upstream per-call resampling path.

Upstream source revision: `9bd9844a227bb6aa57e55588d8d0e961fcff1c46`.
Model revision: `dd6818d00f50c836fed43a6243ebe49116de5964`.

Full license: `Licenses/DPDFNet-APACHE-2.0.txt`.

## ONNX Runtime

Copyright Microsoft Corporation. MIT license.
<https://github.com/microsoft/onnxruntime>

The runtime is distributed with
`ONNXRuntime-MIT.txt` and `ONNXRuntime-ThirdPartyNotices.txt` copied from its
official release. Optional GPU providers vary by build and platform.

## KissFFT

Copyright Mark Borgerding and contributors. BSD-3-Clause license.
<https://github.com/mborgerding/kissfft>

Full license: `Licenses/KissFFT-BSD-3-Clause.txt` and the source `COPYING`.

## JUCE

Copyright Raw Material Software Limited / its licensors.
<https://github.com/juce-framework/JUCE>

This prototype uses the workspace's JUCE 8.0.12. JUCE is available under AGPLv3
or commercial terms. See [the supplied JUCE license](Licenses/JUCE-LICENSE.md).

Modified JUCE component (2026-10-23): `cmake/PrefetchClient.cmake` generates a
local copy of the VST3 client with kPrefetch mapped to non-realtime processing
alongside kOffline, so unpaced host callbacks drain neural inference correctly.
The original JUCE source and its copyright/license headers are retained.

## r8brain-free-src and PFFFT

Copyright (c) 2013-2026 Aleksey Vaneev. MIT license.
<https://github.com/avaneev/r8brain-free-src>

Version 7.4, commit `26f847bf05853fa9e69a90c088c51a2ee46f3c97`, matching the
PeakGuard implementation. DeReverb uses linear-phase conversion with a 3%
transition band, 90 dB stopband attenuation and the bundled double-precision
PFFFT backend. The same bundled PFFFT sources now provide float transforms for
neural backends and double transforms for the room postfilter. Vendor source
files remain unchanged. CMake generates a private double-only implementation
header with floating-literal `f` suffixes removed: the bundled implementation's
`#define float double` otherwise leaves those constants rounded to float precision.
The generated header retains the original copyright/license notices.

Sample rate converter designed by Aleksey Vaneev of Voxengo.

Full license: `Licenses/r8brain-MIT.txt`. Copyright/redistribution terms for
the bundled PFFFT/FFTPACK implementation are in
`Licenses/r8brain-PFFFT-FFTPACK.txt`.

## Ultimate Vocal Remover / UVR De-Reverb

UVR-De-Reverb-aufr33-jarredou, by aufr33 and jarredou. Credit to UVR and all
its developers, and tsurumeso for the original VR Architecture.
<https://github.com/Anjok07/ultimatevocalremovergui>

The author README declares the code MIT-licensed and explicitly requests MIT
credit from third-party developers using their models. Its declaration and
credits are preserved in `Licenses/UVR-upstream-README.md`; standard MIT terms
and provenance are in `Licenses/UVR-MIT.txt`. The pinned repository contains no
separate LICENSE file. Export uses unchanged checkpoint weights and the
upstream network classes and crop helper, with a new multiband waveform graph.

Source revision: `a5f88453bfb2b38b05a965bcf67727243e0cbf19`.
Checkpoint mirror revision: `929e057b81aa49bc2e6490bef8671f47b2c120f6`.
Checkpoint SHA256: `fff726b0adf09f2eadc2151645557db81e1a01fe15d91f9bbbfa9b50a007f1fd`.
<https://huggingface.co/Politrees/UVR_resources/tree/main/models/VR_Arch>

Model parameter mapping: python-audio-separator revision
`465b60f0271e880a7289a2c9aaeb13817c3b2bed`, `4band_v4_ms_fullband`.
Its checkpoint hash maps to the primary stem **Dry**, with nout=32/nout_lstm=128.
<https://github.com/nomadkaraoke/python-audio-separator>

## OpenVINO CPU and oneTBB

OpenVINO 2026.4.1, copyright Intel Corporation and contributors, Apache-2.0.
<https://github.com/openvinotoolkit/openvino>

Linux and Windows builds include the native OpenVINO runtime, frontend
and threading libraries. The CPU path uses FP32 for all four models.
Some builds also include the GPU plugin.

Pinned official PyPI wheel SHA256 values are in `scripts/fetch_openvino.py`.
The wheel supplies the C++ headers, CMake targets and native libraries; its
CPython tag does not make Python a runtime dependency for the C++ plugin.
Full licence: `Licenses/OpenVINO-APACHE-2.0.txt`. The wheel's oneDNN, oneTBB and
runtime third-party notices are in `Licenses/OpenVINO-third-party/`.
