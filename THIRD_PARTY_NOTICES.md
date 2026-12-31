# Third-party notices

For copyright concerns about DeReverb or its training data, see the
[contact notice](Licenses/Copyright-Contact.txt).

## Embedded models and training data

The build embeds four MCRNet networks and five room filter weight files by RusAD.
The [model manifest](Models/selected_models.json) identifies the exact checkpoints.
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

## ONNX Runtime

Copyright Microsoft Corporation. MIT license.
<https://github.com/microsoft/onnxruntime>

The runtime is distributed with
`ONNXRuntime-MIT.txt` and `ONNXRuntime-ThirdPartyNotices.txt` copied from its
official release. Optional GPU providers vary by build and platform.

## KissFFT

Copyright Mark Borgerding and contributors. BSD-3-Clause license.
<https://github.com/mborgerding/kissfft>

The FFT tests use KissFFT as an independent reference. The license is in
`Licenses/KissFFT-BSD-3-Clause.txt` and the source `COPYING`.

## JUCE

Copyright Raw Material Software Limited / its licensors.
<https://github.com/juce-framework/JUCE>

DeReverb uses JUCE 8.0.12. JUCE is available under AGPLv3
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
