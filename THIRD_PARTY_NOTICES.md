# Third-party notices

## DPDFNet

DPDFNet by Daniel Rika, Nino Sapir and Ido Gus / Ceva Inc.
<https://github.com/ceva-ip/DPDFNet>
<https://huggingface.co/Ceva-IP/DPDFNet>

The embedded `dpdfnet2_48khz_hr.onnx` and `dpdfnet8_48khz_hr.onnx` checkpoints are published under Apache-2.0.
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

The CPU runtime is distributed unmodified inside the macOS bundle, with
`ONNXRuntime-MIT.txt` and `ONNXRuntime-ThirdPartyNotices.txt` copied from its
official release. No CUDA, Core ML or DirectML provider is enabled.

## KissFFT

Copyright Mark Borgerding and contributors. BSD-3-Clause license.
<https://github.com/mborgerding/kissfft>

Full license: `Licenses/KissFFT-BSD-3-Clause.txt` and the source `COPYING`.

## JUCE

Copyright Raw Material Software Limited / its licensors.
<https://github.com/juce-framework/JUCE>

This prototype uses the workspace's JUCE 8.0.12. JUCE is available under AGPLv3
or commercial terms; consult the supplied JUCE license. This project does not
grant rights to relicense JUCE under the model's Apache-2.0 license.

Modified JUCE component (2026-10-23): `cmake/PrefetchClient.cmake` generates a
local copy of the VST3 client with kPrefetch mapped to non-realtime processing
alongside kOffline, so unpaced host callbacks drain neural inference correctly.
The original JUCE source and its copyright/license headers are retained.

## r8brain-free-src and PFFFT double

Copyright (c) 2013-2026 Aleksey Vaneev. MIT license.
<https://github.com/avaneev/r8brain-free-src>

Version 7.4, commit `26f847bf05853fa9e69a90c088c51a2ee46f3c97`, matching the
PeakGuard implementation. DeReverb uses linear-phase conversion with a 3%
transition band, 90 dB stopband attenuation and the bundled double-precision
PFFFT backend. No change was made to the r8brain source.

Sample rate converter designed by Aleksey Vaneev of Voxengo.

Full license: `Licenses/r8brain-MIT.txt`. Copyright/redistribution terms for
the bundled PFFFT/FFTPACK implementation are in
`Licenses/r8brain-PFFFT-FFTPACK.txt`.
