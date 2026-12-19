# DeReverb developer guide

[Back to DeReverb](../README.md)

## Model versions and compatibility

Dereverberation VST3 with four embedded 48 kHz MCRNet models. Factory defaults
are **Quality A** (internal model B) with **Auto Learn** on. Fast defaults to
**Light**. Quality A, Quality B and Maximum default to **Full**.

| Menu | Saved ID | Checkpoint | Added neural lookahead |
| --- | --- | --- | ---: |
| Fast | A | Compact 130k | 1,024 samples |
| Quality A | B | Wide 120k, 128 per-band and 384 global units | 4,096 samples |
| Quality B | C | Wide 115k, 144 per-band and 256 global units | 4,096 samples |
| Maximum (very slow) | D | Large Joint 75k | 81,920 samples |

**Try B** switches from Quality A to Quality B. **Try A** switches back.
Compare the same recording with both. Their overall quality is similar and
individual voices can favor either layout. Stop playback before switching
models. A different model needs its own room estimate. Single model letters
in older measurements and project data refer to the saved IDs above.

All four models use FP32 and 512-sample hops. A uses its existing alignment
delay for the extra two hops. The paired-room TCN previously in C has been
replaced. Saved selections retain their letters, so older sessions using A
or C will sound different. C also has a longer delay than the previous C.
Keep a copy of the previous plug-in to reproduce older renders.
Linux and Windows default to OpenVINO on the CPU and also offer ONNX Runtime.
The macOS build uses ONNX Runtime on the CPU.
The model files are hash-checked against
[Models/selected_models.json](../Models/selected_models.json) during configuration.
[Models/plugin_models.json](../Models/plugin_models.json) records the current model
mapping and latency settings. Older exports and research scripts are retained
for historical experiments; they are not the active model set.

No Python, model downloads or GPU are required during playback. PFFFT performs
3,072-point MCRNet transforms. r8brain handles other supported host sample rates.

## MCRNet inference dependency

The separate [MCRNet-Inference](https://github.com/RusAD32/MCRNet-Inference) C++20 repository supplies the
`mcrnet::inference` static library. It handles neural inference, model
timing, GPU switching, resampling, streaming state and room learning.
DeReverb owns the embedded model selection, host integration, spectral
stage, controls and saved project state. The exported ONNX filenames retain
their original `mcrsn_` prefix for compatibility with the checkpoint
manifests. Building DeReverb does not require the training repository.

You need read access to both repositories. For local development,
clone them into adjacent directories.

```sh
git clone https://github.com/RusAD32/DeReverb.git
git clone https://github.com/RusAD32/MCRNet-Inference.git
cd DeReverb
```

CMake uses that working tree directly. To use a checkout elsewhere, pass
`-DMCRNET_SOURCE_DIR=/path/to/MCRNet-Inference`. To fetch an exact revision,
pass `-DMCRNET_GIT_REPOSITORY=https://github.com/RusAD32/MCRNet-Inference.git`
instead of cloning the second repository.
The local source override takes precedence. [cmake/MCRNet.cmake](../cmake/MCRNet.cmake)
pins the Git revision. Use a fresh build directory when changing source mode.

## Build

Use CMake 3.22+, Ninja and a C++20 compiler. Linux also needs the usual JUCE
system dependencies (ALSA, X11 extensions, fontconfig). From this repository:

```sh
python3 scripts/fetch_dependencies.py --skip-legacy-models
python3 scripts/fetch_openvino.py  # Linux/Windows; not needed on macOS
cmake --preset linux-release-x64 -DDEREVERB_INFERENCE_THREADS=1
cmake --build --preset linux-release-x64 -j 4
ctest --preset linux-release-x64
```

The VST3 is under
`build/linux-release-x64/DeReverb_artefacts/Release/VST3/DeReverb.vst3`.
Install the complete bundle, retaining runtime libraries and license files.
Reload the plugin or restart the host after replacing a build.

Presets also exist for Windows x64 and macOS arm64. See
[windows-build.md](../windows-build.md) for the Linux-to-Windows toolchain and bundle
packaging. Current changes were checked on Linux and in Windows binaries under
Wine; that does not establish native Windows ASIO or current macOS validation.

Relevant checks include engine starvation/overflow handling, Safe mode buffering,
latency-aligned dry output, state migration, editor controls and VST3 lifecycle.
Focused checks for saved settings and Safe mode are available separately.

```sh
build/linux-release-x64/DeReverbProcessorTests --settings-only
build/linux-release-x64/DeReverbProcessorTests --safe-mode-only
```

The checked-in CMake version remains 0.9.0. Training data, checkpoints, local
listening renders and binary build archives are not required to build the plugin.
See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and [Licenses](../Licenses).

## GitHub release builds

The **Release VST3 binaries** workflow runs on creation of a tag (any name)
and on publication of a GitHub release, including a prerelease. Branch pushes,
pull requests, tag updates and deletions do not build binaries. Tag creation
and release publication are separate events, so doing both can produce two runs.
The workflow uses GitHub-hosted runners and keeps the packaged plug-ins and
validation logs under **Actions → Release VST3 binaries → Artifacts** for 30 days.
It does not create releases or change release assets.

The build matrix packages Windows x64, Linux x64 and macOS arm64. These are
the standard ONNX Runtime builds with OpenVINO on Windows and Linux. They
exclude the optional NVIDIA CUDA package. The macOS build is ad-hoc signed.
The VST3 factory check, Steinberg extended validator and pluginval level 10
must pass on each platform before its bundle is uploaded. Keep the complete
bundle and the accompanying model terms together.

### Engine access

Once **RusAD32/MCRNet-Inference** is public, GitHub's built-in token is enough.
While the engine is private, even a public DeReverb repository needs a
`MCRNET_READ_TOKEN` Actions secret to build. Set it in DeReverb using a
fine-grained token limited to the engine repository with read-only **Contents**
permission. The workflow checks out the exact revision in
[cmake/MCRNet.cmake](../cmake/MCRNet.cmake) and disables credential persistence.
Only trusted maintainers should be able to create release tags.

## Plug-in validation

The default CTest suite includes a host that loads the built VST3 and exercises
its factory, controller, program list, audio buses and processing lifecycle.
It also renders the four selected MCRNet checkpoints through the inference
library, using both CPU runtimes where available.

For a release check, point CMake at the [Steinberg SDK](https://github.com/steinbergmedia/vst3sdk)
validator and [pluginval](https://github.com/Tracktion/pluginval/releases).
Each path independently registers an extra CTest test. The external tools run
against the complete build bundle. On headless Linux use Xvfb for GUI tests.

```sh
cmake --preset linux-release-x64 \
  -DDEREVERB_VST3_VALIDATOR=/absolute/path/to/validator \
  -DDEREVERB_PLUGINVAL=/absolute/path/to/pluginval
cmake --build --preset linux-release-x64 -j 4
xvfb-run -a ctest --preset linux-release-x64 -L VST3 -V
```

With both paths configured, expect three VST3 tests. Check for
`DeReverb.Steinberg` (extensive mode) and `DeReverb.Pluginval` (strictness
10 by default, seed 1234) in addition to `DeReverb.VST3Factory`. Remove
`-L VST3` to run the full suite. Set a path to an empty string to disable
that external tool in an existing build directory.

### Line coverage on Linux

After fetching the build dependencies, use a fresh GCC build directory.
Reusing a directory accumulates counters across runs. Keep instrumentation
out of performance benchmarks and distributed binaries.

```sh
cmake -S . -B build/coverage -G Ninja -DCMAKE_BUILD_TYPE=Release -DDEREVERB_COVERAGE=ON
cmake --build build/coverage -j 4
xvfb-run -a ctest --test-dir build/coverage --output-on-failure
python3 scripts/coverage.py build/coverage --missing
```

Use the `gcov` version matching GCC. The report counts each executable line
under `Source/` once, merging inline header hits across translation units.
JUCE, dependencies, the separate inference library and test code are excluded.
See the [validation results](../validation/plugin-validation-20261218/README.md)
for scope and platform limits.

## Optional GPU inference

GPU inference is available when a compatible runtime and device are present.
Enable it per instance or save it as a local default. See [GPU acceleration](../gpu-acceleration.md) for
build requirements, switching behavior, provider coverage and measured limits.
CPU is the default. On Linux all four checkpoints support ONNX Runtime
CUDA graph replay with blocking waits and independent playback sessions.
When graph capture is unavailable the plug-in can fall back to ordinary CUDA.

Use the native model graphs for this model set. Configure with
`DEREVERB_GPU_MODEL_FOLDING=OFF` and `DEREVERB_COREML_MODELS=OFF`.
Set `DEREVERB_GPU_GRAPHS=0` before starting the host to compare eager CUDA.
