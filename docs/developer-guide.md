# DeReverb developer guide

[Back to DeReverb](../README.md)

## Model versions and compatibility

Dereverberation VST3 with four embedded 48 kHz MCRNet models. Factory defaults
are **Quality A** (internal model B) with **Auto Learn** on. Fast defaults to
**Light**. Quality A, Quality B and Maximum default to **Full**.

| Menu | Saved ID | Checkpoint | Added neural lookahead |
| --- | --- | --- | ---: |
| Fast | A | Compact 140k | 1,024 samples |
| Quality A | B | Wide 127.5k, 128 per-band and 384 global units | 4,096 samples |
| Quality B | C | Wide 122.5k, 144 per-band and 256 global units | 4,096 samples |
| Maximum (very slow) | D | Large 77.5k with 94 hops of preview | 48,128 samples |

**Try B** switches from Quality A to Quality B. **Try A** switches back.
Compare the same recording with both. Their overall quality is similar and
individual voices can favor either layout. Stop playback before switching
models. A different model needs its own room estimate. Single model letters
in older measurements and project data refer to the saved IDs above.

Model set 7 uses FP32, 512-sample hops and a 96-band frequency grid based on
room impulse responses. The grid allocates 57 bands below 3 kHz, 21 from
3 to 8 kHz and 18 above 8 kHz. All four checkpoints changed. Model IDs,
controls and automation are preserved. Earlier profiles contain recurrent
states trained for different bands, so project recall skips those profiles
and their locks. Keep the previous plug-in to reproduce older renders.

Fast Light uses a gentler phase correction than Quality Full. Each Quality
network uses its own Full estimator after 10,000 additional filter updates.
Maximum uses the adaptive estimator with 48 hops of filter preview and an
80-hop microphone comparison. Its 51,200-sample sync delay includes all of
this processing. The CMake build selects the matching 94-hop inference
engine. It requires the updated MCRNet-Inference source with support for
the two additional delay estimators.

Linux and Windows default to OpenVINO on the CPU and also offer ONNX Runtime.
The macOS build uses ONNX Runtime on the CPU.
The model files are hash-checked against
[Models/selected_models.json](../Models/selected_models.json) during configuration.
[Models/plugin_models.json](../Models/plugin_models.json) records the current model
mapping and latency settings. Older exports and research scripts are retained
for historical experiments. The build embeds only the files in the selected manifest.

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

Use CMake 3.25+ for the checked-in presets, Python 3.12, Ninja and a C++20 compiler. Linux also needs the usual JUCE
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

Training data, checkpoints, local
listening renders and binary build archives are not required to build the plugin.
See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and [Licenses](../Licenses).

## GitHub release builds

[Release VST3 binaries](../.github/workflows/release.yml) starts a build
when a new Git tag is pushed. Branch pushes, pull requests, moves or deletions
of tags and publishing a release for an existing tag do not trigger builds.
For a rehearsal, open [Actions → Release VST3 binaries](https://github.com/RusAD32/DeReverb/actions/workflows/release.yml),
choose **Run workflow** and select `main`. This leaves the tags and releases untouched.

| GitHub-hosted runner | Target | Archive inside the artifact |
| --- | --- | --- |
| `ubuntu-24.04` | Linux x64 | `DeReverb-Linux-x64.tar.gz` |
| `windows-2025` | Windows x64, ClangCL | `DeReverb-Windows-x64.zip` |
| `macos-15` | Apple Silicon, macOS 14+ | `DeReverb-macOS-arm64.zip` |

Each job checks out the engine commit from [cmake/MCRNet.cmake](../cmake/MCRNet.cmake).
CMake verifies all four networks and five filter files. The factory test,
Steinberg extended validator and pluginval level 10 must pass before packaging.
The packager checks the runtime libraries and notices. macOS uses an ad-hoc
signature. All builds include ONNX Runtime. Windows and Linux also include
OpenVINO. NVIDIA CUDA requires a [separate build](../gpu-acceleration.md).

Download the `DeReverb-VST3-…` artifacts and the corresponding
`DeReverb-validation-…` logs from the workflow run within 30 days.
A successful job only uploads an Actions artifact. The workflow has read-only
repository permissions and never publishes a release or changes its assets.
Keep the complete plug-in bundle and model terms together.

### Engine access

While MCRNet-Inference is private, configure **one** of these credentials
for the DeReverb repository before starting a build.

- Register a dedicated [read-only deploy key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys)
  on MCRNet-Inference. Store its private half in the DeReverb Actions secret
  `MCRNET_DEPLOY_KEY`. Leave write access disabled.
- Alternatively, set `MCRNET_READ_TOKEN` to a fine-grained token limited to
  the engine repository with **Contents** read permission.

The built-in token is sufficient if MCRNet-Inference is public.
The workflow disables credential persistence. Restrict permission to modify
workflows and push tags to trusted maintainers.

### Before creating a release tag

1. Check that the engine revision is available on GitHub and that the model
   files match [the manifest](../Models/selected_models.json).
2. Update the version in [CMakeLists.txt](../CMakeLists.txt) and
   [Models/plugin_models.json](../Models/plugin_models.json) together.
   A tag does not change the version reported to the host.
3. Review the model terms, notices and project migration notes. Check all
   three builds using the manual run before tagging the reviewed commit.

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
