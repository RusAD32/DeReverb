# Windows x64 build

For a native Windows build, the [tag workflow](docs/developer-guide.md#github-release-builds)
uses ClangCL on a GitHub-hosted Windows x64 runner. It packages the VST3 after
validation. The instructions below describe the separate Linux cross-build,
which can also produce a standalone application.

## Cross-build from Linux

Use the installed Clang/MSVC ABI environment.

```sh
python3 scripts/fetch_windows_dependencies.py
bash scripts/build_windows_cross.sh
python3 scripts/package_windows.py
```

Dependencies are the same pinned versions as the Linux build: JUCE 8.0.12,
ONNX Runtime 1.31.0, OpenVINO 2026.4.1, and the embedded current model exports.
The Windows downloader verifies the project-pinned SHA-256 hashes and does not
change the native Linux runtime-path files. The build uses a separate directory,
`build/windows-cross-x64`, and Microsoft DLL CRT (`/MD`) to match the inference SDKs.
`WINDOWS_CROSS_ROOT`, `DEREVERB_WINDOWS_BUILD_DIR`, and
`CMAKE_BUILD_PARALLEL_LEVEL` can override the toolchain location, build directory,
and build concurrency. The packaging script accepts `--build-dir`.

For the optional NVIDIA build, use the CUDA 12 version of ONNX Runtime
with the same four embedded MCRNet models. The build directory is separate.

```sh
python3 scripts/fetch_cuda_runtime.py --platform windows --cuda 12
DEREVERB_WINDOWS_GPU=1 bash scripts/build_windows_cross.sh
python3 scripts/package_windows.py --build-dir build/windows-nvidia-cross-x64
```

`DEREVERB_WINDOWS_CUDA_ROOT` can point to an existing extracted Windows
CUDA 12 ONNX Runtime SDK. Native Windows builds can use the
`windows-nvidia-release-x64` CMake preset. Both variants use the same
plug-in ID. Install one complete bundle at a time. To enable NVIDIA
inference, the host must have access to the matching driver, CUDA 12 and
cuDNN 9 runtime DLLs. See [GPU acceleration](gpu-acceleration.md).

Outputs:

- `build/windows-cross-x64/DeReverb-VST3-Windows-x64.zip`
- `build/windows-cross-x64/DeReverb-Standalone-Windows-x64.zip`
- Unpacked bundles/apps in `build/windows-cross-x64/DeReverb_artefacts/Release/`.

Install Microsoft's x64 Visual C++ Redistributable on the Windows machine:
https://aka.ms/vs/17/release/vc_redist.x64.exe . Copy the entire `DeReverb.vst3`
folder into `C:\Program Files\Common Files\VST3`, retaining all private DLLs,
resources, and notices, and rescan the host. Extract the entire standalone archive
before running `DeReverb.exe`. No Python or separate model download is needed at
runtime. This build is unsigned.

The VST3 archive includes the project's native Windows factory validation executable
under `validation/`. Pass the full path of the inner
`DeReverb.vst3\Contents\x86_64-win\DeReverb.vst3` module as its argument.

Windows-specific fixes keep OpenVINO Core and ONNX Runtime Env owned by their
live compiled models/sessions instead of destroying thread-owning global objects
inside Windows' DLL loader lock. The native VST3 factory test verifies processing
and actual DLL unloading. Non-Windows runtime ownership is retained.

Windows bundles delay-load the inference runtimes from their own module directory;
no DAW-specific PATH or installation into the host's program folder is required.
ONNX API initialization is explicit and synchronized before environment creation.

When running the loose editor, processor or GPU test executables on a separate
Windows machine, copy the DLLs from the matching bundle's
`Contents\x86_64-win` directory alongside the executables. Putting that
directory on PATH alone can select an older system copy of ONNX Runtime.
The VST3 factory test should also be run with the intact bundle and no
extra DLLs beside the test host to check module-relative loading.
Run `DeReverbEditorWindowTests.exe <absolute-output-path.png>` on a signed-in
desktop. A guest-agent service session can capture the component snapshot
without delivering native Direct2D repaint events.

Validated in the Windows-VST3 Tiny11 VM with REAPER 7.84, using a normal
host launch without PATH changes. Native DSP/factory tests and the REAPER
model/state/editor/unload checks passed. Logs and artifact SHA-256 hashes are in
`build/windows-cross-x64/native-factory-validation.txt`,
`native-reaper-validation.txt`, and `build-info.json`. The plugin is also installed
in the VM's `C:\VST3Dev\DeReverb.vst3` folder. The standalone app is compiled and
packaged but was not separately exercised interactively.

## Wine editor rendering

The Windows builds skip OpenVINO **GPU** discovery under Wine. In testing,
Wine reported an OpenCL device, then aborted the host at the unimplemented
`clCreateCommandQueueWithProperties` call during initialization. The plug-in
still offers OpenVINO CPU. Native Windows keeps GPU discovery. Under Wine
the editor also draws the Delta icon directly so it remains visible if the
installed fonts lack the Greek letter.

The editor selects JUCE's Software Renderer when its native peer is attached
under Wine, detected through `ntdll!wine_get_version`. This avoids Direct2D
clipping/painting corruption. Native Windows retains Direct2D. Actual visible
windows were checked in both environments; screenshots are saved as
`build/windows-cross-x64/wine-editor-desktop.png` and
`native-windows-editor-desktop.png`. The existing editor controls/automation/state
tests also pass under Wine (`wine-editor-controls.log`). The Windows-only
`DeReverbEditorWindowTests` target opens a real native window for rendering QA;
its saved component image is only a CPU reference, so capture the desktop to
validate the on-screen backend.

## Wine plugin removal

The Windows build applies `cmake/JuceVBlankShutdown.cmake`: JUCE's vblank thread
checks its exit flag before every DXGI wait. The original loop only checked
after successful waits, so persistent Wine/DXGI failures made editor destruction
wait forever. The fix is a generated module wrapper and does not modify JUCE's
vendor files. Native Windows uses the same bounded shutdown check.

The Wine native-window test passed three open/close cycles and full JUCE teardown
with exit code 0 (`wine-editor-shutdown.log`). Three actual Linux REAPER/yabridge
plugin-removal calls also completed successfully. That host test was stopped
after it interrupted the user's background audio; its final DAW process exit
was not validated. Do not rerun that audio-host test during playback.

## Wine deferred repaints

A failed DXGI vblank wait must still deliver refresh notifications: JUCE's
software renderer queues dirty regions and flushes them on those notifications.
The generated Windows vblank wrapper now paces failed waits at about 60 Hz and
continues dispatching notifications, while retaining its independent exit check.
It does not force full-window repaints or change DSP processing.

The editor-only native-window regression changes a control and requires a paint
callback from the actual native peer, without calling snapshot/paint directly
between the change and assertion. It failed before the fix and passed after it
for all three cycles, followed by clean JUCE shutdown (exit 0). See
`build/windows-cross-x64/wine-repaint-before.log` and `wine-repaint-after.log`.
This regression does not open an audio device or DAW.

The LiSenNet2500 update was validated natively in the Windows VM. VM testing
caught and fixed ONNX initialization order in `LiSenBackend.cpp`: the runtime
environment must be created before `Ort::SessionOptions` when using manual API
initialization. Both models processed the synthetic 48 kHz fixture with no
missed/dropped hops, and REAPER passed state/model/editor/removal/reload checks.
The stopped inspection project is `C:\VST3Dev\DeReverb-Test.rpp`.

## Latest LiSenNet/TCN VM validation

The LiSenNet Windows runtime is initialized before constructing ONNX session
options. After correcting that startup order, both models rendered a 3-second
48 kHz fixture with nonzero output and zero missed/dropped hops. Native Windows
VST3 processing/unload and REAPER model/state/editor/removal checks passed.
Current logs and hashes are in `build/windows-cross-x64/build-info.json` and the
`native-*-validation` files beside it. The stopped inspection project is
`C:\VST3Dev\DeReverb-Test.rpp`. Launch its VM with `windows-vm open`.
