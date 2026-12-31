# Windows x64 build

For a native Windows build, the [tag workflow](docs/developer-guide.md#github-release-builds)
uses ClangCL on a GitHub-hosted Windows x64 runner. It packages the VST3 after
validation. The instructions below describe the separate Linux cross-build,
which can also produce a standalone application.

## Cross-build from Linux

Follow the [developer guide](docs/developer-guide.md#build) to fetch the
shared dependencies. Make JUCE 8.0.12 available in `Dependencies/JUCE-8.0.12`.
The cross-build also needs an external Clang/MSVC ABI environment with
`cmake/windows-x64-clang.cmake` under `WINDOWS_CROSS_ROOT` (default
`~/.local/share/windows-cross`).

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

The CPU cross-build produces these files.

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

## Wine editor rendering

The Windows builds skip OpenVINO **GPU** discovery under Wine. In testing,
Wine reported an OpenCL device, then aborted the host at the unimplemented
`clCreateCommandQueueWithProperties` call during initialization. The plug-in
still offers OpenVINO CPU. Native Windows keeps GPU discovery. Under Wine
the editor also draws the Delta icon directly so it remains visible if the
installed fonts lack the Greek letter.

The editor selects JUCE's Software Renderer when its native peer is attached
under Wine, detected through `ntdll!wine_get_version`. This avoids Direct2D
clipping/painting corruption. Native Windows retains Direct2D. Use the Windows-only
`DeReverbEditorWindowTests` target to check native repaints. Its saved
component image uses the CPU, so capture the desktop to inspect the actual
on-screen graphics backend.

## Wine plugin removal

The [JUCE wrapper](cmake/JuceVBlankShutdown.cmake) checks the vblank
thread exit flag before each DXGI wait. This allows the editor to close
even if DXGI waits keep failing under Wine. Failed waits still trigger
refresh notifications at about 60 Hz so the software renderer can flush
dirty regions. The wrapper leaves vendor files unchanged.

`DeReverbEditorWindowTests` checks that changing a control produces an
actual native paint callback, then closes and reopens the editor.
