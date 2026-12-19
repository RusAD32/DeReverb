# DeReverb 0.9.0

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
[Models/selected_models.json](Models/selected_models.json) during configuration.
[Models/plugin_models.json](Models/plugin_models.json) records the current model
mapping and latency settings. Older exports and research scripts are retained
for historical experiments; they are not the active model set.

No Python, model downloads or GPU are required during playback. PFFFT performs
3,072-point MCRNet transforms. r8brain handles other supported host sample rates.

## Model terms and training credits

The models were trained for noncommercial research. **You must follow
[Section 2 of the Langswap Dialogs OpenRAIL license](Licenses/TrainingData/LangswapOpenRAIL.md#2-use-restrictions-attachment-a)
when using the models or their outputs.** The license includes outputs in its
definition of derivatives. If you distribute a covered derivative,
give every recipient the complete license, including Section 2, and require
them to follow Section 2.

Read the [source credits and use conditions](Licenses/TrainingData/TrainingData.txt)
and [third-party notices](THIRD_PARTY_NOTICES.md) before sharing a build.
Some training sources have research, noncommercial or ShareAlike terms.
Permission to distribute these weights for general or commercial use remains
unconfirmed. The plug-in contains no training recordings.

In the plug-in, open **Settings (gear) → Licenses & credits**.
The notices are available offline. Keep the complete `Licenses` directory
and `THIRD_PARTY_NOTICES.md` with the plug-in or standalone application.

## Copyright concerns

If you believe that training these models or distributing DeReverb infringes
your copyright, please contact me through the channel where I shared the
plug-in. If you have access to the [project's issue tracker](https://github.com/RusAD32/DeReverb/issues),
you can also open an issue there. I'll review your concern and work with you
to resolve it. The [bundled notice](Licenses/Copyright-Contact.txt) explains
what to include in a report.

## Controls

[Simple](validation/ui-20261218/simple.png) · [Advanced](validation/ui-20261218/advanced.png) · [Spectral](validation/ui-20261218/spectral-on.png) · [Settings](validation/ui-20261218/settings-simple.png)

The compact view is 640 × 492 at 100%. **Clean Voice** adjusts the neural
output. **Extracted Reverb** blends back the signal the model removed.
With both stems unmuted at 0 dB their sum reconstructs the neural stage
input. Spectral processing and band strengths still apply. Use the level
fields and Mute buttons beside the knobs to adjust each stem independently.
Clean Voice starts unmuted and Extracted Reverb starts muted.

An amber **Muted** button silences that stem without changing its level.
Muting locks the dial and its dB field in the editor. The meter stays
live and the level follows host automation. Unmute to edit the current
value. Host automation retains the original Enable parameters and polarity.
Shift-drag for finer adjustments, use the wheel or type into a value field.
Double-click an unmuted dial to restore its default.

The two curved arrows beside the logo **undo** and **redo** edits in this
instance. Hover over either arrow to see the next action. One drag, a
spectral preset selection or a full band reset counts as one step. The last
128 steps are available across editor closes. A new edit clears redo.
Loading project state or a host preset clears both stacks.

Undo covers stem levels and mutes, spectral controls, band strengths and
crossovers, Auto Learn, filter choice, stage power and order, and live and
global bypass. Stop playback before undoing power, order or filter changes.
Model selection, Delta monitoring, room profiles (including Reset Room),
view preferences and technical settings stay outside this history.
DAW automation playback does not create steps. Undo and Redo send ordinary
parameter edits to the host, so automation writing can record them. The
DAW keeps its keyboard shortcuts.

History and Bands use muted lavender for Original and near-white for Processed.
The Output meter follows the monitored signal. It turns lavender during global
bypass and amber during Delta monitoring. Clean Voice uses lime green and
Extracted Reverb uses violet.

The two stem meters show pre-gain, pre-mute peaks. **Output** measures
the final signal including Delta and bypass. Each number shows the highest
peak in dBFS over the last three seconds. The bar marker holds for 0.7 seconds
before falling. Each meter latches [CLIP](validation/ui-20261218/clip.png) above
0 dBFS. Click that meter to clear its peak and clip indicator.

The [model menu](validation/ui-20261218/menu.png) shows relative CPU demand
and the expected total latency for each model. These estimates include the
current session rate, host block size, buffering mode and Spectral stage.
A dash means estimates are unavailable, for example when Neural is off.
Stop playback before switching. Each model recalls its own saved room.

The two lines beside the model show its relative CPU cost and the total
plug-in latency reported to the host. **Loading GPU** means audio still runs
on CPU while the GPU initializes. **GPU** in teal indicates the device is
ready. **CPU fallback** in amber means acceleration failed and you can retry
in Settings. **Neural off** appears when you power down the neural stage.

The **Latency** line shows milliseconds once the host prepares audio. Hover over
either line for the exact sample count and session rate. This includes
Spectral and scheduling buffers. Switching to GPU leaves the delay unchanged.

The **Settings** gear opens the processing controls, including **GPU acceleration**
when supported. In Sync mode, the host waits for the audio it needs in the
current block. If a 512-sample hop ends exactly at a playback block boundary,
a ready GPU can start computing the next output before that next call. The
plug-in waits for any remaining work when the host asks for the result.
This keeps the same latency. **Async mode** buffers extra audio for the
inference worker. **Safe mode** adds a further reserve for temporary stalls.
Projects remember their CPU runtime, CPU threads, Async and Safe settings.

| Neural only at 48 kHz | Fast | Quality A and B | Maximum |
| --- | ---: | ---: | ---: |
| Sync | 4,096 samples | 8,192 samples | 84,992 samples |
| Async | 5,632 samples | 9,728 samples | 86,528 samples |
| Async with Safe mode | 15,872 samples | 19,968 samples | 96,768 samples |

**Maximum** is designed for mixing and rendering. Its sync delay is about 1.77 seconds.
Selecting Maximum manually on CPU shows a ten-second
[recommendation to render offline](validation/ui-20261218/maximum-cpu.png).
If the plug-in detects an available GPU provider, the
[notice also suggests GPU acceleration](validation/ui-20261218/best.png).
The notice stays hidden when GPU acceleration is on or a project restores Maximum.
Independent stereo channels require two neural passes. For tight CPU budgets,
start with A.

Select models and change these settings with playback stopped. Model selection
rebuilds the processing engine and updates host delay compensation. The model
selector is a per-instance setting.
Larger host blocks or a `DEREVERB_SCHEDULING_MS` override can increase the Async
figures. Other sample rates include conversion buffering. In Async mode, late
results fall back to aligned dry with a short crossfade. Offline and VST3
prefetch rendering wait for inference in either mode.

A red indicator lights for two seconds after a real-time processing
deadline miss or dropped input. The message identifies the last failure
and suggests a remedy for 30 seconds. After a failure,
the Settings panel shows separate counts. Click the counts to reset them. These
measure plug-in processing events. The host or audio device can also
experience underruns independently.

**Advanced** places power switches beside the Neural and Spectral tabs.
[Bypass](validation/ui-20261218/live.png) sits between the two knobs and
affects the selected stage. The other tab shows when its stage is bypassed.
Selecting a tab leaves audio unchanged.

- **Power** removes the stage, its processing cost and its delay when off.
  Stop playback first so the host can update delay compensation. An unlit
  switch and “(off)” mark a powered-down stage.
- **Bypass** fades between that stage’s result and its aligned input during
  playback. The amber **Bypassed** state keeps processing active, including
  room learning if enabled. Neural bypass also skips both stem gains.
  The other stage continues to process what it receives. The bypass setting
  is remembered while the stage is off and saved with the project.

**Before Neural** changes what reaches the model. **After Neural** treats
the combined stems. Spectral uses the same gains on both stereo channels
and starts powered off.

The Spectral tab has **Strength** and **Tail Time** controls. Tail Time sets the
expected reverb decay in the spectral estimate, from 100 to 1,500 ms. The
defaults are 450 ms Tail time, 25% Strength, and After Neural. At full
Strength the spectral gain reduction is capped at 12 dB per frequency bin.

**Save...** on the Spectral tab stores just the strength and tail time in
one of three local slots beside the settings file. Choose **Default** to
restore the two knobs. **Custom** indicates values outside the saved sets.
Recalling a preset leaves routing, the room profile and the neural model alone.

[History](validation/ui-20261218/history.png) appears above the knobs in
both views. It overlays four seconds of aligned Original and Processed
peaks before Delta monitoring. Each point is the highest absolute sample
across channels in 10 ms, shown from −72 to 0 dBFS. Click the graph or
its [pause button](validation/ui-20261218/paused.png) to freeze the display.
Click again to return to live audio. The plot scrolls at about 15
frames per second. Closing the editor stops capture. No audio is saved.

Choose **Settings → [Diagnostics](validation/ui-20261218/diagnostics.png)**
for Async, Safe, logging and the resettable late and dropped counters. Leave
Async off for normal playback. A short audio buffer may benefit from the
worker, but it can run late under CPU contention. Stop playback before
switching and check the counters while playing a demanding section.

Both views keep **Delta**, **Bypass** and **Settings** in the header. Hover
over an icon to see its name. Delta plays the
aligned original minus processed audio. Bypass returns the aligned input and overrides
Delta. Click [Delta](validation/ui-20261218/delta.png) to latch it, or
hold for at least 300 ms to audition the opposite state until release.
Delta includes all processing changes, including spectral and band adjustments.
Use the stem mutes to isolate Extracted Reverb instead. Switching back to Simple
keeps the processing settings active.

### CPU runtime and saved defaults

Open **Settings** with the gear. On Linux and Windows, choose
**OpenVINO** or **ONNX Runtime** under **CPU runtime**. The choice applies
immediately to this instance. Stop playback first because switching rebuilds
the neural engine and restarts its live history. The model, lookahead and
reported latency stay the same. If one runtime cannot compile the model, the
plug-in tries the other and shows the one in use.

**CPU threads** sets the number of inference threads requested by this
instance, from one to the number of physical cores reported by the system.
Start with **1** when mixing multiple tracks. If a single Maximum instance
struggles and cores are free, try **2**, **3** or **4**. Higher counts can
increase total CPU use and sometimes slow playback. Stop playback before
changing the count because the neural engine restarts. The reported delay
stays the same. See [measurements on three Linux CPUs](validation/cpu-threads-20261218/thread-scaling.md).

Turn off GPU acceleration to edit the count. The CPU path uses it during
GPU startup and fallback. GPU inference keeps its own thread settings.

To compare CPU use, turn **GPU acceleration** off and play the same section
from the same starting point with the same model, buffer and scheduling mode.
With GPU enabled, CPU runtime controls the path used during loading and on
device failure. The GPU provider is selected separately. See the
[settings preview and measured CPU costs](validation/runtime-20261217/README.md)
and [GPU playback and rendering tests](validation/gpu-history-20261217/README.md).

**Save settings** remembers the Simple or Advanced view, preferred scale
(100% to 200% in 25% steps), selected model, Auto Learn on/off, both room filter choices,
CPU runtime, CPU threads, Async, Safe and GPU for new instances on this computer. The
confirmation appears on the button. A new track starts with an empty room
memory even if the source instance has a learned or frozen room. Fast remembers its filter
separately. Quality A, Quality B and Maximum share the other filter choice.
Existing instances keep their own settings. Levels, routing, monitoring and
logging stay separate. Reopening a project restores its saved model, filter,
CPU runtime, thread count and scheduling. Older projects open with one
thread. A count above the local core count is limited to the local maximum.
Projects made before the
selector use the platform's original CPU runtime. GPU opt-in is local to this
computer, so a project cannot enable GPU processing on another machine.

Preferences are written only on an explicit save. The usual file locations are
`~/.config/DeReverb/settings.json` on Linux, `%APPDATA%\DeReverb\settings.json`
on Windows and `~/Library/DeReverb/settings.json` on macOS. To restore the
original defaults, select Light on Fast and Full on Quality A with Auto Learn on.
Choose Simple at 100%, select the platform's
default CPU runtime and one CPU thread, turn off Safe while Async is enabled, turn off Async and
GPU, then save again.
If a saved setting prevents a host from starting, launch that host with
`DEREVERB_IGNORE_SETTINGS=1` to skip loading local defaults for that session.
You can still save a replacement. Project recall works as usual.

<a id="learning-the-room-with-b-c-and-d"></a>

### Learning the room

Open **Advanced → Neural**. **Auto Learn** applies the room filter and keeps
it up to date. Turn it off to hear the neural model alone. This suspends room
processing and keeps the remembered room for when you turn it back on.
All four models support Standard, Light and Full. Select a filter with playback stopped.
Fast uses the existing 1,024 samples of neural lookahead. Switching to Fast
starts on Light unless you have already chosen a different filter for it.
Older Fast projects open with Auto Learn off to preserve their sound.
Selecting a model and filter recalls its last reliable estimate if available.
Only the selected combination learns. Switching filters leaves host latency unchanged.

| Filter | What it does |
| --- | --- |
| Standard | Original phase-only correction with four seconds of history. |
| Light | Adds a small learned correction to phase and level. |
| Full | Also estimates individual reflection delays. D uses the adaptive version that learns how to weight quiet passages. |

The first correction usually begins about 4.2 seconds into usable audio,
measured on the latency-compensated output. It fades in over 0.2 seconds
and refreshes about once a second. Light and Full can use up to 8.1 seconds
of consistent room history. The estimator runs on a separate CPU thread,
including during GPU playback. Older B projects retain Standard and their
Auto Learn setting. Projects from before Auto Learn and older C presets
load with learning off.

- **Waiting for audio** means Auto Learn is waiting for input. Play the voice
  recording as usual. Neural processing works throughout learning.
- The [learning bar](validation/ui-20261218/learning.png) shows progress
  toward the first estimate. **Learning room…** means more usable audio is
  needed. **Adapting** means a correction is active while the plug-in checks
  whether the estimate is reliable enough to save.
- **Room learned** means the plug-in has a reliable estimate. Each instance
  remembers the last estimate for each model and filter you use. Independent
  stereo channels learn separately. Identical channels can share an estimate.
  The project stores filter coefficients and two per-band recurrent states
  without recorded audio. Older pinned rooms reopen with adaptation on.
- **Room locked** holds all saved estimates. With Auto Learn on, a new
  selection or channel can learn its first reliable estimate and then locks
  automatically. Unlock from any view, including Fast, to resume adaptation.
  The project remembers the lock.
- **Reset Room** clears the selected model’s estimates across all three filters
  and both channels. Other models keep their estimates. If the room is locked,
  it stays locked until you clear the last saved model or unlock it manually.
  The reset clears both per-band states, preserves delayed audio and works
  with Auto Learn off. Use it when the recording setup changes. Resetting
  between phrases in the same room can damage the next onset.

One mono estimate uses about 108 KiB for Fast, 180 KiB for Quality A,
192 KiB for Quality B or 500 KiB for Maximum. Each additional filter you use
can save another estimate of the same size. With one filter on each of the
four models, the combined raw size is 0.96 MiB for mono or 1.91 MiB for
independent stereo. Encoding this data in the project adds about a third.

**Room Change** automation also resets only the current model, including Fast.

In REAPER, expose **Room Change** and use a square envelope.
Start at 0, step to 1 at the first cut, then 2 at the next and so on. Any
change triggers a reset, including a return to 0 after 255. Avoid ramps and
short pulses because each change will trigger again. VST3 automation points
are aligned to the next 512-sample model hop (up to 10.7 ms at 48 kHz).

See the [Fast filter trial](validation/fast-room-20261219/README.md) and [four-model validation](validation/mcrsn-20261217/README.md) for
filter quality and playback measurements, and the [original room learning
tests](validation/room-learning-20261213/README.md) for marked and unmarked changes.

### Band and stage controls

**Advanced** opens with **Bands** visible alongside History (1,144 × 540 at 100%). Click **Bands** to hide or reopen
the side panel. It shows live spectra for the aligned input and the normal
output. Drag the Low, Mid and High strength lines vertically and the
crossovers horizontally. Double-click a line to reset it, or right-click to enter
an exact value. You can also edit the crossover fields below the graph. The
defaults are 350 Hz and 3 kHz.
At 0% a band restores the input contribution, while 100% uses the full
correction. The three settings shape the correction before Delta monitoring.
They stay active when the panel closes and add no latency. **Flat** means
every band is at 100%. An asterisk on Bands marks an adjustment. **Reset**
in the panel restores all three strengths and both crossover frequencies.

The table gives Neural latency with Spectral powered off. Powering on
Spectral adds **2,048 host samples** (42.7 ms at 48 kHz). With Neural off,
Spectral alone uses 2,048 samples. Powering both stages off gives zero delay.

Automate **Neural Bypass** and **Spectral Bypass** for live comparisons.
Both preserve the delay and processing state with a short crossfade.
The original power parameters keep their IDs and polarity for project recall.
Stop playback before changing stage order or power.

On digital silence across all channels, Spectral skips FFTs once the analysis
window is empty and lets the remaining output drain. The **Silence** parameter
can put the estimator to sleep after one or two seconds. **Continuous** keeps
the estimator running. Even very quiet nonzero audio wakes processing.
See the [stage bypass checks](validation/ui-20261218/README.md#stage-bypass).

In **Settings → Diagnostics**, **Debug log** writes JSONL timing, control, level and failure-counter events to
`Documents/DeReverbLogs`; **Show log** reveals the file. No audio samples are
recorded. Logging is off by default, with formatting and file writes on a separate
thread. `DEREVERB_DEBUG_LOG=1` enables it at startup. To summarize a tester's log:

```sh
python3 scripts/summarize_debug_log.py /path/to/log.jsonl
```

Exact dual-mono input shares one inference; divergent stereo forks the cached
state before independent processing. Digital-silence pausing is managed by the
backend. Quiet nonzero input remains processed. Host Strength, Output and Silence
parameters remain available, although they are not shown in the compact editor.

## MCRNet inference dependency

The separate [MCRNet-Inference](https://github.com/RusAD32/MCRNet-Inference) C++20 repository supplies the
`mcrnet::inference` static library. It handles neural inference, model
timing, GPU switching, resampling, streaming state and room learning.
DeReverb owns the embedded model selection, host integration, spectral
stage, controls and saved project state. The exported ONNX filenames retain
their original `mcrsn_` prefix for compatibility with the checkpoint
manifests. Building DeReverb does not require the training repository.

Git access to both private repositories is required. For local development,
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
The local source override takes precedence. [cmake/MCRNet.cmake](cmake/MCRNet.cmake)
pins the Git revision. Use a fresh build directory when changing source mode.

## Build

Use CMake 3.22+, Ninja and a C++20 compiler. Linux also needs the usual JUCE
system dependencies (ALSA, X11 extensions, fontconfig). From this repository:

```sh
python3 scripts/fetch_dependencies.py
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
[windows-build.md](windows-build.md) for the Linux-to-Windows toolchain and bundle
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
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [Licenses](Licenses).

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
[cmake/MCRNet.cmake](cmake/MCRNet.cmake) and disables credential persistence.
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
See the [validation results](validation/plugin-validation-20261218/README.md)
for scope and platform limits.

## Optional GPU inference

GPU inference is available when a compatible runtime and device are present.
Enable it per instance or save it as a local default. See [GPU acceleration](gpu-acceleration.md) for
build requirements, switching behavior, provider coverage and measured limits.
CPU is the default. On Linux all four checkpoints support ONNX Runtime
CUDA graph replay with blocking waits and independent playback sessions.
When graph capture is unavailable the plug-in can fall back to ordinary CUDA.

Use the native model graphs for this model set. Configure with
`DEREVERB_GPU_MODEL_FOLDING=OFF` and `DEREVERB_COREML_MODELS=OFF`.
Set `DEREVERB_GPU_GRAPHS=0` before starting the host to compare eager CUDA.
