# DeReverb user guide

[Quick start](../README.md#quick-start) · [Settings](#cpu-runtime-and-saved-defaults) · [Room learning](#learning-the-room) · [Bands](#band-and-stage-controls)

## Controls

[Simple](images/history.png) · [Advanced](images/advanced.png) · [Spectral](images/spectral-on.png) · [Settings](images/settings-simple.png)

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

The screenshots use illustrative meter and waveform data.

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
The lime Clean Voice and violet Extracted Reverb meters show each stem
before gain and mute. The divisions line up with the dB markings.
Each number shows the highest sample peak in dBFS over the last three
seconds. The bar marker holds for 0.7 seconds before falling. Click a meter
to clear its peak. Use the DAW's meters to check the final output.

In Simple mode, the space above the graph stays clear during normal neural
processing. It shows the processing order when Spectral is active, warns
when a stage is bypassed or Neural is off, and shows **Bands** when a
band strength is below 100%. Check the room filter in **Advanced → Neural**.

The [model menu](images/menu.png) shows relative CPU demand
and the expected total latency for each model. These estimates include the
current session rate, host block size, buffering mode and Spectral stage.
A dash means estimates are unavailable, for example when Neural is off.
Stop playback before switching. Each model recalls its own saved room.

The two lines beside the model show its relative CPU cost and the total
plug-in latency reported to the host. **Loading GPU** means audio still runs
on CPU while the GPU initializes. **GPU** in teal indicates the device is
ready. **CPU fallback** in amber means acceleration failed and you can retry
in Settings. **Neural off** appears when you power down the neural stage.
**Setup failed** means the plug-in is passing the input through unchanged.
**Neural error** means the neural stage has stopped and is using aligned dry
audio. Hover over the message to see the cause.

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
| Sync | 4,096 samples | 8,192 samples | 51,200 samples |
| Async | 5,632 samples | 9,728 samples | 52,736 samples |
| Async with Safe mode | 15,872 samples | 19,968 samples | 62,976 samples |

At **44.1 kHz**, the same models run internally at 48 kHz. With Sync on
and Spectral off, the plug-in reports 5,733 samples for Fast, 9,702 for
either Quality model and 48,951 for Maximum. The extra buffering covers
conversion in both directions. Keep your project at its existing rate.
Use the latency reported to your DAW for alignment.

**Maximum** is designed for mixing and rendering. Its sync delay is about 1.07 seconds.
Selecting Maximum manually on CPU shows a ten-second
recommendation to render offline.
If the plug-in detects an available GPU provider, the
[notice also suggests GPU acceleration](images/best.png).
The notice stays hidden when GPU acceleration is on or a project restores Maximum.
Independent stereo channels require two neural passes. For tight CPU budgets,
start with Fast.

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
[Bypass](images/live.png) sits between the two knobs and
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

[History](images/history.png) appears above the knobs in
both views. It overlays four seconds of aligned Original and Processed
peaks before Delta monitoring. The graph starts with a full window of
silence. Each point is the highest absolute sample
across channels in 10 ms, shown from −72 to 0 dBFS. Click the graph or
its [pause button](images/paused.png) to freeze the display.
Click again to return to live audio. The plot scrolls at about 15
frames per second. Closing the editor stops capture. No audio is saved.

Choose **Settings → [Diagnostics](images/diagnostics.png)**
for Async, Safe, logging and the resettable late and dropped counters. Leave
Async off for normal playback. A short audio buffer may benefit from the
worker, but it can run late under CPU contention. Stop playback before
switching and check the counters while playing a demanding section.

Both views keep **Delta**, **Bypass** and **Settings** in the header. Hover
over an icon to see its name. Delta plays the
aligned original minus processed audio. Bypass returns the aligned input and overrides
Delta. Click [Delta](images/delta.png) to latch it, or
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
stays the same.

Turn off GPU acceleration to edit the count. The CPU path uses it during
GPU startup and fallback. GPU inference keeps its own thread settings.

**RAM-saving mode** lets participating instances in the same process share a CPU
model when the model, runtime and CPU thread count match. It starts off.
Stop playback before toggling it manually because this rebuilds the neural
engine. Sharing can help large projects but may reduce playback headroom.
Each channel keeps its own audio buffers, recurrent state and learned room.

- **ONNX Runtime** uses a single shared session per matching group.
- **OpenVINO** requests 1 stream for one instance, 2 for two, 4 for three
  through eight and 8 for larger groups. The CPU thread count applies per
  stream. Available hardware can limit the number of streams. When membership
  changes, the group waits for playback, recording, rendering and live input
  to settle. It prepares a replacement in the background. Automatic updates
  retain the current audio state and latency. If playback resumes during
  preparation, the change waits for the next idle period.
- **GPU acceleration** disables and unchecks the control. Turning it off
  restores the CPU choice. The preference still applies to the CPU backup
  during GPU initialization and fallback. GPU sessions are unaffected.

To compare CPU use, turn **GPU acceleration** off and play the same section
from the same starting point with the same model, buffer and scheduling mode.
With GPU enabled, CPU runtime controls the path used during loading and on
device failure. See the [GPU guide](../gpu-acceleration.md) for provider
selection and hardware requirements.

**Apply to all** copies CPU runtime, CPU thread count, both per-runtime
RAM-saving preferences, GPU acceleration and UI scale to the other loaded
DeReverb instances in the same REAPER project and process. Stop playback
first. Changing CPU settings can reload several models. Closed editors
receive updates too. Other project tabs and separate plug-in processes
are outside this group. If the host cannot identify the project, the
button is unavailable.

Each track keeps its own model, room profile, room filter, Auto Learn, view,
levels and Diagnostics settings, including Async and Safe modes. Applying
settings leaves the defaults for new instances unchanged.

**Save settings** remembers the Simple or Advanced view, preferred scale
(100% to 200% in 25% steps), selected model, Auto Learn on/off, both room filter choices,
CPU runtime, CPU threads, both RAM-saving preferences, Async, Safe and GPU for new instances on this computer. The
confirmation appears on the button. A new track starts with an empty room
memory even if the source instance has a learned or frozen room. Fast remembers its filter
separately. Quality A, Quality B and Maximum share the other filter choice.
Existing instances keep their own settings. Levels, routing, monitoring and
logging stay separate. Reopening a project restores its saved model, filter,
CPU runtime, thread count, both RAM-saving preferences and scheduling. Projects saved before the introduction of RAM-saving mode keep sharing off. Older projects open with one
thread. A count above the local core count is limited to the local maximum.
Projects made before the
selector use the platform's original CPU runtime. GPU opt-in is local to this
computer, so a project cannot enable GPU processing on another machine.

Preferences are written only on an explicit save. The usual file locations are
`~/.config/DeReverb/settings.json` on Linux, `%APPDATA%\DeReverb\settings.json`
on Windows and `~/Library/DeReverb/settings.json` on macOS. To restore the
original defaults, select Light on Fast and Full on Quality A with Auto Learn on.
Choose Simple at 100%, select the platform's
default CPU runtime and one CPU thread. Turn off Safe while Async is enabled,
then turn off Async and GPU. Clear **RAM-saving mode** for each available CPU runtime,
return to the default runtime and save again.
If a saved setting prevents a host from starting, launch that host with
`DEREVERB_IGNORE_SETTINGS=1` to skip loading local defaults for that session.
You can still save a replacement. Project recall works as usual.

### Learning the room

Open **Advanced → Neural**. **Auto Learn** applies the room filter and keeps
it up to date. Turn it off to hear the neural model alone. This suspends room
processing and keeps the remembered room for when you turn it back on.
All four models support Standard, Light and Full. Select a filter with playback stopped.
Fast uses the existing 1,024 samples of neural lookahead. Switching to Fast
starts on Light unless you have already chosen a different filter for it.
Projects from before Fast supported room learning open with Auto Learn off for Fast.
Selecting a model and filter recalls its last reliable estimate if available.
Only the selected combination learns. Switching filters leaves host latency unchanged.

| Filter | What it does |
| --- | --- |
| Standard | Original phase-only correction with four seconds of history. |
| Light | Adds a small learned correction to phase and level. |
| Full | Also estimates individual reflection delays. Quality A and B have their own trained filters. Maximum adapts how much weight it gives quiet passages. |

After updating to model set 7, play several seconds of representative audio to
learn the room again. Older profiles and their locks belong to the previous
frequency layout. Save the project after learning to recall the new profiles.

The first correction usually begins about 4.2 seconds into usable audio,
measured on the latency-compensated output. It fades in over 0.2 seconds
and refreshes about once a second. Light and Full can use up to 8.1 seconds
of consistent room history. The estimator runs on a separate CPU thread,
including during GPU playback. Older B projects retain Standard and their
Auto Learn setting. Projects from before Auto Learn and older C presets
load with learning off.

- **Waiting for audio** means Auto Learn is waiting for input. Play the voice
  recording as usual. Neural processing works throughout learning.
- The [learning bar](images/learning.png) shows progress toward the first
  estimate. It pauses during silence. After four seconds without signal,
  an unfinished bar returns to **Waiting for audio**. Saved rooms remain
  available. **Learning room…** means more usable audio is
  needed. **Adapting** means a correction is active while the plug-in checks
  whether the estimate is reliable enough to save.
- **Room learned** means the plug-in has a reliable estimate. Each instance
  remembers the last estimate for each model and filter you use. Independent
  stereo channels learn separately. Identical channels can share an estimate.
  The project stores filter coefficients and two per-band recurrent states
  without recorded audio. Rooms from earlier model sets must be learned again.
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
