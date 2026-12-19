# DeReverb editor checks

18 December 2026 · [Controls](../../docs/user-guide.md#controls)

[History](history.png) · [Paused history](paused.png) · [Live bypass](live.png) · [Diagnostics](diagnostics.png) · [Simple](simple.png) · [Advanced](advanced.png) · [Spectral](spectral-on.png) · [Spectral off](spectral.png) · [Settings](settings-simple.png) · [Delta](delta.png) · [Bypass](bypass.png) · [Clipping](clip.png) · [Locked room](frozen.png) · [150% scale](zoom.png)

These are editor snapshots with illustrative meter levels and a synthetic History trace. The History processor test checks every 10 ms peak against the aligned stereo input and output. It checks that opening History leaves the rendered samples unchanged. The automated processor tests separately compare the final output meter to actual samples and the two pre-fader meters across several gain and mute settings.

## Editor undo and redo

The editor tests check one step per gain drag, grouped spectral presets and five-parameter band resets, crossover input, mute, bypass, stage power, Auto Learn and room filter edits. They also check that Delta and host changes do not create entries, a new edit clears redo, and loading project state invalidates both stacks. History survives editor recreation and stays local to the processor instance.

## Muted controls and model selection

The editor test checks that mute locks the dial and numerical field, wheel and double-click edits leave the muted level alone, and host level automation continues to update the display. Unmuting restores editing at the automated level.

The [model menu](menu.png) shows all four choices. Tests compare the predicted delay with host latency after switching at 44.1, 48 and 96 kHz with Spectral, Async and Safe mode active. The [learning preview](learning.png) uses a synthetic input processed at 48 kHz and checks the displayed percentage against the learner.

## Stage bypass

The processor tests render both orders at 44.1 and 48 kHz, with stereo
input, 251-sample blocks and non-unity neural stem gains. During live
bypass, the output of the last stage must match the first stage alone
after compensation. On return, it must match an uninterrupted render to
within 0.000001 sample amplitude. The tests also check power latency,
project recall, quiet right-channel wake-up and rapid fade reversals.

The [earlier silence measurements](spectral-switch.md) used the previous
build with a permanently reserved spectral delay. Powering off Spectral
now removes that delay.

## Compatibility

- The menu lists Fast, Quality A, Quality B and Maximum (very slow). Their internal IDs remain A, B, C and D. The host choice order remains B, D, C, A. The existing Clean Enable and Reverb Enable parameters retain their polarity. The Mute controls invert the display and user action.
- Eight Linux tests passed, including VST3 factory, editor, processor, streaming, resampling, logging, runtime switching and FFT tests. The editor tests cover both Delta starting states with clicks and holds, scale selection, spectral preset defaults and recall, host automation, filter switching and room recall.
- Before the History update, the Linux VST3 processed the same 48 kHz mono inputs as the preceding build on CUDA. Compensated float samples and serialized state matched byte for byte for offline renders of the four models and for paced Maximum playback. The comparisons used the default settings and no editor.
- Both Windows x64 variants were cross-built and tested under Wine. Factory, editor, settings and GPU switching tests passed. Before the History update, the standard build passed three native window open, paint and close cycles. The CUDA build passed provider library path checks. These tests do not establish native Windows GPU performance.

## Model choice

[Fast](fast.png) · [Quality B](alternate.png) · [Maximum on CPU with GPU available](best.png) · [Maximum on CPU under Wine](maximum-cpu.png) · [Local notices](licenses.png)

Use Try A or Try B to switch between the two Quality networks with playback stopped. The control switches the model only. Learned corrections are specific to their model and room filter.

### Room recall and the Fast panel

[Fast in Advanced](fast-advanced.png) · [Unlock from Fast](fast-locked.png)

The Fast neural view omits the room controls and shortens the window by 48 pixels at 100%. The lock remains available anywhere while engaged. The Bands labels and values use larger type. Stage power and live bypass have separate tooltips describing their effects on latency.

The processor tests compare samples before and after switching models, changing filters and reloading the project. They include a right-only recording, a room change during Fast playback, older saved rooms, invalid data and a complete project with nine independent stereo entries. The maximum bank uses 5,355,128 bytes before Base64 and 7,140,172 characters afterward.

Reset Room and automated Room Change clear all filters and channels for the selected model. Tests check that Quality B produces identical samples after a Quality A reset, that Fast leaves the bank intact and that the shared lock survives until the final saved model is cleared.

### Model and latency display

[Quality A on CPU](simple.png) · [Quality A with GPU acceleration](gpu-active.png) · [Spectral enabled](spectral-on.png)

The 32-pixel model row displays the configured processing state and the delay reported to the host, labeled **Latency** in milliseconds. The Linux editor tests check the CPU cost labels, the sample count in both tooltips, switching between Sync, Async and Safe mode, Spectral with its live bypass engaged, both stages off, and a change from 48 to 96 kHz. A separate GPU test exercises loading, successful initialization, simulated initialization and playback failures, fallback and retry. The GPU preview uses an initialized device on Linux.

### Header captions

[Delta](hover-delta.png) · [Bypass](hover-bypass.png) · [Settings](hover-settings.png)

Only the hovered control shows a caption. The editor tests check that the caption disappears on exit and that its clickable area stays fixed. The stage bypass buttons keep their permanent text.

### Shared signal colours

[History and Bands](advanced.png) use one legend. The [Output meter](simple.png) follows Processed, [global bypass](bypass.png) follows Original and [Delta](delta.png) uses monitoring amber. The editor tests use synthetic signals for the spectrum and history previews. Both show the normal processing path before Delta. The palette follows SmartDucking revision d258872f for voice, crossover and spectral controls. Extracted Reverb uses violet because it is a separate audio stem.
