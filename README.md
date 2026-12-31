# DeReverb

[Русский](README_RU.md) · English

> **AI disclosure** — AI tools were used during the development of DeReverb.

DeReverb by RusAD is a VST3 plug-in for reducing early reflections and reverb tails in speech and singing. Put it on a mono or stereo voice track, listen to the cleaned voice, then blend back as much of the room as you want.

The four MCRNet models run locally. You can process audio on the CPU without downloading models or sending recordings to a server. Please read the [model terms](#model-terms-and-training-credits) before use.

<img src="docs/images/history.png" width="640" alt="DeReverb with Quality A selected, Clean Voice at 0 dB and Extracted Reverb muted">

## Main features

- **Clean Voice** and **Extracted Reverb** let you adjust the two parts of the recording independently.
- **Auto Learn** adapts to the room during playback and remembers the room profile in your project.
- **Delta** lets you hear what the plug-in takes out. Listen for quiet syllables, breaths and word endings.
- **Advanced** offers separate control over low, mid and high frequencies and an optional spectral processor for lingering tails.
- **RAM-saving mode** lets several instances share a CPU model. Each track keeps its own audio and room profile.

## Download and install

Check [Releases](https://github.com/RusAD32/DeReverb/releases) for a packaged build. For a tagged test build, sign in to GitHub, open the matching [VST3 build](https://github.com/RusAD32/DeReverb/actions/workflows/release.yml) and select the artifact for your system. Actions downloads expire after 30 days.

Unpack the download, including the archive inside it. Copy the entire **DeReverb.vst3** bundle into your VST3 folder.

| System | Actions artifact | VST3 folder |
| --- | --- | --- |
| Windows x64 | `DeReverb-VST3-Windows-x64` | `C:\Program Files\Common Files\VST3` |
| macOS 14+ (Apple Silicon) | `DeReverb-VST3-macOS-arm64` | `~/Library/Audio/Plug-Ins/VST3` |
| Linux x64 | `DeReverb-VST3-Linux-x64` | `~/.vst3` |

Restart your DAW or rescan its plug-ins. Keep the bundled licenses and `MODEL-TERMS.txt` with the plug-in.

## Quick start

1. Insert **DeReverb** on the voice track. Start with **Quality A**, **Auto Learn** on and **Extracted Reverb** muted.
2. Play several seconds of speech followed by a pause. The model starts working immediately. The room correction usually fades in after about four seconds of usable audio.
3. Click **Bypass** in the top bar to compare with the original, then click again to return to the processed voice. Hold **Δ** to hear the difference. Release it to return to the mix.
4. If the voice sounds too dry, stop playback, click **Muted** under **Extracted Reverb** and lower its level. Try −18 dB, then play the passage and adjust by ear. With both knobs at 0 dB and the other controls at their defaults, you hear the original recording.
5. If the next clip was recorded in another room, use **Advanced → Neural → Reset Room**. This clears the current model’s room profiles. Other models keep theirs.

## Choosing a model

Stop playback before switching. The [model menu](docs/images/menu.png) shows the expected delay for your project. You can leave a 44.1 kHz project at its original rate. The plug-in handles conversion to and from 48 kHz internally.

| Model | When to try it | 44.1 kHz¹ | 48 kHz¹ |
| --- | --- | ---: | ---: |
| Fast | Several voice tracks or a limited CPU budget | 130 ms | 85 ms |
| Quality A | Start here for dialogue and vocals | 220 ms | 171 ms |
| Quality B | Compare the same phrase with **Try B** if A softens a word ending or leaves a tail | 220 ms | 171 ms |
| Maximum (very slow) | Offline rendering when you can afford the extra processing time | 1.11 s | 1.07 s |

¹ Neural processing delay with default buffering. Hover over the latency display for the exact number of samples. Even Fast adds a noticeable delay when monitoring a microphone live.

### Updating an existing project

Model set 7 changes the frequency bands in all four models. Previous projects keep their controls and automation. Old room profiles and locks are cleared. Play a few seconds of representative audio with **Auto Learn** on, check the mix, then lock the room again if needed. Keep the previous build if you need to reproduce an earlier render.

For a project with many tracks, try **Settings → RAM-saving mode** on instances with the same model, CPU runtime and thread count. Sharing can affect playback headroom. The option starts off and is unavailable while GPU acceleration is on.

In REAPER, **Apply to all** copies the five main settings to other DeReverb instances in the same project and host process. Stop playback first. Models, room settings and Diagnostics stay independent.

[Advanced controls](docs/user-guide.md) cover room locking, bands, spectral processing, automation and CPU settings. If you're updating from an older build, check [model compatibility](docs/developer-guide.md#model-versions-and-compatibility) before reopening a mix.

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

## Help and technical details

Report problems through [GitHub Issues](https://github.com/RusAD32/DeReverb/issues). Include your OS, DAW, plug-in version, selected model, sample rate and audio buffer size.

See the [developer guide](docs/developer-guide.md) for build instructions and tests.
