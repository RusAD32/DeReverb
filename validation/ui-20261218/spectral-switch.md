# Spectral switching and silence

The Linux VST3 was compared with the previous editor performance build on
stereo input at 48 kHz, with 1,024 samples per block. Neural cases used
Quality A in Sync mode with OpenVINO. Each row represents a single unpaced
render. The CPU columns show percent of one core in the second half of
the render. Small differences may reflect run-to-run variation.

| Route | Previous samples | Current samples | Previous CPU % | Current CPU % |
| --- | ---: | ---: | ---: | ---: |
| Neural only | 8192 | 10240 | 20.00 | 20.15 |
| Spectral after Neural | 10240 | 10240 | 20.29 | 20.32 |
| Spectral before Neural | 10240 | 10240 | 20.80 | 20.41 |
| Spectral only | 2048 | 2048 | 0.119 | 0.115 |
| Spectral only, silence, Continuous | 2048 | 2048 | 0.118 | 0.049 |
| Spectral only, silence, pause after 2 s | 2048 | 2048 | 0.119 | 0.027 |
| Both stages off | 0 | 2048 | 0.006 | 0.027 |

Both channels matched the previous compensated renders byte for byte for
these seven fixed routes. The two silence cases had one second of speech
followed by eleven seconds of digital silence. After a long gap, the
sleeping estimator starts fresh, so subsequent processing can differ from
Continuous mode.

Processor tests cover fading at full strength, reversing a switch, draining
overlap, waking on a very quiet right-channel signal, and preserving neural
output while toggling a zero-strength Spectral stage in either position.
All eight Linux test suites passed. Standard and NVIDIA Windows builds
passed the VST3 factory and advanced chain checks under Wine. These tests
do not assess native Windows GPU performance.
