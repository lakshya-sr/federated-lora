# Planned tasks

These items are independent starting points for future conversations. Pick one by ID and use [PROJECT_STATE.md](PROJECT_STATE.md) for the handoff. The order reflects the current evidence gaps.

| ID | Task | Starting status |
| --- | --- | --- |
| `CLIENT-01` | Fine-tune pretrained TinyStories LLaMA on lightweight clients | Verified locally, footprint target open |
| `DEVICE-01` | Verify TinyStories on physical devices | Pending access to an ARM64 Android phone and a second host |
| `RELEASE-01` | Package and smoke-test the optimized client | Lightweight ARM64 package built and tested under QEMU. Hosted builds need a configured remote and workflow run |
| `PERF-01` | Profile and reduce cold-start latency | Verified locally on TCP and Flower |
| `FED-01` | Compare synchronous and buffered compact SVD under identical workloads | Ready |
| `EVAL-01` | Extend the dropout sweep to complete holdouts | Ready after choosing a runtime budget |

## CLIENT-01 · NumPy LoRA and GGUF inference

The pretrained `stories-llama` profile uses frozen base weights, FP32 NumPy LoRA training, and llama.cpp inference. Verified with two TCP clients, a real five-node Flower run, adapter reloads, and a clean TCP client import audit. The approximately 24 MB installed dependency target and 1B+ model scaling remain open. [Setup](scripts/fedlora/demos/README.md#pretrained-tinystories-llama-on-lightweight-clients) · [Verification report](outputs/numpy-client/README.md)

The direct GGUF writer reduced median final-adapter availability to 4.9 s in the two-round TCP benchmark with an existing base bundle. The per-version converter took 20.4 s and the shared converter process took 10.0 s. Both committed versions in both formats matched the reference byte for byte. [Direct exporter benchmark](outputs/application-profile/DIRECT_GGUF.md)

## DEVICE-01 · Physical multi-device run

Use the [Android guide](scripts/client_binary/ANDROID.md) with an ARM64 phone and a computer on the same LAN. Start with the fixture handshake, then train full TinyStories with local Dolly shards. Disconnect a client mid-run, reconnect it, and capture server commits, duplicate suppression, and accepted updates. Record device model, peak RSS, launch-to-first-upload time, warm step times, and final adapter version. Use the `RELEASE-01` archive to validate the optimized client.

## RELEASE-01 · Optimized standalone client

The lightweight `stories-llama` build for Linux ARM64 uses the NumPy client at revision `cea3b03` and produces a 56.10 MiB standalone archive. The packaged client completed a rank-8 FP32 LLaMA step and uploaded a 216 KiB adapter under Debian 13 ARM64 emulation. The TCP server committed version 1 and published both adapter formats. Physical-device testing remains under DEVICE-01. [Build and smoke commands](scripts/client_binary/README.md#build-the-lightweight-llama-client) · [ARM64 release](outputs/client-arm64/stories-llama/README.md)

The ARM64 client also has a browser-controlled build. Launch it with `--web-ui` to configure the TCP connection and local training paths, start or stop the client, and follow optimizer steps and uploads. [Client UI instructions](scripts/client_binary/README.md#control-a-client-in-the-browser) · [ARM64 web UI release](outputs/client-arm64/stories-llama-web/README.md)

## PERF-01 · Cold startup

The prior loopback trace spent 27.3 s from roster completion to initial metrics, which included model-stack import, first model construction, and initial evaluation. Measure those phases separately in the optimized TCP and Flower demo paths. Use time to first accepted update and peak RSS to judge any change. Keep warm-job speed and validation quality in the comparison. Adapt progress polling or buffer settings only if the target-device trace shows that they materially contribute. [Stage profile](outputs/performance-profile/stage-timings.json), [Optimized trace](outputs/tinystories-performance/tcp-timeline.json)

Version-0 validation now runs during finalization for both optimized TinyStories demos. On the x86-64 CPU, median launch to first commit went from 24.2 s to 23.1 s in TCP and from 61.8 s to 51.1 s in Flower trace. Accepted updates, validation metrics, and checkpoints matched in the paired runs. The report includes the phase timings, warm-job latency, peak RSS, and final evaluation latency. [Cold-start benchmark](outputs/cold-start/README.md)

## FED-01 · Scheduling versus aggregation

Compare synchronous and buffered compact SVD using the same Dolly splits, model, ranks, supervised-token budget, clipping, example caps, and dropout traces. Match the evaluation schedule and report global and worst-client perplexity, accepted uploads, adapter versions, and time to a shared loss target. Use the [matched study](outputs/matched-fp32/results.md) as the baseline. Keep independent solver changes separate from scheduling changes so the comparison is interpretable.

## EVAL-01 · Full-holdout dropout sweep

Repeat the 10%, 30%, and 50% random, bursty, and capability-correlated schedules with complete global and client holdouts. Pair each run with its no-dropout control, use independent outage seeds, and preserve the split and trace hashes. Report per-client acceptance, worst-client perplexity, and influence Gini with variability across schedules. The [short sweep](outputs/dropout-sweep/summary.json) used eight global validation examples per split.
