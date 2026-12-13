# Planned tasks

Use these task IDs with the handoff in [PROJECT_STATE.md](PROJECT_STATE.md). Statuses reflect verification through 13 December 2026.

| ID | Task | Status |
| --- | --- | --- |
| `CLIENT-01` | Fine-tune pretrained TinyStories LLaMA on lightweight clients | TCP, Flower, and adapter reload verified locally. Footprint and larger-model scaling remain open |
| `DEVICE-01` | Verify `stories-llama` on physical devices | Pending access to an ARM64 Android phone and a computer on the same LAN |
| `RELEASE-01` | Package and smoke-test the optimized client | Linux ARM64 build with web controls verified under QEMU. Hosted release remains open |
| `PERF-01` | Profile startup, training, and adapter publication | GPT-Neo cold-start changes verified on TCP and Flower. LLaMA profiling and exporter changes verified on TCP loopback |
| `FED-01` | Compare synchronous and buffered compact SVD under identical workloads | Ready |
| `EVAL-01` | Extend the dropout sweep to complete holdouts | Ready after choosing a runtime budget |

## CLIENT-01 · NumPy LoRA and GGUF inference

The pretrained `stories-llama` profile uses frozen base weights, FP32 NumPy LoRA training, and llama.cpp inference. A two-client TCP run, a five-node Flower run, an adapter reload check, and a clean TCP client import audit passed locally. The earlier inference-capable environment used approximately 114 MiB of installed Python dependencies plus the glibc runtime. The approximately 24 MB installed dependency target and 1B+ model scaling remain open. [Setup](scripts/fedlora/demos/README.md#pretrained-tinystories-llama-on-lightweight-clients) · [Verification report](outputs/numpy-client/README.md)

The direct GGUF writer produces compatible FP32 Q and V adapters from NumPy factors. Both trained adapter versions and grouped-query fixtures at ranks 2 and 8 matched the reference GGUF byte for byte. llama.cpp loaded both trained versions. [Direct exporter verification](outputs/application-profile/DIRECT_GGUF.md)

## DEVICE-01 · Physical multi-device run

Use the `RELEASE-01` archive on an ARM64 phone running Debian in Termux. With the training server on the same LAN, confirm the fixture handshake, then run `stories-llama` with a prepared model bundle and a local Dolly shard. Exercise Start, progress, upload acknowledgement, and Stop in the local UI. For a transient disconnect test, restore connectivity within the same client session and record duplicate suppression, accepted updates, and server commits. Record device model, peak RSS, launch-to-first-upload time, warm step times, and final adapter version. [Android guide](scripts/client_binary/ANDROID.md) · [Client UI instructions](scripts/client_binary/README.md#control-a-client-in-the-browser)

## RELEASE-01 · Optimized standalone client

The latest Linux ARM64 archive is 56.10 MiB and includes the client web UI from revision `6c7d9fe`. The extracted executable completed a rank-8 FP32 LLaMA step at context 16 through the UI API under Debian 13 and QEMU. The server accepted the 216 KiB upload and published version 1 in NPZ and GGUF. The earlier CLI-only archive remains available, and its context-32 TCP trial exceeded the QEMU smoke timeout. [Build and smoke commands](scripts/client_binary/README.md#build-the-lightweight-llama-client) · [Latest archive and checksum](outputs/client-arm64/stories-llama-web/README.md) · [Earlier CLI-only archive](outputs/client-arm64/stories-llama/README.md)

Hosted release verification needs a configured Git remote and a workflow run. Physical-device verification is tracked under `DEVICE-01`.

## PERF-01 · Startup and training performance

Deferring version-0 validation reduced median time to first commit for the GPT-Neo TinyStories demo from 24.2 s to 23.1 s on TCP and from 61.8 s to 51.1 s in Flower trace on the x86-64 CPU. Accepted updates, validation metrics, and checkpoint arrays matched in the paired runs. Warm-job latency and time to final validation increased. [Cold-start benchmark](outputs/cold-start/README.md)

For `stories-llama`, the direct exporter reduced median final-adapter availability to 4.95 s in the matched two-round TCP benchmark on an Intel Core i3-3217U. Server startup, client registration, and model setup accounted for about 3.2 s before the first dispatch. Client launch to first acknowledged upload took a median of 2.46 s. The isolated warm two-step job took 0.514 s, with roughly 41% in vocabulary projection, softmax, and loss. The loopback client profile used source Python. Packaged-client and physical-device timings are still open. [Server benchmark](outputs/application-profile/DIRECT_GGUF.md) · [Client profile](outputs/client-profile/README.md)

## FED-01 · Scheduling versus aggregation

Compare synchronous and buffered compact SVD using the same Dolly splits, model, ranks, supervised-token budget, clipping, example caps, and dropout traces. Match the evaluation schedule and report global and worst-client perplexity, accepted uploads, adapter versions, and time to a shared loss target. Use the [matched study](outputs/matched-fp32/results.md) as the baseline. Keep independent solver changes separate from scheduling changes so the comparison is interpretable.

## EVAL-01 · Full-holdout dropout sweep

Repeat the 10%, 30%, and 50% random, bursty, and capability-correlated schedules with complete global and client holdouts. Pair each run with its no-dropout control, use independent outage seeds, and preserve the split and trace hashes. Report per-client acceptance, worst-client perplexity, and influence Gini with variability across schedules. The [short sweep](outputs/dropout-sweep/summary.json) used eight global validation examples per split.
