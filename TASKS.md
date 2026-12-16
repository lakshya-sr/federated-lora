# Planned tasks

Use these task IDs with the handoff in [STATE.md](STATE.md). Statuses reflect verification through 13 December 2026.

| ID | Task | Status |
| --- | --- | --- |
| `FREEZE-01` | Stabilize the current feature set | Feature freeze active. Release checks are tracked in the [freeze status](STATE.md#feature-freeze) |
| `CLIENT-01` | Fine-tune pretrained TinyStories LLaMA on lightweight clients | TCP, Flower, and adapter reload verified locally. Footprint and larger-model scaling remain open |
| `CLIENT-02` | Launch a configurable local TCP roster from the dashboard | Complete. Custom client settings, progress, exports, and cancellation verified. [TCP guide](STATE.md#start-tcp-training-from-the-dashboard) |
| `CLIENT-03` | Start and configure the TCP training server from the dashboard | Complete. One dynamic network listener accepts simulated and remote clients alike, the **Add simulated client** action and remote joins work while the server runs, missing datasets can be requested from the server, and the `--demo` entry point and TinyStories LLaMA default remain verified. [TCP guide](STATE.md#start-tcp-training-from-the-dashboard) |
| `DEVICE-01` | Verify the native Termux client on ARM64 Android | Pending a native Tokenizers build and a physical phone on the server's LAN |
| `RELEASE-01` | Verify release builds and evaluate an Android APK | Current Linux x86-64 build passed locally. Earlier Linux ARM64 smoke test recorded under QEMU. Native Termux is the prerequisite for the APK |
| `PERF-01` | Profile startup, training, and adapter publication | GPT-Neo cold-start changes verified on TCP and Flower. LLaMA profiling and exporter changes verified on TCP loopback |
| `FED-01` | Validate Flower Auto and compare synchronous and buffered scheduling | Auto verified in trace and live modes. Matched workload comparison remains open |
| `EVAL-01` | Extend the dropout sweep to complete holdouts | Ready after choosing a runtime budget |
| `EVAL-02` | Benchmark all aggregation methods across shared conditions | Complete for the fixture matrix and synthetic GPT-Neo smoke check. [Guide](STATE.md#compare-all-aggregation-methods) |

## FREEZE-01 · Feature freeze

Limit changes to fixes, usability, documentation, and verification of existing
workflows. Keep new capabilities and expanded research runs in the backlog.
Use the [freeze status](STATE.md#feature-freeze) for verification evidence.
Desktop builds on other hosts and physical Android testing are tracked under
`RELEASE-01` and `DEVICE-01`.

## CLIENT-01 · NumPy LoRA and GGUF inference

The pretrained `stories-llama` profile uses frozen base weights, FP32 NumPy LoRA training, and llama.cpp inference. A two-client TCP run, a five-node Flower run, an adapter reload check, and a clean TCP client import audit passed locally. The earlier inference-capable environment used approximately 114 MiB of installed Python dependencies plus the glibc runtime. The approximately 24 MB installed dependency target and 1B+ model scaling remain open. [Setup](STATE.md#pretrained-tinystories-llama-on-lightweight-clients) · [Verification report](outputs/numpy-client/README.md)

The direct GGUF writer produces compatible FP32 Q and V adapters from NumPy factors. Both trained adapter versions and grouped-query fixtures at ranks 2 and 8 matched the reference GGUF byte for byte. llama.cpp loaded both trained versions. [Direct exporter verification](outputs/application-profile/DIRECT_GGUF.md)

The dashboard's overview exposes model and aggregation choices. A five-client LLaMA 15M Flower run launched from the browser with FedIT and published version 1 in both NPZ and GGUF. A five-client TinyStories 2K run with FlexLoRA saved its NPZ checkpoint. [LLaMA browser check](outputs/stability/dashboard-models/browser-check.json) · [TinyStories 2K browser check](outputs/stability/dashboard-models/tinystories-2k/browser-check.json) · [Local LLaMA client commands](STATE.md#launch-local-tinystories-llama-clients)

## DEVICE-01 · Native Termux on ARM64

Confirm the Termux Python version and NumPy import on a physical ARM64 phone. Build or validate a Bionic-compatible Tokenizers extension for that Python and confirm that it loads the exported `tokenizer.json`. Keep the training server on a computer on the same LAN. Verify the fixture handshake, then use the browser UI to run a rank-8, context-16 `stories-llama` step from a local Dolly shard and model bundle. Check the upload acknowledgement and server publication of version 1 in NPZ and GGUF. Exercise Stop in a separate run and record the device model, Python and dependency versions, peak RSS, launch-to-first-upload time, and warm step times. For a transient disconnect test, restore connectivity within the same session and record duplicate suppression and accepted updates. [Native Termux instructions](STATE.md#run-the-arm64-client-on-android-with-termux)

## RELEASE-01 · Standalone clients

The Linux x86-64 feature-freeze build served the client UI outside the
checkout and completed a TinyStories job over TCP. The server committed
the packaged client's update. [Packaged training check](outputs/feature-freeze/packaged-client-smoke.log) · [Packaged UI check](outputs/feature-freeze/packaged-client-web.log)

The previous Linux ARM64 build bundled web controls from revision `6c7d9fe` in a 56.10 MiB archive. Under Debian 13 and QEMU, the extracted executable completed a rank-8 FP32 LLaMA step at context 16 through the UI API. The server accepted the 216 KiB upload and published version 1 in NPZ and GGUF. The earlier CLI-only build exceeded its context-32 QEMU smoke timeout. The previous ARM64 artifacts were removed. [Linux build recipe](STATE.md#build-the-lightweight-llama-client) · [QEMU verification](outputs/client-web-verification/arm-verified/client-status.json)

A hosted desktop release requires a configured Git remote and a workflow run. Evaluate an ARM64 APK once `DEVICE-01` establishes that native Python, NumPy, and Tokenizers can complete a real phone upload.

For a desktop demo rehearsal, use [MASSIVE intents](STATE.md#massive-intent-classification-with-bert-tiny). The dashboard can train from cached assets and export scores for the BERT-Tiny baseline, shared adapter, and local-only controls. The desktop and mobile chart controls were verified against recorded TinyStories and MASSIVE training events. [TinyStories browser check](outputs/stability/training-dashboards/tinystories-browser-check.json) · [MASSIVE browser check](outputs/stability/training-dashboards/massive-browser-check.json)

## PERF-01 · Startup and training performance

Deferring version-0 validation reduced median time to first commit for the GPT-Neo TinyStories demo from 24.2 s to 23.1 s on TCP and from 61.8 s to 51.1 s in Flower trace on the x86-64 CPU. Accepted updates, validation metrics, and checkpoint arrays matched in the paired runs. Warm-job latency and time to final validation increased. [Cold-start benchmark](outputs/cold-start/README.md)

For `stories-llama`, the direct exporter reduced median final-adapter availability to 4.95 s in the matched two-round TCP benchmark on an Intel Core i3-3217U. Server startup, client registration, and model setup accounted for about 3.2 s before the first dispatch. Client launch to first acknowledged upload took a median of 2.46 s. The isolated warm two-step job took 0.514 s, with roughly 41% in vocabulary projection, softmax, and loss. The loopback client profile used source Python. Packaged-client and physical-device timings are still open. [Server benchmark](outputs/application-profile/DIRECT_GGUF.md) · [Client profile](outputs/client-profile/README.md)

## FED-01 · Scheduling versus aggregation

Flower Auto matched explicit FedIT and FlexLoRA in real five-client fixture runs, including 30% seeded upload loss in the mixed-rank case. The selected methods produced the same final fixture error, accepted cohorts, and upload bytes as the explicit controls. [Run settings](STATE.md#automatic-aggregation-in-flower) · [Fixture results](outputs/flower-auto/results.json)

The dashboard's live synthetic GPT-Neo workload selected Dense SVD on the first commit and Compact SVD on the next two. Both later commits accepted delayed updates and applied staleness discounts. [Browser verification](outputs/flower-auto/browser/browser-check.json)

Compare synchronous and buffered compact SVD using the same Dolly splits, model, ranks, supervised-token budget, clipping, example caps, and dropout traces. Match the evaluation schedule and report global and worst-client perplexity, accepted uploads, adapter versions, and time to a shared loss target. Use the [matched study](outputs/matched-fp32/results.md) as the baseline. Recreate it with the [matched study runner](STATE.md#reproduce-the-matched-full-holdout-study). Keep independent solver changes separate from scheduling changes so the comparison is interpretable.

## EVAL-01 · Full-holdout dropout sweep

Repeat the 10%, 30%, and 50% random, bursty, and capability-correlated schedules with complete global and client holdouts. Start with the [dropout sweep runner](STATE.md#run-the-dropout-rate-sweep) and pass `--eval-max-examples 0 --measure` to include the complete holdouts and influence metrics. Pair each run with its no-dropout control, use independent outage seeds, and preserve the split and trace hashes. Report per-client acceptance, worst-client perplexity, and influence Gini with variability across schedules. The [short sweep](outputs/dropout-sweep/summary.json) used eight global validation examples per split.

## EVAL-02 · Aggregation method benchmark

`python -m fedlora.aggregation_study` runs every registered method under a shared matrix of outage, delay, client-weight, and rank-heterogeneity conditions, then ranks quality and upload efficiency and writes charts. The fixture matrix and a synthetic GPT-Neo smoke run verified the runner, resumption, and charting. A full-holdout language-model benchmark with pre-trained weights remains open; the fixture results should not be used for model-quality claims. [Guide](STATE.md#compare-all-aggregation-methods)
