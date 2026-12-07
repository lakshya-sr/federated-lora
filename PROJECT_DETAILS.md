# Federated LoRA on Weak Devices

**Project record as of 7 December 2026**

**Theme 1 · Efficient AI at Scale · Problem 1 · Cheap Fine-Tuning Across Weak, Scattered Devices**

## Problem and project scope

Organizations can have useful data distributed across machines that cannot share their raw records or independently fine-tune a large model. The project makes these devices contributors to one shared model using CPU-capable, parameter-efficient fine-tuning. Clients train adapters of different sizes, have different amounts of data and compute, and can return updates late or miss uploads. The project tests these conditions together.

LoRA trains small matrices `A` and `B` on top of frozen model weights. Their effective change is `ΔW = B @ A`, so independently averaging `A` and `B` generally produces a different update from averaging `B @ A`. Different ranks also give the client matrices different shapes. The toolkit implements published aggregation approaches, a buffered server with controls for client influence, and a reproducible harness for testing their quality and cost. The main experiments use models under five million parameters.

The project meets the core demonstration requirements through five heterogeneous simulated clients, per-version evaluation of the shared adapter, and a measured reduction in held-out loss. The stretch work includes controlled mid-run upload loss, live delayed replies and timeouts, and comparisons with five federated methods and a pooled centralized reference.

## Completed engineering work

### Repository layout and task interfaces

| Area | What was built |
| --- | --- |
| [`flower/`](flower/) | Upstream Flower 1.43.0 is pinned at `4f9be0f` in a separate Git submodule. The experiment and application implementations live in the project package. |
| [`scripts/fedlora/distributed/`](scripts/fedlora/distributed/) | Reusable TCP server and client, wire protocol, Flower ServerApp and ClientApp, shared job setup, and local shard export and loading. |
| [`scripts/fedlora/aggregation/`](scripts/fedlora/aggregation/) | One implementation file per method, common request types, a method registry, and shared buffered delta weighting. |
| [`scripts/fedlora/`](scripts/fedlora/) | Device profiles, simulation and live scheduler, Dolly preprocessing, PEFT training, adapter operations, checkpoints, telemetry, profilers, study runners, and report generation. |
| [`scripts/fedlora/demos/`](scripts/fedlora/demos/) | Seeded launchers and task-specific models, datasets, evaluation, and UI. The classification demos call the reusable TCP server and client. |
| [`dashboard.py`](scripts/fedlora/dashboard.py), [`dashboard_ui/`](scripts/fedlora/dashboard_ui/), [`inference/`](scripts/fedlora/inference/) | Browser training console and reusable model inference interface. Inference also runs independently as a separate process. |
| [`tests/`](tests/), [`.github/workflows/`](.github/workflows/), [`scripts/client_binary/`](scripts/client_binary/) | Regression and integration tests, CI definitions, standalone executable builds, packaging smoke tests, and Android setup. |

Custom tasks plug in through a `Backend` with adapter initialization, local training, and evaluation. The server uses the initializer and evaluator, and each client supplies the task's local training implementation. Task-specific code and assets remain in their demo folders. The transport and aggregation operate on named matrix factors, which allowed the same core to serve language modeling and intent classification.

### Heterogeneous clients and training runs

- Added a sequential simulator for deterministic tests and experiments, a Flower application runnable with `flwr run`, and independent TCP clients runnable on loopback or a local network.
- Added reproducible profiles for dataset size, rank, local optimizer steps, simulated reply delay, and frozen-weight precision. Ranks are 2, 4, 8, and 16. The default five-device template pairs ranks `[16, 8, 8, 4, 2]` with local steps `[8, 4, 4, 2, 1]` and delay ticks `[0, 0, 1, 1, 2]`. Fixed-rank methods use a common rank.
- Implemented clean, random, bursty, and capability-correlated outage schedules. A burst skips consecutive uploads for one client. Correlated loss gives slower profiles higher probability of missing an upload. Trace experiments can apply an exact number of losses after the local work has been performed, holding the planned optimizer workload constant.
- Made the Flower roster configurable at startup and shared versioned scheduling across live Flower and TCP. The Dolly partitioning recipe and main benchmark use five clients. The TCP roster uses configurable minimum and maximum counts and a registration window. A seeded launcher starts a random set of independent workers, or a specified number of workers, with varied profiles.
- Implemented Flower **trace mode** for seeded delays and upload loss independent of process timing. **Live mode** uses actual reply arrivals and timeouts. Fast clients can start another job while slower clients still train against an older adapter.
- Added FP32, FP16, and bitsandbytes NF4 support for frozen weights. The matched mixed profile uses FP16 on three clients and NF4 linear layers on two clients. NF4 keeps embeddings, the tied output head, biases, and normalization parameters in FP16. Adapter factors, communication tensors, and server evaluation remain FP32. [Profiles and outage implementation](scripts/fedlora/profiles.py), [Flower configuration and precision instructions](README.md#vary-frozen-weight-precision-by-client)

### Aggregation methods

| Method key | Algorithm and role |
| --- | --- |
| `fedit` | FedIT-style weighted A/B factor averaging at common rank 8. This is the naive synchronous reference. |
| `fedit-padded` | Experimental rank-spread control. Aligns factor slots by prefix and zero-pads the remaining slots before averaging. |
| `ffa-lora` | Every client freezes the same seeded A and trains B. The transport sends only B and validates the shared A fingerprint. |
| `flora` | Stacks weighted factors to represent a sum of effective updates. Each client starts a fresh adapter at its own rank against the accumulated update. The implementation folds large stacks into a bounded checkpoint. |
| `flexlora` | Reconstructs and averages the clients' effective adapter matrices, uses dense SVD, and distributes leading directions for each client rank. |
| `dense` | Applies buffered weighted client deltas and forms the full effective update before SVD. This is the server-cost comparison for compact SVD. |
| `compact` | Applies the same buffered weighting using stacked factors, QR reductions, and SVD on the reduced core. The merge operates directly on the factors of `ΔW`. The reduced core can reach the layer dimensions when enough factors are stacked. |
| `central` | Pooled centralized LoRA reference in the experimental runner, with rank 8 and a matched planned optimizer-step budget. |

Round-based methods combine replies at the end of the round. Buffered methods save the adapter version and factors dispatched to each client. For a reply, the delta is the trained effective adapter minus the one dispatched. A commit adds weighted deltas to the current global adapter and refactors it to the configured server rank. Clients receive the leading factors appropriate to their rank. The compact and dense variants recover the same truncated effective update up to numerical tolerance for the matched inputs. [Method registry](scripts/fedlora/aggregation/__init__.py), [Factor algebra](scripts/fedlora/adapters.py), [Published baseline references](README.md#run-the-round-based-aggregation-baselines)

### Buffered aggregation and influence controls

1. Dispatch one versioned job per available device and keep a record of the initialization.
2. Accept complete, valid replies and record the age as `current version - dispatch version`. Expire replies that exceed the deadline or maximum staleness.
3. Commit when the buffer fills or the wait limit is reached. Drain remaining accepted replies before finishing.
4. Normalize base weights by capped example counts. Multiply each by a staleness discount and clipping factor. Reconstruct the published rank-limited adapter from the weighted deltas.
5. Write dispatch and receipt versions, accepted ages, job outcomes, weights, and evaluation data to telemetry. Optionally rerun each merge with one client omitted to quantify influence.

With capping enabled, the base weight is `min(n_i, cap) / sum_j min(n_j, cap)`. The staleness multiplier is `(1 + age)^(-power)`. The clipping multiplier is `min(1, norm_bound / ||delta||_F)` across the adapted layers when clipping is enabled. Each control can be turned off independently. The Gini coefficient uses cumulative leave-one-out distances across the roster, including clients with zero accepted updates. The counterfactual repeats weighting and rank truncation before measuring the Frobenius distance between the two effective published adapters. [Shared scheduler](scripts/fedlora/live.py), [Merge policy](scripts/fedlora/aggregation/buffered.py), [Influence measurement](scripts/fedlora/influence.py)

### TCP transport and local data handling

- Added separate `fedlora.distributed.server` and `fedlora.distributed.client` CLI entry points, used by the local demonstration launchers and capable of running on separate hosts.
- Added registration, variable-size rosters, one outstanding job per client, periodic polling, progress updates, acknowledgements, deadlines, graceful departure, and retry of interrupted requests. A saved session ID lets a client reconnect as the same device during a run.
- Added explicit job tickets and checks for duplicate, expired, malformed, mismatched, and non-finite adapter updates. TCP uses length-prefixed JSON metadata and raw FP32 matrices with size and shape validation.
- Added Dolly shard export for independent clients and a separate server validation file. Each worker reads its own shard. The wire payload contains factors, job and device metadata, and progress, along with the shared model configuration. The LAN transport is plain TCP with an optional shared token.
- Stored final model adapters as `.npz` checkpoints with model settings and written metrics. Intermediate adapter versions are observable through telemetry and evaluation. A run can publish multiple global versions while retaining a single final adapter for deployment. [TCP instructions](README.md#run-independent-clients-over-tcp), [TCP protocol](scripts/fedlora/distributed/protocol.py)

### Browser console and inference

- Built a local dashboard with run start and stop, method and device settings, data-split selection, and trace/live transport controls. It shows real optimizer progress, uploads, drops, timings, server aggregation, commit ages, validation, and available influence measurements. Run settings and logs are exportable.
- Built a separate local inference service and a dashboard Chat tab that share model loading and generation code. Both load full pretrained TinyStories and discover saved global adapters. A checkpoint can be passed explicitly to the standalone service.
- Added streamed CPU text generation, prompt history, temperature, token limit, cancellation, and safe switching between models. Log records capture model discovery, checkpoint loading, timings, token counts, and errors.
- Added story continuation and Dolly instruction prompt formats and an adapter strength control to compare behavior from the same base model. Dashboard chat uses the full TinyStories checkpoint. Saved adapter chat defaults to story continuation at 25% adapter strength, while the training evaluations load the full adapter. Qualitative chat is supplementary to held-out evaluation.
- Integrated classification views with per-device domain lists and local budgets, training and merge progress, baseline and adapter predictions, evaluation per version, and seen/unseen intent comparisons against local-only controls. [Training console and Chat](README.md#open-the-training-console), [Inference implementation](scripts/fedlora/inference/)

## Technology stack

| Technology | Project use |
| --- | --- |
| Python 3.11–3.13, setuptools, pip and virtual environments | Application package, experiments, reproducible dependency installation, and standalone CLI entry points. The pinned Linux CPU environment is for Python 3.13. |
| Flower 1.43.0, Ray simulation, Flower Message API | Flower-native orchestration with custom ServerApp and ClientApp, local simulated supernodes, actual Flower replies, and telemetry. The pinned CPU environment uses Ray 2.55.1. |
| PyTorch, Hugging Face Transformers, PEFT, Tokenizers and Hugging Face Hub | Load pinned backbones and tokenizers, train LoRA attention adapters, evaluate on held-out text, and run local inference. The binary build pins CPU PyTorch 2.15.0, Transformers 4.57.6, PEFT 0.22.0, and Tokenizers 0.22.2. |
| NumPy and BLAS | Adapter representation, exact stack operations, QR/SVD, norm and influence calculations, fixtures and synthetic classifier. The CPU and binary environments pin NumPy 2.5.5. |
| bitsandbytes 0.50.0 | Optional NF4 frozen linear weights during PEFT training. |
| Python sockets, `socketserver`, threading, JSONL and NPZ | LAN communication, versioned job dispatch and telemetry, reproducible result records, and checkpoint persistence. |
| HTML, CSS, vanilla JavaScript and Python HTTP services | Training console, classifier UI, and streaming inference interface. |
| Matplotlib | Convergence, baseline, dropout, clipping, and system-cost charts. |
| `unittest`, Git and GitHub Actions | Regression and smoke testing, source versioning, pinned builds, and CI workflow definitions. |
| PyInstaller, PEX, Science/scie, and python-build-standalone | Native binary pipeline and an x86-64-to-ARM64 cross-build with bundled Python and dependencies. |
| Debian 13, QEMU user-mode ARM64, Termux and PRoot-Distro | ARM64 execution checks on the build host and documented deployment on an Android device. |

See the [package configuration](scripts/pyproject.toml), [CPU dependency pins](scripts/requirements-cpu-linux-py313.txt), and [binary dependency pins](scripts/client_binary/runtime-requirements.txt).

## Models and datasets

| Model or workload | Size and role | Data |
| --- | --- | --- |
| TinyStories 2K | Compact research backbone made from the first and last pretrained TinyStories blocks, the first 2,048 BPE tokens, and the original end-of-text token. Used for the matched baseline, policy, precision, and clipping studies. | Dolly-15k with identical tokenizer and holdouts across methods in each comparison. |
| `roneneldan/TinyStories-1M` | About 3.746M parameters in the full pinned model. Used for the dashboard, text generation, early Dolly pilots, and the TinyStories TCP workflow. | Dolly-15k for instruction fine-tuning, plus synthetic sequences in early integration checks. |
| `google/bert_uncased_L-2_H-128_A-2` | BERT-Tiny, about 4.38M parameters including the fitted intent head. LoRA targets attention query and value projections. | Amazon MASSIVE 1.1 US English, 60 intents and 18 domains, using official train, validation, and test partitions. |
| Local GPT-Neo configuration | About 125K parameters, initialized locally. A fast PEFT training and Flower integration check. | Seeded synthetic token sequences. |
| Linear NumPy LoRA fixture | Small download-free numerical task for simulation, transport, and packaging checks. | Purpose-built synthetic samples. |
| NumPy incident classifier | 32,932 parameters. Supplemental task illustrating specialization and sharing across three operational desks. | Locally generated reports in four categories with distinct train and holdout templates. |

Dolly preparation deduplicates instruction/context pairs, holds out global validation examples by category, and assigns the rest with Dirichlet preferences and 50/25/15/7/3% quantity targets. The language-model trainer masks prompts and padding when computing response-token loss and uses AdamW on PEFT adapter parameters, with LoRA scaling of 1 on the query and value projections. Seeds 17, 23, and 41 are used for the main study. Each split has 1,483 global holdout examples. For seed 17, the five training shards contain 6,002, 3,001, 1,801, 841, and 360 examples, with client holdouts of 667, 333, 200, 93, and 40. The dataset revision, input hash, and split manifest are recorded. [Dolly preparation](scripts/fedlora/dolly.py), [Model trainer](scripts/fedlora/language_model.py), [MASSIVE documentation](scripts/fedlora/demos/massive/README.md)

## Experiment design and verified results

### Matched Dolly-15k comparison

The completed FP32 study uses TinyStories 2K, five heterogeneous devices, seeds 17/23/41, context length 48, and eight planned training ticks with 19 optimizer steps per tick across the cohort. Federated methods use the same per-seed local step and supervised-token schedules and compare 0% and 30% capability-correlated upload loss. During training, 24 held-out examples per split are evaluated at checkpoints. Initialization and final evaluation use the complete global and per-client holdouts. The checkpoint target is a 0.10-nat reduction in global response-token loss from the initialized model. One tick schedules local work, while one adapter version records a committed server merge.

| Method | Upload loss | Global perplexity | Worst-client perplexity | Upload KiB per tick | Ticks to target |
| --- | --- | ---: | ---: | ---: | ---: |
| Centralized LoRA | Pooled | 1,652.9 ± 60.2 | 1,828.9 ± 129.1 | 0.0 | 1 |
| FedIT-style | 0% | 2,727.3 ± 76.4 | 2,967.6 ± 217.9 | 80.0 | 1 |
| FedIT-style | 30% correlated | 2,839.4 ± 125.4 | 3,086.5 ± 237.9 | 56.0 | 1 |
| FFA-LoRA | 0% | 7,292.7 ± 460.3 | 7,732.3 ± 813.0 | 40.0 | 1 |
| FFA-LoRA | 30% correlated | 7,532.1 ± 527.9 | 7,986.1 ± 772.1 | 28.0 | 1 |
| FLoRA | 0% | 4,024.4 ± 145.6 | 4,337.7 ± 296.6 | 76.0 | 1 |
| FLoRA | 30% correlated | 4,245.0 ± 54.8 | 4,554.0 ± 210.1 | 58.3 | 1 |
| FlexLoRA | 0% | 2,760.1 ± 149.5 | 3,027.1 ± 333.7 | 76.0 | 1 |
| FlexLoRA | 30% correlated | 2,922.1 ± 187.3 | 3,165.2 ± 298.6 | 58.3 | 1 |
| Buffered compact SVD | 0% | 5,128.2 ± 93.4 | 5,454.2 ± 314.6 | 76.0 | 2 |
| Buffered compact SVD | 30% correlated | 5,116.7 ± 111.1 | 5,433.0 ± 219.1 | 58.3 | 2 |

Perplexity is mean ± sample standard deviation across three seeds. Lower is better. All methods reached the benchmark target in all three seeds. Tensor byte counts exclude transport framing.

- **Best final quality among federated methods.** Fixed-rank FedIT-style had the lowest global and worst-client perplexity in both matched conditions. FlexLoRA was the closest heterogeneous-rank method. FFA-LoRA had the smallest upload sizes in this comparison.
- **Convergence despite heterogeneous, unreliable devices.** With 30% correlated loss, compact SVD reduced mean complete-holdout response loss from about 13.82 to 8.54 nats per token. It committed eight adapter versions and accepted 27 of the 40 attempts in each seed. Twelve uploads per seed were deliberately skipped, leaving 28 potential deliveries under the loss schedule before server filtering.
- **Cost of widening ranks.** With no dropout, flat ranks `[8, 8, 8, 8, 8]` and wide ranks `[2, 16, 16, 2, 4]` both sum to 40 and use 152 rank-steps per tick. The wide layout raised global perplexity by 53.9% ± 6.9% with padded factor averaging and 2.7% ± 2.8% with compact SVD. Worst-client increases were 53.2% ± 7.1% and 2.6% ± 2.9%, respectively.

These results measure likelihood of held-out responses on a small, restricted-vocabulary model. Perplexity is the exponential of mean token negative log-likelihood. It is useful for comparing the same tokenizer and test data. KL divergence from the pretrained output distribution would measure drift from that baseline. The recorded language-model comparisons report cross-entropy and perplexity, and the classification evaluations report accuracy and cross-entropy. [Matched results](outputs/matched-fp32/results.md), [Run metrics](outputs/matched-fp32/summary.json), [Comparison and convergence chart](outputs/matched-fp32/comparison.png), [Rank-spread chart](outputs/matched-fp32/rank-spread.png)

### Dropout, influence and clipping

- Ran a full-vocabulary TinyStories dropout pilot with paired zero, random, and capability-correlated 30% loss schedules, plus separate capping, clipping, and staleness ablations. Extended the sweep to 10%, 30%, and 50% under random, bursty, and correlated schedules, using three seeds and eight global validation examples per split in the short pilot. Those runs lost exactly 2, 6, or 10 of 20 planned uploads at each rate. Participation, upload bytes, per-client metrics, and paired changes were logged.
- The short sweep saw lower mean worst-client perplexity for correlated than random loss at all three rates. At 50%, the paired difference was −12.3% ± 7.9%. This is specific to the tested schedules and short holdouts. In the full-holdout compact-SVD comparison, 30% loss changed paired global perplexity by −0.18% ± 3.91% relative to zero loss.
- Ran the full-holdout ablation under the same 30% correlated loss and delayed replies. The reference enabled a 3,000-example cap, clipping at 0.5, and staleness exponent 1. Disabling one control at a time showed the following trade-offs.

| Compact SVD policy | Global perplexity | Worst-client perplexity | Influence Gini |
| --- | ---: | ---: | ---: |
| All controls on | 5,116.7 ± 111.1 | 5,433.0 ± 219.1 | 0.387 ± 0.036 |
| Cap off | 4,914.1 ± 94.6 | 5,226.4 ± 195.7 | 0.431 ± 0.064 |
| Clipping off | 3,589.1 ± 220.2 | 3,857.5 ± 256.8 | 0.428 ± 0.039 |
| Staleness discount off | 4,776.6 ± 45.6 | 5,088.5 ± 214.2 | 0.351 ± 0.010 |

The cap and clipping reduced concentration of leave-one-out influence in this comparison at a cost in final perplexity. Disabling the staleness discount improved both global perplexity and influence Gini for this trace. The scheduler still enforces reply expiration.

- Ran an initial clipping threshold search, a refined search, and an independent confirmation. Bounds 1.0 and 0.875 were selected in separate 30% tuning phases. Their mean influence penalties exceeded the 0.020 allowance on their respective 50% stress traces.
- Locked a 0.75 bound and compared it against 0.5 on two fresh 50% correlated schedules per Dolly split. The 0.75 bound improved global perplexity by 15.5% ± 1.0% and worst-client perplexity by 14.8% ± 1.5%. Mean Gini rose by 0.0124 ± 0.0098, within the 0.020 allowance on average. Four of the six schedules individually met the allowance. The bound is an experimental result with a recorded configuration.

[Dropout sweep](outputs/dropout-sweep/summary.json), [Dropout plot](outputs/dropout-sweep/sweep.png), [Influence pilot](outputs/influence-pilot/summary.json), [Policy ablations](outputs/policy-ablation/results.md), [Clipping selection](outputs/clipping-study/results.md), [Refinement](outputs/clipping-refinement/results.md), [Confirmation](outputs/clipping-confirmation/results.md)

### Mixed precision and system costs

- Ran matched FP32, FP16, and mixed FP16/NF4 compact-SVD runs at 0% and 30% correlated loss across all three seeds, and ran the four synchronous methods under mixed precision at 30% loss. The largest absolute mean paired global change across the five methods at 30% loss was 0.59%, for FlexLoRA. Compact SVD reported 5,116.7 ± 111.1 global perplexity for FP32, 5,130.0 ± 111.5 for FP16, and 5,115.7 ± 96.4 for mixed precision.
- The isolated CPU client measurements found frozen parameter storage of about 1.381 MiB for FP32, 0.690 MiB for FP16, and 0.550 MiB for the tested NF4 clients. Peak process RSS stayed roughly 810–837 MiB across the cases. On the tested CPU, low-precision local training was slower. For the rank-2 one-step client, medians were 0.080 s in FP32, 0.348 s in FP16, and 0.381 s in NF4.
- Profiled dense and compact SVD under identical inputs in fresh, single-threaded CPU workers, with 30 timed runs after warm-up. For two low-rank clients, the SVD input per adapted layer fell from 32 KiB in dense SVD to 6.125 KiB in compact SVD, and median merge time fell from 6.61 ms to 5.49 ms. With all five clients, both SVD inputs were 32 KiB and compact SVD took 19.44 ms versus 13.78 ms for dense SVD. Peak RSS for both aggregation workers was around 44 MiB. The reduced solver's advantage depends on the stacked rank relative to the layer shape.

[Matched precision results](outputs/matched-precision/results.md), [Client cost plot](outputs/matched-precision/client-cost.png), [Dense versus compact system profile](outputs/matched-fp32/system-profile.json)

### Live transport checks

- A real Flower fixture run accepted all five uploads and committed version 3. It recorded replies from devices dispatched against version 0 arriving at server versions 1 and 2.
- A live Flower timeout run accepted four updates, timed out one, and committed version 2. The GPT-Neo run accepted ten updates from five clients, committed version 6, and demonstrated dispatching new work while older jobs were still in flight.
- The three-client TCP stability rehearsal processed all six fixture attempts and finished at version 2 with a fixture MSE of 0.1045. The standalone binary smoke tests checked update upload and server commit from a copied executable in a separate working directory. [Live Flower results](outputs/live-flower/summary.json), [TCP stability events](outputs/stability/tcp/events.jsonl), [Packaged client smoke test](scripts/client_binary/smoke.py)

## Classification and knowledge transfer

### BERT-Tiny on Amazon MASSIVE

The demo starts by evaluating a pretrained BERT-Tiny encoder with a calibrated classifier head. After distributed PEFT LoRA training, it evaluates the shared adapter against the initial classifier and budget-matched local-only adapters. A stratified 20% reservation from the official training partition fits the shared 60-way head. The encoder and head provide the starting classifier and the head stays frozen during LoRA training. The remaining training samples are separated by domain. Each client combines local-intent loss with global-label loss, weighted 0.8 and 0.2. The server scores the official validation split after commits and evaluates the final models on the official test split.

| Example device assignment | Domains at seed 17 | Training examples | Rank | Steps per job |
| --- | --- | ---: | ---: | ---: |
| Device 1 | Calendar, cooking, datetime, general, lists, music | 3,060 | 8 | 32 |
| Device 2 | Alarm, audio, IoT, play, recommendation, weather | 3,064 | 4 | 26 |
| Device 3 | Email, news, QA, social, takeaway, transport | 3,087 | 2 | 20 |

| Seed | Initialized test accuracy | Federated test accuracy | Initialized test loss | Federated test loss |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 65.87% | 69.57% | 1.3028 | 1.1902 |
| 23 | 63.08% | 67.89% | 1.3854 | 1.2343 |
| 41 | 64.09% | 67.25% | 1.3248 | 1.2347 |
| Three-seed mean | 64.35% | 68.24% | 1.3377 | 1.2197 |

Each of these compact-SVD runs used three devices, six device-job rounds, zero simulated upload loss, and 2,974 official test examples. Each produced a saved adapter at version 6. Across the nine device-seed pairs, mean accuracy on intents outside a device's training shard was 68.22% with the shared adapter and 46.74% with a local-only adapter. The shared adapter won all nine comparisons. This is evidence that devices benefit from domains held by their peers. [Demo documentation](scripts/fedlora/demos/massive/README.md), [Seed 17](outputs/stability/offline-dashboard/massive/20261206-173703-f60282/results.json), [Seed 23](outputs/stability/massive-23/results.json), [Seed 41](outputs/stability/massive-41/results.json)

### Supplemental demonstrations

- The incident classifier divides market data, exchange connectivity, order handling, and reconciliation examples across three synthetic desks. The three local shards are 192, 128, and 64 examples with rank 8, 4, and 2, respectively. A stability run at seed 17 on 432 synthetic holdout reports raised accuracy from 72.45% to 75.46% and lowered loss from 0.8355 to 0.6527. The console includes side-by-side prediction and seen/unseen comparisons. [Incident demo](scripts/fedlora/demos/classification/README.md), [Stability result](outputs/stability/incident-seed17/results.json)
- The tiny GPT-Neo and NumPy fixture workflows exercise transport, model setup, LoRA math, and failure handling quickly. The full TinyStories story generator provides a qualitative pre/post comparison. The matched Dolly benchmark and the public MASSIVE test are the primary evaluation material. [Local demo commands](scripts/fedlora/demos/README.md)

## Stability, reproducibility and deployment

- Pinned CPU dependencies and added a GitHub Actions stability workflow. The workflow checks the install, runs the offline regression suite, and asserts that all three TCP fixture clients upload and that the server commits an update.
- Added tests for factor math and rank handling, checkpoint loading, PEFT training and Flower integration, seeded partition and replay, influence calculations, networking and transport validation, timeout and dropout handling, mixed-precision paths, dashboard cancellation, and the classification demos. On 7 December 2026, the full offline run with bitsandbytes passed all 51 tests, including NF4 client training and upload. The pinned base CPU environment passed the 50 tests applicable to its installed dependencies.
- Added checksummed data splits and pinned model revisions. Study runners validate matching settings, split hashes, upload schedules, optimizer/token budgets, and evaluation counts. Reports use saved run records. Completed runs are written atomically and can be reused. Interrupted jobs can reuse cached training batches when the adapter, data, settings, trainer code, and package versions match.
- Rehearsed the pinned CPU environment, ran the three-seed MASSIVE benchmark from cached assets, exercised offline dashboard starts and stops, and verified saved predictions from a fresh process. The stability result for seed 17 came from the offline dashboard run.
- Built a PyInstaller GitHub Actions matrix for Linux x86-64, Linux ARM64, Windows x86-64, and macOS ARM64. The workflow runs on demand or on version tags and packages a binary only after it finishes a TinyStories training job. A local Linux x86-64 build and smoke test were completed. The matrix describes the configured hosted build targets.
- Built and checked the standalone Linux ARM64 executable locally with **PEX 2.106.0**, **Science 0.21.0**, a bundled **CPython 3.13.18** runtime, and the checksum-pinned ARM64 PyTorch CPU wheel. The archive is about 245 MiB. First launch populates a user runtime cache. ARM64 emulation using Debian 13 confirmed both the fixture update and a real TinyStories LoRA step over TCP, with the server committing each update. The TinyStories job uploaded 16 KiB of adapter tensors in the test.
- Documented installing Debian under Termux using PRoot-Distro, transferring and unpacking the binary in private storage, and connecting to the server over local Wi-Fi. Physical Android testing is pending. The bundled client supports the fixture, GPT-Neo, and TinyStories CPU workloads. NF4 and the task-specific classification launchers use the Python installation path.

[CPU stability workflow](.github/workflows/stability.yml), [Binary workflow](.github/workflows/client-binary.yml), [Packaging guide](scripts/client_binary/README.md), [Android guide](scripts/client_binary/ANDROID.md), [ARM64 archive](outputs/client-arm64/fedlora-client-linux-arm64.tar)

## Commands and evidence for report writing

From the repository root, install the package in a virtual environment before using these entry points. The README documents data and dependency preparation, parameters, and output locations. [Project README](README.md)

```sh
# Deterministic simulator and basic Flower application
PYTHONPATH=scripts python -m fedlora.run --ticks 8
flwr run ./scripts --stream --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0"

# Dashboard and standalone inference
python -m fedlora.dashboard
python -m fedlora.inference --checkpoint outputs/lan/global-adapter.npz

# Standalone TCP server and a seeded local roster in separate terminals
python -m fedlora.distributed.server --port 5100 --min-clients 3
python -m fedlora.demos.random_clients --port 5100 --count 3 --seed 17

# Public-data classification demo
python -m fedlora.demos.massive --clients 3 --rounds 6 --method compact

# Core matched comparison and its summary
python -m fedlora.matched_study --output outputs/matched-fp32
python -m fedlora.matched_report outputs/matched-fp32
```

| Material | Best evidence to use |
| --- | --- |
| Main aggregation comparison and loss curves | [Matched full-holdout results](outputs/matched-fp32/results.md), [Comparison chart](outputs/matched-fp32/comparison.png), [Rank-spread chart](outputs/matched-fp32/rank-spread.png) |
| Reliability, participation and fairness | [Dropout sweep](outputs/dropout-sweep/summary.json), [Live Flower results](outputs/live-flower/summary.json), [Policy results](outputs/policy-ablation/results.md), [Clipping confirmation chart](outputs/clipping-confirmation/confirmation.png) |
| Efficiency measurements | [Precision report](outputs/matched-precision/results.md), [Client cost plot](outputs/matched-precision/client-cost.png), [Server cost metrics](outputs/matched-fp32/system-profile.json) |
| Cross-task reuse and knowledge transfer | [MASSIVE demo and controls](scripts/fedlora/demos/massive/README.md), [Seed 17](outputs/stability/offline-dashboard/massive/20261206-173703-f60282/results.json), [Seed 23](outputs/stability/massive-23/results.json), [Seed 41](outputs/stability/massive-41/results.json) |
| Interface and running system | [Training console](outputs/dashboard-preview.png), [Chat preview](outputs/dashboard-chat-preview.png), [Standalone inference preview](outputs/standalone-inference-preview.png), [Demo launch instructions](scripts/fedlora/demos/README.md) |
| Text, numbers and code provenance | [Main source and run guide](README.md), [Study runners and reports](scripts/fedlora/), [Regression suite](tests/), [Deployment guide](scripts/client_binary/ANDROID.md) |

The `outputs/` links refer to generated evidence in the project workspace. The study runners and README contain the commands to regenerate these files in another checkout.
