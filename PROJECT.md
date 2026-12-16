# Federated LoRA: Project Reference

> A complete conceptual and technical guide to the Federated LoRA repository:
> what it is trying to achieve, how the code is organised, how training and
> aggregation work, which models and datasets are supported, how to operate it,
> and what has actually been verified.

**Snapshot:** commit `bfb8bf0` on branch `main`, 16 December 2026.
**Package:** `federated-lora` 0.1.0 (`scripts/pyproject.toml`).
**Python:** 3.11–3.13.
**Lifecycle:** feature freeze. New capabilities are paused; work is limited to
fixes, usability, documentation, and verification. See
[README.md](README.md), [STATE.md](STATE.md), [TASKS.md](TASKS.md), and
[AGENTS.md](AGENTS.md) for the handoff, task status, and contributor rules.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Problem, scope, and design goals](#2-problem-scope-and-design-goals)
3. [Core concepts and mathematics](#3-core-concepts-and-mathematics)
4. [Architecture and contracts](#4-architecture-and-contracts)
5. [Aggregation methods](#5-aggregation-methods)
6. [Scheduling, versioning, and failures](#6-scheduling-versioning-and-failures)
7. [Transports and protocols](#7-transports-and-protocols)
8. [Models, data, and precision](#8-models-data-and-precision)
9. [Artifacts, metrics, and telemetry](#9-artifacts-metrics-and-telemetry)
10. [Interfaces and operation](#10-interfaces-and-operation)
11. [Experiments and verified results](#11-experiments-and-verified-results)
12. [Testing, CI, and packaging](#12-testing-ci-and-packaging)
13. [Configuration reference](#13-configuration-reference)
14. [Security, privacy, limitations, and open work](#14-security-privacy-limitations-and-open-work)
15. [Glossary and source map](#15-glossary-and-source-map)

## 1. Executive summary

Federated LoRA is a Python toolkit for fine-tuning a shared model across
devices that keep their training records local. Each device trains a small
LoRA adapter and sends the adapter factors to a server. The server combines
adapters from clients that can differ in rank, data volume, local step budget,
reply speed, and frozen-weight precision. Clients can be separate TCP
processes on different machines, Flower simulation workers, or in-process
workers in a deterministic simulation.

The project has three layers:

- **A transport-independent core.** Adapter algebra, device profiles, versioned
  job dispatch, buffering, aggregation, influence measurement, checkpoints, and
  telemetry live outside any transport. Both Flower and plain TCP use the same
  `Job`, `Reply`, `RunConfig`, `UpdateBuffer`, and aggregation registry.
- **Two real transports and one simulator.** The deterministic simulator
  (`fedlora.run` / `fedlora.simulation`) produces reproducible traces. Flower
  (1.43.0) supplies the federated application path and Ray simulation. Plain
  TCP supplies independent server and client processes for LAN/device use.
- **Task-specific demonstrations and tools.** The package includes a NumPy
  fixture, tiny GPT-Neo models, TinyStories language-model training, a
  pretrained NumPy LLaMA-15M workload, BERT-Tiny intent classification on
  Amazon MASSIVE, checkpoints, a browser training console, streaming chat
  inference, experiment runners, profiling, and packaging.

The core research question is not only "does federated LoRA learn?" but "which
aggregation rule remains useful when client adapters have different ranks,
devices train at different speeds, and some uploads arrive late or never?"
The project therefore implements seven aggregation methods, exposes controls
for the influence of individual updates, and records the quality, convergence,
bandwidth, and fairness consequences of those choices.

### At a glance

| Dimension | Summary |
| --- | --- |
| Shared model | Frozen base weights plus trainable LoRA factors `A` and `B` |
| Client autonomy | Local data, ranks 2/4/8/16, 1–64 local steps, FP32/FP16/NF4 frozen weights |
| Server rank | 8 for fixed-rank methods; 16 for heterogeneous and buffered methods |
| Aggregation methods | FedIT, FFA-LoRA, FLoRA, FlexLoRA, FedIT-padded, Dense SVD, Compact SVD |
| Extra server selection | Flower `auto` chooses by roster and transport |
| Schedules | Synchronous trace, buffered trace, live arrivals, dynamic TCP joins/leaves |
| Failure controls | Seeded drops, reply delays, timeouts, maximum staleness, duplicate rejection, observation |
| Quality metrics | Fixture MSE; language-model loss/perplexity; classification accuracy/cross-entropy |
| Cost/fairness metrics | Adapter bytes, token counts, aggregation time, leave-one-out influence, Gini coefficient |
| Primary demos | TinyStories LLaMA-15M, TinyStories GPT-Neo, MASSIVE BERT-Tiny, linear fixture |
| Interfaces | CLI, local browser dashboard, TCP client web UI, standalone inference server, chat |
| Research runners | Matched Dolly study, dropout sweep, policy ablations, aggregation benchmark, profiling |
| Packaging | Installed Python package, PyInstaller client matrix, Linux ARM64 PEX/Science build |

### What is verified

The freeze record in [STATE.md](STATE.md#feature-freeze) documents passing
regression tests, a five-client Flower trace, a live automatic-SVD run, browser
runs for TinyStories 2K and LLaMA 15M, a MASSIVE dashboard rehearsal, real
LLaMA uploads, packaged-client smoke tests, and regenerated reports. The main
research outcomes include improved MASSIVE intent accuracy on official test
data, a comparison of rank-heterogeneous aggregation methods on Dolly, and
measured server costs for compact versus dense SVD. Section 11 summarises those
results and their interpretation limits.

## 2. Problem, scope, and design goals

### 2.1 Problem

Useful training data is often spread over machines that cannot share raw
records: phones, laptops, edge servers, or departmental hosts. Those devices
also differ in compute, connectivity, and the amount of local data. Simply
centralising the records may be impossible or undesirable, while training a
separate model on each device loses the benefit of data held by peers.

The project studies a practical middle ground:

1. Fix a pretrained base model on the server.
2. Give each device a small trainable LoRA adapter.
3. Exchange adapter factors rather than raw records.
4. Combine updates despite heterogeneous ranks, delayed replies, and upload
   loss.
5. Evaluate the resulting shared adapter on held-out data, including the
   worst-performing client's holdout.

### 2.2 Goals

- Keep training data local; communicate only model updates and the metadata
  needed to coordinate a job.
- Support LoRA adapters with different ranks across clients.
- Train on CPU in small, reproducible experiments and on lightweight client
  devices.
- Work both with an orchestrated simulator (Flower) and with independent
  network clients (TCP).
- Make asynchronous or stale updates explicit and controllable rather than
  silently averaging mismatched jobs.
- Measure quality, upload cost, aggregation cost, and who influences the
  global model.
- Provide repeatable data splits, seeds, traces, report generation, and offline
  operation.
- Keep the core reusable by new tasks through a small `Backend` contract.

### 2.3 Non-goals

- The server does not train the base model. Base weights are frozen during
  federated training; parameter-efficient adapters carry the update.
- The project is not a privacy guarantee. It has no differential privacy,
  secure enclave, or cryptographic secure aggregation. Adapters and metadata
  can still reveal information about training data.
- The LAN transport is not a hardened multi-tenant service. It is plain TCP with
  optional shared-token checking and no TLS.
- The provided methods are not Byzantine-robust aggregation rules. A client
  that submits malformed tensors is rejected, but a client that submits
  plausible poisoned tensors is not defended against by design.
- The project is not a general distributed training framework. Workloads plug
  in through the `Backend` contract rather than by replacing the scheduler.
- The system does not provide an automatic production deployment platform.
  Docker, orchestration, and a hosted service are outside the current scope.

### 2.4 Design principles

- **Transport independence.** Scheduling and aggregation do not import TCP or
  Flower. Transports adapt messages to shared types.
- **Explicit versioning.** Buffered methods remember the exact adapter sent to a
  client, so a late reply can be applied as a delta rather than as a stale
  absolute model.
- **Deterministic experiments.** Training seeds, outage seeds, data manifests,
  split hashes, and per-run settings are recorded. Simulated outages are applied
  after local work is performed so the planned optimiser workload stays constant.
- **Small, inspectable backends.** Language models are kept below five million
  parameters, adapters are plain NumPy arrays, and checkpoints are portable NPZ
  files.
- **Evidence over intuition.** Reports are generated from saved run records;
  claims are tied to a named model, dataset, seed set, and workload.
- **Keep demos separate.** Task models, datasets, UIs, and launchers live under
  `scripts/fedlora/demos/`; aggregation and transport stay in the shared core.

## 3. Core concepts and mathematics

### 3.1 Federated learning

In federated learning, a server and a set of clients collaborate to fit a model
without pooling the clients' raw examples. A typical round is:

1. The server dispatches a model snapshot.
2. Each client performs local optimisation.
3. Clients upload updates.
4. The server aggregates updates into a new global model.
5. The server evaluates and/or dispatches the next snapshot.

Federated LoRA narrows this loop to low-rank adapters. The server owns the
frozen base model; clients own their local records and train only their adapter
factors.

### 3.2 LoRA in this project

A LoRA layer approximates a weight update with two small matrices:

- `A` has shape `(r, d_in)`.
- `B` has shape `(d_out, r)`.
- The effective weight change is `ΔW = B @ A`, which has shape
  `(d_out, d_in)` and rank at most `r`.

In the PEFT workloads in this repository, `lora_alpha` equals the LoRA rank, so
the adapter scaling is `alpha / r = 1`; the effective change is directly
`B @ A`. The factor tensors are transported and stored as FP32 NumPy arrays.

A critical consequence is that the low-rank factorisation is not unique. Two
different pairs `(A1, B1)` and `(A2, B2)` can represent the same effective
matrix `W`. Therefore:

- averaging `A` and `B` separately is not the same as averaging the effective
  updates;
- rank truncation is a projection in effective-matrix space;
- influence and agreement should be measured on `B @ A`, not on the factor
  arrays individually.

### 3.3 Why heterogeneous LoRA is harder than ordinary federated averaging

FedIT-style averaging expects every client to have identical factor shapes. If
client `i` uses rank 2 and client `j` uses rank 16, then `A_i` cannot be added to
`A_j` directly. Even with the same rank, independently trained factors need not
share a basis. Alternative methods address this in different ways:

| Approach | Unit of aggregation | Rank handling | Main cost or compromise |
| --- | --- | --- | --- |
| Average `A` and `B` | Separate factors | Requires equal shapes | Simple, but not an average of effective updates |
| Share `A` | Train only `B` | Client rank must equal shared basis rank | Cheap upload, less expressive |
| Reconstruct effective updates | `B @ A` | Factor/rank after reconstruction | More server compute |
| Train local factors against an accumulated backbone | Local adapter delta | Refreshed per job | More download/backbone state |
| Stack weighted factors | Exact sum as a bigger stacked factor | Can grow without bound | Needs periodic folding / rank control |
| SVD of effective deltas | Effective matrix | Truncate to server rank | Needs a versioned delta for stale safety |

### 3.4 Versioning vocabulary

The repository distinguishes several time-like counters:

- **Tick** (`attempt` for a client): a client's local training job index. The
  server may schedule tick 0, 1, 2, … for the same client. A tick is a local
  training opportunity, not necessarily a global commit.
- **Dispatch version** (`job.version`): the global adapter version that was
  sent to the client as the starting point.
- **Adapter version** (`current version`): the number of global commits
  completed so far. Version 0 is the initialised model.
- **Age**: `current version - dispatch version` at the time a reply is offered
  to the buffer. Age 0 means the client replied against the latest global model.
- **Symbolic tick** (trace mode): the logical time used to schedule all jobs and
  simulated delays for one iteration.
- **Round**: a term used in the literature and for synchronous methods, where
  replies are combined before the next snapshots are issued. The implementation
  labels the corresponding jobs with versions, but methods marked
  `synchronous=True` do not use stale deltas.

This distinction matters. In a live or dynamic run, clients can train against
different global versions concurrently, and one tick for a fast device may occur
while a slow device is still working on an older job. One attempted local job
does not always imply one global version increment.

### 3.5 Staleness, timeouts, and drops

These are different failure modes:

- **Upload drop** (trace mode): the client finishes training, but the update is
  deliberately not delivered, according to a seeded outage schedule.
- **Reply delay** (trace mode): the update is delivered, but at a later
  symbolic tick.
- **Client-side dropout** (TCP): a client samples a random event and omits an
  upload, while staying connected.
- **Timeout** (live/TCP): a dispatched job does not receive a reply before its
  deadline and is discarded from the pending set.
- **Expired reply** (buffer): a reply arrives after it is older than
  `max_age` and is rejected.
- **Stale reply** (buffer): a reply is older than the latest version but within
  `max_age`; buffered methods can apply it as a discounted delta.
- **Repeated reply** (buffer): a second reply for the same client arrives while
  the first is still buffered; it is rejected.

Synchronous round methods protect themselves from stale concurrency by not
issuing the next round until the current one is collected. Versioned methods
accept the concurrency and explicitly discount or reject stale updates.

### 3.6 Client influence

The server can measure how much the published model would change if a
particular client's reply were omitted. This is a leave-one-out
counterfactual:

`influence_i = ||G_published - G_without_i||_F`

where the norm is taken over the effective adapter updates. The project reports
per-commit leave-one-out distances, cumulative totals, and the Gini coefficient
of the cumulative totals. This is an influence diagnostic, not a claim of
causal data value. See Section 5.5.

## 4. Architecture and contracts

### 4.1 System context

```mermaid
flowchart LR
    subgraph Device["Client device (data stays local)"]
        D[(Local JSONL / generated data)] --> B[Backend trainer]
        B --> A[LoRA adapter factors]
        J[Client job reconstruction] --> B
    end

    subgraph Core["fedlora core"]
        S[Profiles + RunConfig]
        SCH[Trace simulator / live scheduler]
        BUF[Versioned UpdateBuffer]
        AGG[Aggregation registry]
        CK[Checkpoint / telemetry]
        S --> SCH --> BUF --> AGG --> CK
    end

    subgraph Servers["Transport / server"]
        FL[Flower ServerApp]
        TCP[TCP server]
        DASH[Training console]
    end

    subgraph UI["Operator interfaces"]
        WEB[Dashboard HTTP/JSON]
        CUI[Client web UI]
        CHAT[Chat / inference]
    end

    FL --> SCH
    TCP --> SCH
    DASH --> FL
    DASH --> TCP
    WEB --> DASH
    UI --> CHAT
    A -. adapter + metadata .-> FL
    A -. length-prefixed frames .-> TCP
    SCH -. job .-> J
```

### 4.2 Layers

| Layer | Responsibility | Main modules |
| --- | --- | --- |
| Adapter algebra | Validate, stack, project, refactor, and measure factors | `adapters.py` |
| Experiment configuration | Define device profiles, rank/step/delay patterns, and outages | `profiles.py`, `simulation.py` |
| Schedules | Drive synchronous traces and event-driven buffered runs | `simulation.py`, `live.py` |
| Aggregation | Combine replies under the selected method and controls | `aggregation/` |
| Workloads | Initialise, train, and evaluate a task | `backends.py`, `demos/`, `language_model.py`, `fixture.py` |
| Transports | Move jobs and updates; manage sessions, tickets, and timeouts | `distributed/`, `flower_records.py`, `flower_live.py` |
| Persistence | Save/restore global adapters and publish LLaMA artifacts | `checkpoint.py`, `demos/llama/export.py` |
| Observability | Emit JSONL events, validate, influence, and performance records | `telemetry.py`, `influence.py`, `system_profile.py` |
| Research | Run matrices, compare methods, sweep dropouts, aggregate reports | `aggregation_study.py`, `matched_study.py`, `dropout_study.py`, report modules |
| Interfaces | Browser console, client controls, chat, inference, MASSIVE UI | `dashboard.py`, `dashboard_ui/`, `distributed/local_console.py`, `inference/` |
| Packaging | Standalone client builds and release checks | `scripts/client_binary/`, `.github/workflows/` |

### 4.3 The shared training contract

The core types are intentionally small. They live in
[`scripts/fedlora/simulation.py`](scripts/fedlora/simulation.py) and
[`scripts/fedlora/aggregation/types.py`](scripts/fedlora/aggregation/types.py).

| Type | Fields / meaning |
| --- | --- |
| `Factors` | Immutable pair `a` and `b`, with `rank = a.shape[0]` |
| `Adapter` | Mapping from canonical layer name to `Factors` |
| `Profile` | `client_id`, `rank`, `steps`, `examples`, `delay_ticks`, `precision` |
| `Job` | `profile`, local `tick`, dispatch `version`, `initial` adapter, `method`, optional `backbone_delta` |
| `Reply` | The dispatched `job` and the `trained` adapter returned by the client |
| `TrainingResult` | Adapter plus input-token count, supervised-token count, and frozen-parameter bytes |
| `RunConfig` | Seed, ticks, aggregation method, outage pattern, rank, buffer bounds, caps, clipping, staleness power |
| `UpdateBuffer` | Holds replies, enforces age/duplicate rules, commits when ready |
| `Backend` | Initial-adapter factory, train function, evaluate function, optional counts, full evaluator, and central-fit reference |
| `Merge` | `current` adapter, `version`, `replies`, `config`, optional policy log and solver counts |

The `Backend` interface is the main extension point:

```python
@dataclass(frozen=True)
class Backend:
    initial_adapter: Callable[[int], Adapter]   # rank -> adapter
    train: Callable[..., TrainingResult]        # Job -> trained adapter + counts
    evaluate: Evaluate                          # Adapter -> metrics
    counts: tuple[int, ...] = DEFAULT_EXAMPLE_COUNTS
    fit_central: Callable[[int, int, int], Iterator[dict]] | None = None
    evaluate_full: Evaluate | None = None
```

A custom task can call `distributed.server.serve()` with its own backend. The
server uses the initialiser and evaluator; each client uses the same backend
local training path. The task decides data layout and how to reconstruct an
adapter from a `Job`, while the scheduler, buffer, aggregation, validation, and
telemetry remain shared.

### 4.4 The training lifecycle

```mermaid
sequenceDiagram
    participant S as Server / scheduler
    participant B as UpdateBuffer
    participant C as Client / backend
    participant A as Aggregator
    participant T as Telemetry / checkpoint

    S->>C: train(job v)
    C->>C: reconstruct adapter, local steps
    C-->>S: trained adapter + token/byte counts
    S->>S: validate shapes and finiteness
    S->>B: offer(reply, now)
    alt buffer full, wait elapsed, or finished
        B->>B: compute weights: examples, staleness, clip
        B->>A: aggregate(current, version, replies)
        A-->>B: new adapter
        B->>T: emit version, ages, policy, influence
        B->>S: publish version v+1
    end
    S->>C: future job from current version
```

In the deterministic trace, the scheduler calls `train_batch` for all selected
clients at a symbolic tick. In live/TCP operation, the scheduler dispatches only
to clients that are not busy and have remaining local attempts. In both cases,
the final commit is forced so accepted replies are not left buffered.

### 4.5 Repository map

| Path | Contents |
| --- | --- |
| [`scripts/fedlora/adapters.py`](scripts/fedlora/adapters.py) | Effective LoRA operations, QR/SVD helpers, norms, validation |
| [`scripts/fedlora/simulation.py`](scripts/fedlora/simulation.py) | `RunConfig`, `Job`, `UpdateBuffer`, the trace loop, and evaluation hooks |
| [`scripts/fedlora/live.py`](scripts/fedlora/live.py) | Event-driven buffered scheduling shared by Flower and TCP |
| [`scripts/fedlora/profiles.py`](scripts/fedlora/profiles.py) | Five-device templates, overrides, precision metadata, outage generation |
| [`scripts/fedlora/aggregation/`](scripts/fedlora/aggregation) | One module per aggregation rule plus the registry and shared buffered policy |
| [`scripts/fedlora/backends.py`](scripts/fedlora/backends.py) | Backend selection and model/task wiring |
| [`scripts/fedlora/checkpoint.py`](scripts/fedlora/checkpoint.py) | NPZ checkpoint schema and validation |
| [`scripts/fedlora/influence.py`](scripts/fedlora/influence.py) | Effective-distance, leave-one-out, Gini, background diagnostics |
| [`scripts/fedlora/distributed/`](scripts/fedlora/distributed) | TCP server/client, wire protocol, Flower server/client, local job preparation, local console |
| [`scripts/fedlora/flower_records.py`](scripts/fedlora/flower_records.py) | Flower ArrayRecord/ConfigRecord encoding and validation |
| [`scripts/fedlora/flower_live.py`](scripts/fedlora/flower_live.py) | Flower push/pull adapter for the buffered scheduler |
| [`scripts/fedlora/fixture.py`](scripts/fedlora/fixture.py) | NumPy linear LoRA test workload |
| [`scripts/fedlora/language_model.py`](scripts/fedlora/language_model.py) | PEFT GPT-Neo/TinyStories training, evaluation, central reference |
| [`scripts/fedlora/dolly.py`](scripts/fedlora/dolly.py) | Pinned Dolly download, deduplication, splits, manifests |
| [`scripts/fedlora/dolly_tokens.py`](scripts/fedlora/dolly_tokens.py) | Dolly prompt formatting, response masking, budgeted batching |
| [`scripts/fedlora/peft_weights.py`](scripts/fedlora/peft_weights.py) | PEFT state-dict ↔ adapter conversion |
| [`scripts/fedlora/demos/`](scripts/fedlora/demos) | TinyStories, LLaMA, MASSIVE, random clients, process helpers |
| [`scripts/fedlora/dashboard.py`](scripts/fedlora/dashboard.py) | Console, run manager, Flower/TCP process orchestration, HTTP routes |
| [`scripts/fedlora/inference/`](scripts/fedlora/inference) | Checkpoint discovery, chat generation, streaming HTTP, inference UI |
| [`scripts/fedlora/aggregation_study.py`](scripts/fedlora/aggregation_study.py) | Seven-condition, all-method benchmark with resumption and charts |
| [`scripts/fedlora/matched_study.py`](scripts/fedlora/matched_study.py), [`matched_report.py`](scripts/fedlora/matched_report.py) | Matched FP32 Dolly comparison, rank-spread study, reports |
| [`scripts/fedlora/dropout_study.py`](scripts/fedlora/dropout_study.py), [`dropout_report.py`](scripts/fedlora/dropout_report.py), [`dropout_sweep_report.py`](scripts/fedlora/dropout_sweep_report.py) | Dropout/policy ablations and report generation |
| [`scripts/fedlora/system_profile.py`](scripts/fedlora/system_profile.py) | Isolated client and dense/compact server profiling |
| [`tests/`](tests) | Regression, integration, transport, model, and UI-backend tests |
| [`scripts/client_binary/`](scripts/client_binary) | PyInstaller spec, smoke test, ARM64 PEX/Science build |
| [`flower/`](flower) | Pinned upstream Flower submodule at `4f9be0f` |

## 5. Aggregation methods

### 5.1 Registry and method flags

The registry in [`scripts/fedlora/aggregation/__init__.py`](scripts/fedlora/aggregation/__init__.py)
maps each name to a `Method`:

```text
fedit           synchronous, fixed_rank
ffa-lora        synchronous, fixed_rank, shared_basis
flora           reset_local
flexlora        (synchronous by default, heterogeneous ranks)
fedit-padded    (synchronous by default, heterogeneous ranks)
dense           buffered (synchronous=False)
compact         buffered (synchronous=False)
```

- `synchronous=True` means the method combines replies in round fashion and does
  not apply versioned deltas.
- `fixed_rank=True` means the roster must use one common rank; the run uses
  global rank 8 and all client profiles are set to rank 8.
- `shared_basis=True` means `A` is fixed and identical across clients; only `B`
  is transported and uploaded.
- `reset_local=True` means the server sends the accumulated backbone state and
  each client starts a fresh local adapter.

`FLOWER_METHODS` adds `auto`, which is resolved only in the Flower server.
TCP and the in-process experiment runner accept the registered methods directly.
Fixed-rank methods are skipped for the mixed-rank condition in the benchmark.

### 5.2 FedIT (`fedit`)

For clients with identical factor shapes and base weights `w_i` proportional to
example counts:

```text
A_global = Σ_i w_i A_i
B_global = Σ_i w_i B_i
```

The base weights are `examples_i / Σ_j examples_j`. FedIT is the simple
synchronous reference and is cheap to aggregate. Its limitation is conceptual:
`(Σ w_i B_i)(Σ w_i A_i)` is generally not `Σ w_i (B_i A_i)`. It also cannot
combine different ranks or factor bases. The Python implementation is
`fedit.py`.

### 5.3 FFA-LoRA (`ffa-lora`)

All clients freeze a shared, seeded `A` and train only `B`. The server keeps
`A` from `current` and averages `B`:

```text
A_global = A_shared
B_global = Σ_i w_i B_i
```

The client does not train `A`, the server validates that the returned `A`
matches, and transport sends only `B`. Each job carries a digest of the shared
`A`; a client verifies that its locally reconstructed basis matches the digest.
This reduces upload and download volume but restricts the representable updates
to the shared subspace. The implementation is `ffa_lora.py`.

### 5.4 FLoRA (`flora`)

FLoRA represents the sum of effective updates explicitly as a stack:

```text
stack((w1, Δ1), (w2, Δ2), ...) =
    [A1; A2; ...] vertically stacked,
    [w1 B1, w2 B2, ...] concatenated horizontally
```

For jobs after version 0, FLoRA adds the previous accumulated update with
weight 1.0. Each client receives the current accumulated update as a
`backbone_delta`, merges it into its frozen base, and trains a fresh local
adapter at its own rank. The server then stacks the previous state and the new
client adapters.

If the stacked rank grows beyond the smaller layer dimension, the implementation
folds the accumulated update into a dense matrix paired with an identity matrix
(`_bounded_stack`). This preserves the update while keeping the factor rank
bounded. FLoRA is exact in effective-update space, but its representation can
grow and it requires transporting the backbone state to clients. The
implementation is `flora.py`.

### 5.5 FlexLoRA (`flexlora`)

FlexLoRA reconstructs each client update, computes a weighted dense average, and
factorises the result:

```text
Δ_dense = Σ_i w_i (B_i A_i)
Δ_global = rank-r SVD approximation of Δ_dense
```

It handles heterogeneous ranks because aggregation happens after
reconstruction. It uses SVD and truncates to the configured global rank. Its
synchronous semantics match the round-based methods: the result is a function of
the replies in the current round, not of per-client deltas from different
global versions. The implementation is `flexlora.py`. The method's cost is a
dense matrix and SVD per adapted layer per commit.

### 5.6 FedIT padded (`fedit-padded`)

This is an experimental control for rank spread. Each client's factors occupy
the first `r_i` slots of a server-rank-16 buffer; absent slots are zero:

```text
A_padded[i] = zeros(rank_server, d_in)
B_padded[i] = zeros(d_out, rank_server)
A_padded[i, :r_i] = A_i
B_padded[i, :, :r_i] = B_i
```

The padded factors are then averaged with example weights as in FedIT. The
control isolates what happens when rank information is spread across slots rather
than processed in effective-matrix space. Only the prefix alignment is
meaningful, and the method is not intended as a production algorithm. See
`fedit_padded.py`.

### 5.7 Dense and Compact SVD (`dense`, `compact`)

Both buffered methods share the same weighting policy and differ only in how
they compute the SVD:

1. Reconstruct each client's effective delta:
   `Δ_i = B_i_train @ A_i_train - B_i_dispatch @ A_i_dispatch`.
2. Give it a base weight from capped example counts.
3. Discount it by staleness.
4. Optionally clip it by a global norm bound.
5. Form the weighted sum with the current global adapter.
6. Refactor to global rank.

The dense variant materialises each layer's `B @ A`, then calls SVD. The compact
variant uses QR reductions:

```text
B_stack = Q_B R_B
A_stack^T = Q_A R_A
B_stack A_stack = Q_B (R_B R_A^T) Q_A^T
C = R_B R_A^T = U Σ V^T
B_new = Q_B U[:r] Σ[:r]
A_new = V[:r]^T Q_A^T
```

The SVD operates on the small core `C` instead of the full desired matrix. The
compact and dense variants recover the same rank-truncated effective update up
to numerical tolerance for matched inputs. When the reduced core reaches the
layer size, QR may cost more than a direct SVD; the `Refactor` helper has a
dense-when-full-core path, and the Flower live `auto` mode routes each layer
individually. See `buffered.py`, `dense_svd.py`, and `compact_svd.py`.

### 5.8 Weights, clipping, and stale updates

For buffered methods with client example count `n_i`, cap `C`, age `a_i`, and
power `p`:

```text
base_i = min(n_i, C) / Σ_j min(n_j, C)
stale_i = (1 + a_i)^(-p)
clip_i = min(1, N / ||Δ_i||_F)   when clipping is enabled and ||Δ_i||_F > 0
w_i = base_i * stale_i * clip_i
```

- A cap of `0` disables capping: raw example counts are used.
- A clip norm of `0` disables clipping.
- A staleness power of `0` makes every age have multiplier 1.
- The norm is computed over all adapted layers in the reduced QR spaces.
- The clip factor is applied to the weighted update, so clipping bounds the
  contribution of that reply without changing its direction.
- The policy log records base weight, staleness factor, clip factor, update
  norm, and effective weight per client.

The update is then `current + Σ_i w_i Δ_i`, refactored to the server rank. For
synchronous round-based methods, weights are plain example proportions; caps,
clipping, and staleness do not apply because those methods are not versioned.
The policy controls are independent and can be ablated separately.

### 5.9 Commit conditions and age rules

`UpdateBuffer.offer()`:

- rejects a reply if `current_version - dispatch_version > max_age`;
- rejects a second reply from a client already represented in the buffer;
- opens the buffer at the first accepted reply;
- for synchronous methods, makes a commit immediately when replies are present.

`UpdateBuffer.commit()` commits when any of the following holds:

- the buffer has at least `buffer_size` replies;
- the symbolic or wall-clock wait limit has elapsed;
- the run is finishing (`force=True`);
- the method is synchronous.

After a commit, replies are cleared and the version increments by one. A
forced final commit drains whatever is accepted. The trace loop also has a
force on its last simulated tick. A reply older than `max_age` is not applied;
a discarded reply can still be observed in telemetry.

### 5.10 Flower `auto`

Auto is a Flower-only convenience selector:

- **Trace mode:** if every profile has rank 8, choose `fedit`; otherwise choose
  `flexlora`. The choice is made once from the configured roster and stays fixed
  for the run, including rounds with missing replies.
- **Live mode:** use `compact` as the base buffered method, but route each
  adapted layer to compact or dense factorization dynamically:
  use compact when `3 * stacked_rank < 2 * min(d_out, d_in)`, otherwise dense.

The event `aggregation-selection` records the chosen method, reason, transport,
and configured ranks. Live commits additionally include
`svd_solver_layers`, `accepted_ranks`, and `aggregation_seconds`. This is a
heuristic based on measured single-threaded CPU cost, not learned selection.

### 5.11 Influence measurement

When measurement is enabled, each commit can be recomputed with one client
omitted:

```text
counterfactual_i = aggregate(previous, version, replies without i)
influence_i = ||published - counterfactual_i||_F
```

The counterfactual repeats base weights, staleness discounts, clipping, and rank
truncation. If no replies remain, the counterfactual is the pre-commit model.
Cumulative influence is the sum over accepted commits. Clients with no accepted
updates stay in the denominator of the Gini coefficient, so non-participation
is visible. The Gini coefficient uses cumulative influence values, including
zeros.

The distance is computed with the same QR-reduced effective-update norm used for
clipping, not by forming dense `B @ A` matrices. The measurement is optional
because it multiplies aggregation work. Background diagnostics can defer
influence and preview evaluation so the publish path is not blocked.

## 6. Scheduling, versioning, and failures

### 6.1 Device profiles

`device_profiles()` creates a deterministic heterogeneous roster. The default
five templates combine:

| Client | Rank | Steps | Delay ticks | Examples |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 16 | 8 | 0 | 50 |
| 1 | 8 | 4 | 0 | 25 |
| 2 | 8 | 4 | 1 | 15 |
| 3 | 4 | 2 | 1 | 7 |
| 4 | 2 | 1 | 2 | 3 |

The example counts are the default sequence `(50, 25, 15, 7, 3)`. The three
templates repeat if more than five clients are requested. A fixed-rank method
overrides every rank to its fixed server rank. An optional override supplies
one `ranks`, `steps`, or `delay_ticks` value per profile (the dashboard uses
five); steps are 1–64, delays 0–8, and ranks 2/4/8/16 (or the fixed rank).

`precision_profile` is `fp32`, `fp16`, or `mixed`. Mixed uses FP16 on the first
three devices and NF4 on the last two by default. The actual precision of each
client is recorded in `client_precision` metadata.

### 6.2 Outage schedules

Outages are deterministic from `(profiles, ticks, pattern, rate, seed)` and are
independent of the training generator. A slot is `(tick, client_id)`. The number
of lost uploads is `round(number_of_slots * rate)` for all patterns except
`none`.

| Pattern | Behaviour |
| --- | --- |
| `none` | No uploads are dropped |
| `random` | Uniform selection of exactly the target number of slots |
| `correlated` | Selection without replacement, weighted by `1 + delay_ticks`; slower profiles are more likely to lose uploads |
| `bursty` | Disjoint contiguous bursts of up to three ticks on one client, filling exactly the target count |

The same schedule is reproducible; a separate `outage_seed` can change only the
network schedule without changing training randomness. In trace mode, dropout
is applied after local training and validation, so dropped work still consumes
the planned optimizer effort. That keeps workload budgets comparable between
methods and conditions.

### 6.3 Deterministic trace mode

`simulate()` is the synchronous trace runner. For each tick up to
`ticks + max_delay`:

1. Create a job for every device while the tick is below `ticks`.
2. Train all jobs in-process.
3. Drop, delay, validate, and buffer replies according to the schedule.
4. Commit when allowed.
5. Evaluate when a commit occurs (or when forcing a per-tick checkpoint).
6. At the end, optionally run a full-holdout evaluation and save the final
   adapter.

Profiles' `delay_ticks` are used as symbolic delays; synchronous methods use
zero delay. The loop includes the maximum delay so delayed final updates can
arrive. Initial evaluation emits version 0 and tick `-1`. `DemoRunConfig` sets
`defer_initial_validation` and `dense_when_full_core` for the language-model
demos; the former moves the initial evaluation into final diagnostics, and the
latter avoids compact QR when the core is already layer-sized.

This is the mode used by the in-process runner, the aggregation benchmark, and
Flower trace. It isolates method quality from wall-clock scheduling. It is not a
model of actual device speed.

### 6.4 Live buffered scheduling

`run_buffered()` in [`live.py`](scripts/fedlora/live.py) is event-driven. It
supports only buffered methods. It maintains:

- at most one outstanding job per client;
- a per-client attempt count;
- a buffer of accepted replies;
- a list of pending jobs keyed by transport message ID.

It dispatches to clients that are not busy, still have attempts remaining, and
are not already represented in the buffer. It accepts replies as they arrive,
discounts stale ones, and commits when the buffer is full, the wall-clock wait
limit expires, or all attempts are done. It pauses briefly between polls. Fast
clients can receive a new job while slower clients are still training; this is
the point of async operation. Reply timeouts use actual time.

Flower's live mode and the fixed-roster TCP buffered path call this scheduler;
the dynamic TCP server has an equivalent buffered loop with join/leave handling.
The buffer wait is in seconds (`live-buffer-wait`, or TCP `--buffer-wait`); it is
distinct from the trace mode `buffer-wait-ticks` setting.

### 6.5 Dynamic TCP servers

The lower-level TCP server has two modes:

- **Fixed run (default):** register a roster, seal it, complete the configured
  number of ticks, then finalise and exit.
- **Dynamic run (`--dynamic`):** keep accepting clients, give each client up to
  its configured number of jobs, and keep running until an operator stops it or
  the server is interrupted. The dashboard starts servers in this mode.

Dynamic synchronous runs loop over the active roster, dispatch to clients with
remaining attempts, collect for a round timeout, force a commit, and repeat.
Dynamic buffered runs use a continuous event-driven loop with the shared
buffer. Clients that leave are removed from future dispatches; the server keeps
running. Clients that re-register with the same device ID and session may
rejoin, subject to the same session ownership check. A server can have a local
roster and remote joins at the same time.

In a dynamic run the server's "ticks" is a per-client attempt limit, not a
global round count. The server stops only on an explicit stop signal, so it
does not assume the roster is known at startup. The dashboard's Stop action
sends a termination signal; the server drains/records a final state and writes
artifacts.

### 6.6 Flower mapping

Flower runs use the same shared scheduler but different I/O:

- The server maps sorted Flower node IDs to the profile roster. If a prepared
  Dolly split is used, the number of nodes must equal the number of split
  clients; otherwise the default counts are cycled to the node count.
- Trace mode dispatches all jobs with `grid.send_and_receive()`. It sends Flower
  `Message` objects and reconstructs replies with `read_training_result`.
- Live mode dispatches via `grid.push_messages()` and polls with
  `grid.pull_messages()`. It validates the reply's `reply_to_message_id` and
  source node ID before accepting it.
- Reply delay is the profile delay times the live `reply-delay` seconds; the
  client sleeps for that amount. In trace mode the delay is symbolic.
- The Flower server emits the same trace rows plus `roster`,
  `aggregation-selection`, dispatch, and result events. Its `Train` message uses
  `RecordDict` with `ConfigRecord` and `ArrayRecord`.

The pinned Flower submodule is at `4f9be0f`, while the installed runtime
requirement is `flwr[simulation]==1.43.0`. The project code in
`scripts/fedlora/` is the implementation being used; `flower/` is the upstream
source checkout kept for inspection or Flower-level work.

### 6.7 Failure timeline

| Event | Trace | Live / TCP |
| --- | --- | --- |
| Upload omitted | Seeded slot removed after training | Client-side random drop or timeout |
| Late reply | Arrives at a later symbolic tick | Arrives in real time; may exceed `max_age` or be stale |
| Duplicate | Message from same client rejected while buffered | Same client/ticket rules; duplicate tickets are ignored |
| Client disconnect | Not modelled in trace; missing jobs simply lack replies | Leave marks ticket disconnected; timeout path handles lost replies |
| Stale update | Applied only by buffered methods, with discount | Same |
| Out-of-date job | N/A; round methods do not dispatch into a previous round | Buffered methods may dispatch a newer job after a commit |
| Run end | Force final commit at last simulated tick | Force when all attempts complete or on stop |

The design deliberately separates "the client failed to reply" from "the reply
was old." A missing reply has no effect on aggregation except reducing the
accepted cohort; an old-but-valid reply can be used with a lower weight by the
buffered methods.

## 7. Transports and protocols

### 7.1 TCP framing

Both TCP endpoints exchange one request/response per connection. A packet is:

```text
4-byte metadata length (big-endian unsigned int)
4-byte tensor payload length (big-endian unsigned int)
UTF-8 JSON metadata
raw little-endian float32 tensor payload
```

The JSON metadata has two members:

```json
{"fields": {...}, "arrays": [["layer:a", rows, columns], ...]}
```

Limits enforced by the protocol:

- control metadata: 256 KiB;
- tensor payload: 16 MiB;
- at most 4,096 matrices;
- tensor dimensions 1–4,096;
- packet must declare at least one metadata byte;
- array total bytes must equal the declared payload length.

Tensors are converted to contiguous `<f4` arrays. Non-finite values and wrong
factor sets are rejected after reconstruction. The protocol version is 1. A
malformed request results in an error packet where possible, or a closed
connection if the stream is incomplete.

### 7.2 TCP request kinds and lifecycle

| Direction | Kind | Purpose |
| --- | --- | --- |
| Client → server | `hello` | Read server options and whether a dataset service is available |
| Client → server | `dataset-start` | Lease a server shard for a device/session |
| Client → server | `dataset-chunk` | Read base64 bytes at an offset |
| Client → server | `register` | Join a run with rank, steps, examples, precision, delay, and local-data flag |
| Server → client | `registered` | Options and assigned profile |
| Client → server | `poll` | Ask for a job, `idle`, or `done` |
| Client → server | `progress` | Best-effort step acknowledgement |
| Client → server | `result` | Upload adapter factors and token/byte counts |
| Client → server | `dropped` | Report a client-side dropout |
| Client → server | `client-error` | Report local training/validation failure |
| Client → server | `leave` | Graceful departure |
| Server → client | `job` | Ticket key, profile, attempt, dispatch version, method, adapter payload |
| Server → client | `idle` | No ticket currently available |
| Server → client | `done` | Run finished; may include an error |
| Server → client | `ack`, `ignored`, `error` | Result acknowledgement, stale/duplicate ticket, or request error |

The server uses an optional shared token from `FEDLORA_SOCKET_TOKEN`. The token
is included in every packet and checked with constant-time comparison. If the
server token is empty, any client with a matching protocol version can send
requests. Device IDs are 1–64 characters from letters, numbers, dot, hyphen,
and underscore. Sessions are 32 lowercase hex characters. With
`--session-file`, a client persists a session ID so a restart can represent the
same device; otherwise the session is per process.

The server checks:

- the workload requires or forbids local data;
- the rank is one of 2, 4, 8, 16;
- the precision is supported by the model;
- example/step/delay limits;
- that a device ID belongs to the same session;
- that a result references a currently outstanding, unexpired job ticket;
- adapter layer keys, shape against the dispatched snapshot, and finiteness;
- shared `A` equality for FFA-LoRA.

A job ticket has a random key and an expiry based on the reply timeout. One
outstanding job per device is stored in the mailbox. When a result is accepted,
the ticket is cleared and an arrival is placed in the pending map. Retrying a
result for a cleared or expired ticket returns `ignored`; the server does not
apply it twice. Progress messages are best-effort and do not change the adapter.

### 7.3 Reconnect and dataset service

Clients retry failed network RPCs until `--reconnect-timeout`. A transient
connection failure therefore does not immediately abandon a job. A poll can
return `job` again for the same ticket if the previous poll response was lost.
After a result is accepted, a retried result is ignored rather than applied a
second time. A device that leaves while holding a ticket produces a
`disconnected` arrival, and future dispatches skip that device.

The server can serve training shards itself. If `--dataset-dir` contains
`client-*.jsonl` files, a data-model client without `--train-file`:

1. asks for options via `hello`;
2. requests `dataset-start` with device ID and session;
3. receives a lease to the next shard in sorted round-robin order;
4. downloads the file in 96 KiB base64 chunks;
5. parses the rows locally;
6. registers as a local-data client.

Leases are keyed by `(device, session)`, so a reconnect in the same session
keeps the assigned shard. The server exposes the shard name and byte size to
the client. This path is how the dashboard's dynamic TCP server supports
devices that do not bring their own file. It also means the shard bytes leave
the server, so the dataset must be one the operator intends to distribute.

### 7.4 Flower records

[`flower_records.py`](scripts/fedlora/flower_records.py) encodes the same job
and reply contract into Flower records.

A training request contains:

- `job`: client ID, tick, version, rank, steps, examples, precision,
  `reply-delay`, method, and (for FFA) shared-`A` digest;
- `adapter`: all factors, or only `B` for FFA;
- `backbone-delta`: for FLoRA jobs where the previous accumulated state is
  non-empty.

A reply contains the adapter (all factors or only `B`) and a job record with
tick, version, precision, input/supervised tokens, and frozen-parameter bytes.
The server verifies the returned tick/version and precision before decoding.
The `ArrayRecord` conversion uses named arrays and casts to FP32.

### 7.5 Transport security posture

The TCP transport is a plaintext LAN protocol. It is not designed for hostile
networks. Specific points:

- The optional shared token is sent in plaintext and is not a substitute for
  TLS or per-client credentials.
- Device identity is a self-declared device ID plus session ownership. It is not
  a verified hardware or user identity.
- Adapters and metadata are visible to the network and the server.
- The HTTP dashboards bind to loopback by default (`127.0.0.1`). The training
  TCP server in the dashboard binds to `0.0.0.0` so LAN devices can join.
- The client web UI restricts requests to its loopback host and permits only
  same-origin requests; the dashboard uses local browser controls.
- There is no secure aggregation, differential privacy, model-update
  encryption, or robust aggregation against poisoned updates.
- Request validation protects availability and shape invariants, not the
  integrity of model training against a malicious participant.

### 7.6 Host and port defaults

| Service | Default | Notes |
| --- | --- | --- |
| Training dashboard | `127.0.0.1:8765` | `python -m fedlora.dashboard`; TLS not provided |
| TCP training server | `127.0.0.1:5100` or `0.0.0.0:5100` | Dashboard launch uses `0.0.0.0`; lower-level default is loopback |
| TCP client web UI | `127.0.0.1:8766` | Optional `--web-ui`; loopback-only |
| Standalone inference | `127.0.0.1:8768` | Optional `--port` |
| Flower SuperLink | loopback random port, managed by dashboard | `--insecure --simulation` in local runs |

The lower-level TCP CLI's address defaults to `127.0.0.1`. The README's
dashboard-controlled server binds `0.0.0.0`; the `fedlora.server` wrapper
prefills the dashboard's TCP server port.

## 8. Models, data, and precision

### 8.1 Backend catalog

`get_backend(name, seed, ...)` in [`backends.py`](scripts/fedlora/backends.py)
selects a task-specific backend:

| Backend | Base/model | Data | Notes |
| --- | --- | --- | --- |
| `fixture` | Linear 24×24 projection | Seeded synthetic regression | NumPy only; fast end-to-end checks |
| `gpt-neo` | Local GPT-Neo config, ~125K parameters | Seeded synthetic token sequences | Fast PEFT integration check |
| `tinystories` | Pretrained `roneneldan/TinyStories-1M`, ~3.746M parameters | Dolly-15k or synthetic tokens when no dataset is supplied | Main language-model demo |
| `tinystories-2k` | Compact two-block, 2,048-vocab construction | Prepared Dolly splits | Matched research benchmark |
| `stories-llama` | Xenova `llama2.c-stories15M`, ~15M parameters | Prepared Dolly splits | NumPy FP32 Q/V training; NPZ/GGUF export |

`tinystories` and `tinystories-2k` use the PEFT trainer in
`language_model.py`; `stories-llama` uses the separate NumPy implementation in
`demos/llama/`. `tinystories-2k` requires a prepared Dolly split. The LLaMA
backend also requires a prepared dataset and a model bundle. The fixture and
synthetic GPT-Neo need no downloads.

### 8.2 NumPy fixture

The fixture is intentionally small:

- input dimension 24, one projection layer, target generated from a rank-3
  weight matrix over 3 latent directions;
- initial `A` is random with scale 0.1, initial `B` is zero;
- local training uses batches of 8 examples, learning rate 0.05, and the
  profile's step count;
- evaluation uses 80 examples from a fixed seed and reports `fixture_mse`.

It supports every adapter operation with no model downloads, and is used for
transport, UI, packaging, and aggregation plumbing checks. Its numbers are not
evidence about language-model quality. [Fixture implementation](scripts/fedlora/fixture.py)

### 8.3 TinyStories GPT-Neo

`LanguageModel` loads the pinned `roneneldan/TinyStories-1M` revision,
freezes the base, and wraps the attention `q_proj` and `v_proj` projections in
PEFT LoRA. It uses `lora_alpha = rank`, so the effective update has scaling 1.
The optimizer is AdamW over trainable parameters. Dolly examples are formatted
as:

```text
Instruction: ...
Context: ...

Response:
...
```

Prompt and padding labels are masked with `-100`; loss is computed only on
response tokens. Training batches are selected from the client's local split.
When no dataset is supplied, the backend generates seeded token sequences.

The `tinystories-2k` model is a compact research model: it keeps the first and
last pretrained blocks, trims the tokenizer vocabulary to the first 2,048 BPE
tokens plus the original end-of-text token, and preserves the matching
embedding rows. The trimmed construction is intended for controlled policy and
rank experiments, not as a general-purpose model. The full TinyStories model is
used for the dashboard and chat.

Precision handling for frozen weights:

- **FP32:** no conversion; all tensors FP32.
- **FP16:** all non-trainable parameters, including embeddings and the tied
  output head, are cast to FP16.
- **NF4:** frozen linear layers other than the output head are replaced with
  bitsandbytes `LinearNF4` (with NF4 `Params4bit` weights) while embeddings,
  the tied head, biases, and normalization remain in FP16.

Adapter factors stay FP32 in all cases, as do communication tensors and server
evaluation. `frozen_parameter_bytes` reports the client's frozen storage. The
demo trainer reuses a model for a compatible profile and reloads the dispatched
adapter; FLoRA and backbone-delta jobs use the general path. The client's
evaluation is local holdout-aware, while the server evaluates the global
adapter.

### 8.4 Pretrained TinyStories LLaMA

The `stories-llama` profile uses the 15M LLaMA checkpoint from
`Xenova/llama2.c-stories15M` at revision `17c2f1e`. The verified bundle has a
context limit of 256 tokens, vocab 32,000, hidden size 288, six layers, and six
heads. The NumPy trainer:

- loads `config.json` and `base_weights.npz` into frozen arrays;
- validates the LLaMA shape assumptions (RMSNorm, SwiGLU, RoPE, no biases, no
  scaling);
- implements forward and analytical backward passes for Q/V LoRA factors;
- supports grouped-query attention and tied/untied output heads;
- trains only `q_proj` and `v_proj` factors with a custom AdamW update;
- holds the base weights fixed.

The server can build a base bundle from a local Hugging Face source and a
llama.cpp checkout. The bundle contains the copied `config.json` and
`tokenizer.json`, `base_weights.npz`, a `base.gguf` converted with
`convert_hf_to_gguf.py --outtype q8_0`, and `base.json` with the
`weights_sha256` fingerprint. If a bundle already exists, the server verifies
that fingerprint instead of rebuilding it.

Each committed version is published in `adapters/version-<version>/` as
`global_lora.npz` and `global_lora.gguf`; `adapters/latest.json` records the
version, directory, and base hash. The GGUF writer emits FP32 Q/V LoRA tensors
with `alpha = rank`, permutes Q rows into llama.cpp's interleaved RoPE order,
and rejects non-finite or incompatible factors. Inference with llama.cpp loads
`base.gguf` plus the latest adapter GGUF. The export/inference utilities are in
[`demos/llama/`](scripts/fedlora/demos/llama).

### 8.5 BERT-Tiny on Amazon MASSIVE

The MASSIVE demo uses `google/bert_uncased_L-2_H-128_A-2` (BERT-Tiny) at a
pinned revision. A shared 60-way intent head is fitted once on a calibration
reservation, then frozen. LoRA is applied to the encoder's attention query and
value projections.

Data preparation:

1. Download the official MASSIVE 1.1 US English archive (or use a cached
   local JSONL).
2. Keep the official train/dev/test partitions.
3. Reserve 20% of training examples per intent for the shared head calibration.
4. Group the remaining training data by domain and balance the domain groups
   across clients; each device receives a set of domains, labels, ranks, and
   step budgets.
5. Evaluate on the official dev split during training and the official test
   split at the end.

Each client uses a mix of a local-intent loss and a global-label loss
(0.8/0.2) so it can distinguish seen labels while retaining the shared output
space. Evaluation reports overall, per-device, seen-intent, and unseen-intent
accuracy/loss. The default demo supports 3–5 clients (3 in the prepared runs),
methods `compact`, `dense`, and `fedit`, and zero simulated loss with optional
client-side dropout.

### 8.6 Dolly-15k preparation

Dolly is the primary text workload for federated LoRA experiments. The loader:

- downloads the pinned public JSONL or accepts a local copy;
- verifies the pinned dataset checksum when downloading;
- strips whitespace, drops empty instruction/response/category records, and
  deduplicates by `(instruction, context)` after whitespace normalisation;
- holds out a global validation set by category (default 10%);
- assigns the rest to five clients with 50/25/15/7/3% quantity targets,
  category affinities drawn from a Dirichlet distribution, and client validation
  splits;
- writes a `splits.json` manifest with dataset hash, seed, Dirichlet alpha,
  fractions, and index lists.

`load_dolly` validates the manifest's schema, hash, five non-empty client
splits, global holdout, and exact coverage of all row indices. Seeds 17, 23, and
41 are used by the main study. The seed-17 split has 1,483 global holdout
examples. The shard exporter used by TCP creates separate `client-*.jsonl`
files and a server `validation.jsonl`; holdouts are excluded from every training
shard. See [`dolly.py`](scripts/fedlora/dolly.py) and
[`distributed/data.py`](scripts/fedlora/distributed/data.py).

### 8.7 Evaluation semantics

Language-model evaluation reports, per split:

- `loss` (mean response-token negative log-likelihood);
- `perplexity = exp(loss)`;
- validation token count and example count.

Splits are the global holdout and each client's holdout. The summary metric
`worst_client_perplexity` is the maximum over client splits, not a separate
model. `full_holdout` evaluation uses every example rather than the configured
budget. The LLaMA trainer uses token-budgeted batches and early stopping by
max tokens/examples. The GPT demo uses similar bounded batches to keep CPU
memory under control.

Classification evaluation reports accuracy, cross-entropy loss, and example
count for overall and per-device views, including seen/unseen intent masks.

The fixture reports mean squared error on a fixed evaluation partition. Chat
generation is qualitative and supplemental; quantitative claims come from
holdout metrics.

### 8.8 Precision scope

FP16/NF4 apply to frozen base weights in supported PEFT workloads; they do not
change adapter transport dtype. The LLaMA NumPy trainer is FP32 only. The
fixture is FP32 only. The server rejects an unsupported precision for a model
during TCP registration or Flower startup. In the mixed profile, precision is
recorded per client and appears in telemetry. This lets ablations separate
storage savings from changes in update quality.

## 9. Artifacts, metrics, and telemetry

### 9.1 Run directories

The dashboard creates a run directory named by timestamp plus a short UUID. The
output root defaults to `outputs/dashboard`, with workload-specific
subdirectories for `local-tcp` and `massive`. A run typically contains:

- `run.toml` and/or `config.json`: effective settings;
- `events.jsonl`: JSONL events from the server and clients;
- logs: Flower/SuperLink, TCP, or MASSIVE process logs;
- `global-adapter.npz` for TinyStories checkpoints;
- `adapters/` for LLaMA version directories and `latest.json`;
- exported result files or reports.

Model artifacts (checkpoints and LLaMA adapter versions) are written only after
a commit. Telemetry, configuration, and process logs can exist for failed or
empty runs. A final adapter is version 1 or later; an all-dropped run does not
fabricate a checkpoint. Intermediate versions are visible in telemetry and, for
LLaMA, in the adapter publisher's version directories.

### 9.2 NPZ checkpoints

[`checkpoint.py`](scripts/fedlora/checkpoint.py) saves a schema-1 NPZ with:

- `metadata`: JSON containing `schema`, `config`, and sorted `layers`;
- `a0`, `b0`, `a1`, `b1`, ... arrays for the sorted layers.

`ModelConfig` records model name, seed, context length, optional method,
version, and whether the data was Dolly. Writes use a temporary file followed by
an atomic replace. The reader uses `allow_pickle=False` and validates schema,
supported model names, positive version, and context 16–2048 before returning
the adapter; downstream code validates factor shapes against the intended
model. The inference catalog skips corrupt checkpoints instead of failing the
whole list.

### 9.3 LLaMA adapter publication

`AdapterPublisher` in `demos/llama/export.py`:

- requires an empty output directory for a new run;
- uses a single background worker and a queue capped at two pending versions;
- stages each version in a temporary directory and renames it into place after
  both NPZ and GGUF are written;
- writes the new `latest.json` manifest last, atomically;
- waits for pending work when its context exits normally;
- removes/cancels queued work if the context exits with an error.

`latest.json` includes the version, version directory, and base SHA-256. The
GGUF writer rejects unknown layers, bad factor shapes, rank 0, and non-finite
values.

### 9.4 Event stream

`telemetry.file_sink` appends one JSON object per line (with an `at` epoch
timestamp when used) using a single append system call. In Flower subprocesses,
multiple workers can append to the same file; each line is written with one
`os.write`. stdout is also used by the in-process and TCP runners.

Important event families:

| Event | Meaning |
| --- | --- |
| `listening` | TCP server bound and accepting requests |
| `registered` / `disconnect` / `reconnected` | TCP roster changes |
| `roster` | Effective profiles chosen for a run |
| `aggregation-selection` | Auto chose a method and recorded the reason |
| `dispatch` | A job was sent to a client, with adapter download size if available |
| `client-start` / `client-step` | Local training progress |
| `client-upload` | Client acknowledged an upload, with payload bytes |
| `result` | Server outcome: received, dropped, delayed, buffered, invalid, expired, repeated, timed-out, disconnected, etc. |
| `aggregate-start` | Buffer accepted replies and began aggregation |
| `commit` | A new adapter version was published |
| `initial` / `tick` | Periodic rows with version, accepted ages, counts, and metrics |
| `validation` | Deferred validation for a version |
| `influence` | Background leave-one-out result and cumulative influence |
| `checkpoint` | A final NPZ was saved (TCP flow) |
| `final` | Run completion and final metrics |

A row from `simulate` also contains accepted ages, dropped/missing/invalid
clients, token totals, upload/download byte counts when requested, and quality
metrics when evaluated. A field can be absent when it is not applicable to that
run.

### 9.5 Metrics and their interpretation

- **Loss** is mean negative log-likelihood on supervised (response) tokens for
  language models, or cross-entropy for classification.
- **Perplexity** is `exp(loss)`. It is comparable only under the same tokenizer,
  split, and data preparation. Lower is better.
- **Worst-client perplexity** is the maximum client-holdout perplexity. It
  exposes a model that improves globally while hurting one device.
- **Fixture MSE** is the fixed fixture evaluation mean squared error and is a
  plumbing signal, not an LM quality claim.
- **Upload bytes** are adapter tensor payload sizes, not complete network bytes;
  transport framing and metadata are excluded.
- **Aggregation seconds** measures the merge call and its factor/SVD work.
- **Leave-one-out influence** is a Frobenius distance in effective-update
  space. **Gini** summarises concentration across clients. Neither is a
  statistical estimator of data value.
- **Frozen-parameter bytes** reports the stored frozen base representation; it
  is not process RSS.

### 9.6 Caching and logs

Hugging Face models/tokenizers are cached under `outputs/hf-cache` by default
when neither `HF_HOME`, `HF_HUB_CACHE`, nor `TRANSFORMERS_CACHE` is set and a
prepared cache directory exists. This makes dashboard, chat, and inference
commands reuse prepared offline assets. A user-configured cache is never
overridden. Setting `HF_HUB_OFFLINE=1` prevents downloads in tests/CI.

Chat/inference logging uses a rotating file `chat.log` (512 KB, two backups) and
records catalog loads, request validation, model loading, prompt length,
generation start/stop timings, token counts, and errors. The server's
`FEDLORA_STARTUP_PROFILE` environment variable writes `startup-stage` events
with elapsed time and peak RSS for selected startup phases.

## 10. Interfaces and operation

### 10.1 Installation

From the repository root, Python 3.11–3.13:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'numpy>=2.0.2,<3'   # fixture-only quick start
python -m pip install -e ./scripts           # base package + Flower runtime
python -m pip install -e './scripts[training]'   # PEFT/TinyStories/MASSIVE
python -m pip install -e './scripts[report]'     # charts
python -m pip install -e './scripts[low-precision]'  # NF4
```

The core package depends on `flwr[simulation]==1.43.0` and
`numpy>=2.0.2,<3`. Training extras add PyTorch, Transformers, and PEFT;
`low-precision` adds bitsandbytes; `report` adds matplotlib. The repository's
pinned CPU environment is in
[`scripts/requirements-cpu-linux-py313.txt`](scripts/requirements-cpu-linux-py313.txt).

### 10.2 Main entry points

| Command | Purpose |
| --- | --- |
| `python -m fedlora.demos --clients 3 --ticks 2 --dropout-rate 0` | Launch a local TCP server and clients using the NumPy fixture |
| `python -m fedlora.dolly --output ...` | Prepare a checksum-verified Dolly split |
| `python -m fedlora.distributed.data --dataset-dir ... --output ... --clients N` | Export TCP training shards and a server validation file |
| `python -m fedlora.dashboard` | Training console on loopback 8765 |
| `python -m fedlora.server --port 5100` | Console with prefilled TCP port; default TinyStories LLaMA view |
| `python -m fedlora.server --port 5100 --demo massive` | Start the console on the MASSIVE view |
| `python -m fedlora.distributed.server ...` | Lower-level standalone TCP training server |
| `python -m fedlora.distributed.client ...` | Standalone TCP client (fixture, PEFT, LLaMA) |
| `python -m fedlora.demos.random_clients ...` | Launch a stochastic local TCP client roster |
| `python -m fedlora.run ...` | In-process seeded simulator with fixture/LM/central modes |
| `python -m fedlora.demos.massive ...` | Run the BERT-Tiny MASSIVE demo |
| `python -m fedlora.inference` | Standalone inference/chat server on 8768 |
| `python -m fedlora.demos.llama.inference` | CLI generation with llama.cpp and latest adapter |
| `python -m fedlora.demos.llama.export` | Prepare a LLaMA base bundle from an HF source |
| `python -m fedlora.aggregation_study` | Compare all methods across shared conditions |
| `python -m fedlora.matched_study` | Run the matched Dolly comparison matrix |
| `python -m fedlora.dropout_study` | Run dropout and policy ablations |
| `python -m fedlora.system_profile` | Profile clients and dense/compact aggregation |
| `python -m fedlora.matched_report DIR` | Build the matched-study report from run records |
| `python -m fedlora.dropout_report DIR` | Build the dropout/policy report |
| `python -m fedlora.dropout_sweep_report DIR` | Build the sweep report |
| `python -m fedlora.report DIR --seeds ...` | Build the basic multi-seed report |
| `flwr run ./scripts --stream ...` | Run the Flower ServerApp/ClientApp directly |

### 10.3 Quick command recipes

Five-client fixture simulation:

```sh
PYTHONPATH=scripts python -m fedlora.run --ticks 8
```

Fixture over TCP without downloads:

```sh
PYTHONPATH=scripts python -m fedlora.demos --clients 3 --ticks 2 --dropout-rate 0
```

Dashboard:

```sh
python -m fedlora.dashboard
```

Standalone TCP server and one client:

```sh
PYTHONPATH=scripts python -m fedlora.distributed.server --model fixture \
  --port 5100 --min-clients 1 --max-clients 2 --ticks 1
PYTHONPATH=scripts python -m fedlora.distributed.client \
  --host 127.0.0.1 --port 5100 --id client-1 --rank 4 --steps 2 --examples 20
```

MASSIVE:

```sh
python -m fedlora.demos.massive --clients 3 --rounds 1
```

LLaMA bundle and inference:

```sh
python -m fedlora.demos.llama.export --source path/to/hf --bundle path/to/bundle \
  --llama-cpp path/to/llama.cpp
python -m fedlora.demos.llama.inference --bundle path/to/bundle \
  --adapters outputs/llama-run "Once upon a time"
```

Aggregation benchmark:

```sh
python -m fedlora.aggregation_study
```

The README and STATE contain longer, platform-specific recipes for Windows/WSL,
Termux, Flower, offline rehearsals, and packaged clients.

### 10.4 Training console

The dashboard is a threaded Python HTTP server that manages one active run at a
time. Its run manager:

- validates settings against bounded defaults;
- creates isolated run directories;
- launches Flower via a local SuperLink (`flwr run --stream` with generated
  federation config, logs, and telemetry) or launches the dynamic TCP server and
  local clients;
- drains stdout/event files into a run snapshot;
- supports stopping and marks results as stopped, failed, or completed;
- exports event/log files and exposes model/aggregation options.

Flower runs use 5 simulated supernodes by default, with the `workers` setting
passed into the federation configuration. TCP runs use the dynamic server
described above; local
clients are launched after the server reports `listening`. The TCP view can add
another simulated client while a run is active. Remote clients can connect to
the same listener.

The dashboard UI offers:

- model, aggregation method, trace/live mode, outage pattern, dropout rate,
  ticks, seed, buffer settings, staleness, clipping, example cap, sequence
  length, evaluation budget, learning rate, precision, and per-device
  rank/step/delay overrides;
- TinyStories and MASSIVE views;
- charts for validation by version/client steps, uploads and volumes;
- chat;
- run log/event export and checkpoint/adapter paths.

Default dashboard model is TinyStories LLaMA 15M; the model menu also exposes
TinyStories GPT-Neo, TinyStories 2K, GPT-Neo 125K, and the fixture. Default
methods include Flower `auto`; live mode is restricted to Auto/Compact/Dense.
The UI validates assets and will auto-detect prepared Dolly splits, validation
files, LLaMA bundles, and dataset directories under `outputs`.

The dashboard's main HTTP surface:

- `GET /api/options` — defaults, prepared paths, models, methods, datasets;
- `POST /api/run`, `POST /api/stop` — Flower run control;
- `GET /api/run` — run snapshot and event/log cursors;
- `GET /api/export/events`, `GET /api/export/log` — downloads;
- `GET /api/chat/models`, `GET /api/chat/logs`, `POST /api/chat`,
  `GET /api/export/chat` — chat;
- `/api/local-tcp/*` — server validation, start/stop, extra client, events/config;
- `/api/massive/*` — MASSIVE settings, run/stop, results, predictions.

### 10.5 TCP client UI

`python -m fedlora.distributed.client --web-ui` starts a loopback UI on 8766 by
default. It shows connection state, server model, optimizer progress, and
acknowledged uploads, and can start/stop the client, including reconnect
attempts. It is separate from the training dashboard and is designed for a
device that only runs the client.

Security checks in the client UI:

- bind to loopback;
- only accept `Host` values for loopback and an Origin equal to the local UI;
- read JSON only, with a 16 KiB limit and a 5-second socket timeout;
- device ID regex, rank constraints, and path strings;
- a LLaMA bundle requires a local training file;
- stop requires an empty JSON object.

Its endpoints are `GET /api/client` and `POST /api/start` or `/api/stop`, plus
its static HTML/CSS/JS. It does not expose the training server or the dashboard.

### 10.6 Inference and chat

The inference service and dashboard Chat share generation code in
[`inference/engine.py`](scripts/fedlora/inference/engine.py). The catalog
includes a pretrained base `base:tinystories` plus saved TinyStories
checkpoints discovered under `outputs/` (and explicit checkpoint paths for the
standalone service). Corrupt checkpoints are logged and skipped. The dashboard
uses the checkpoint in the active run's directory when relevant.

Chat requests are validated:

- 1–17 alternating messages ending in a user message;
- 1–3,000 characters per message;
- max response tokens 1–128;
- temperature 0–1.5;
- story or Dolly prompt mode;
- adapter strength 0–1.

Generation is serialized because CPU inference is not parallelised per service.
The response is streamed as newline-delimited JSON events (`start`, `text`,
`done`, or `error`). Prompt modes differ: story continuation uses chat-like
history, while Dolly mode requires a Dolly-trained checkpoint and uses the
instruction/context/response format. The adapter strength scales `B` before
loading, comparing base-like and fine-tuned behaviour without modifying the
checkpoint. A light repeated-trigram filter applies when an adapter is active.
The base TinyStories context is capped at 512 tokens in the chat engine. The
separate LLaMA inference CLI uses llama.cpp with the bundle context.

Failed/interrupted streams are reported and the UI removes a failed assistant
turn from subsequent model context. Chat is a usability feature, not the
primary quantitative evaluation.

### 10.7 MASSIVE interface

The MASSIVE view exposes rounds, client count, seed, method, and dropout
settings (defaults: 3 clients, 6 rounds, seed 17, compact), prepares the
model/data, shows per-device domain/label assignments and local budgets, and
displays shared, baseline, and local-only predictions.
The CLI can also run the full server/client workflow directly. The final test
evaluation covers all official test examples (2,974 at the pinned revision) in
the recorded runs. Baseline scoring fits the head before federated training;
local-only controls train each device alone for the same job budget.

### 10.8 Environment variables

| Variable | Effect |
| --- | --- |
| `PYTHONPATH=scripts` | Run modules from the checkout without installing the package |
| `FEDLORA_SOCKET_TOKEN` | Optional shared token for TCP server/client authentication |
| `FEDLORA_STARTUP_PROFILE` | File path for startup stage timing/RSS events |
| `HF_HOME`, `HF_HUB_CACHE`, `TRANSFORMERS_CACHE` | Explicit Hugging Face cache selection |
| `HF_HUB_OFFLINE=1` | Offline model/data loading (used in tests/CI) |
| `LLAMA_CPP_LIB_PATH` | Directory containing llama.cpp shared libraries for standalone inference |
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` | Thread caps used by tests, scripts, and dashboard subprocesses |

The local cache helper only sets `HF_HOME` when none of the cache variables is
set and `outputs/hf-cache/hub` exists.

## 11. Experiments and verified results

### 11.1 Research harnesses

The experiment modules share the same simulator and record format:

- **Matched Dolly study** (`matched_study.py`): TinyStories 2K, five clients,
  seeds 17/23/41, context 48, eight planned ticks, 19 optimizer steps per tick
  across the cohort, 0% and 30% correlated loss, fixed-rank methods,
  heterogeneous ranks, a centralized reference, and a rank-spread comparison.
  It evaluates 24 examples per split at checkpoints; initialization and final
  evaluation use full holdouts. It checks split manifests and settings before
  reusing records.
- **Dropout sweep** (`dropout_study.py`): compact SVD under zero, random,
  correlated, and bursty loss at 10/30/50%, with a paired zero-loss control.
  The policy study ablates cap, clipping, and staleness discount independently.
  Reports pair runs and check that budgets and split hashes match.
- **Aggregation benchmark** (`aggregation_study.py`): all seven methods under
  clean, random-30%, correlated-30%, bursty-30%, delayed, skewed-weights, and
  mixed-rank conditions. Fixed-rank methods are skipped only for mixed ranks.
  It resumes completed cells, validates tick sequences, drop schedules, and
  metrics, ranks quality and upload efficiency, writes normalized 0–100 scores
  within each condition, and generates charts/report tables. The fixture
  matrix is a plumbing/method comparison; language-model claims require a
  prepared LM backend.
- **System profiling** (`system_profile.py`): fresh single-process workers
  isolate setup and training; dense versus compact SVD are run on identical
  replies; it records setup/training/merge times, peak RSS, token counts,
  payload bytes, and effective-update distance.
- **Reports** (`report.py`, `dropout_report.py`, `dropout_sweep_report.py`,
  `matched_report.py`): validate recorded runs against settings, split hashes,
  and expected schedules, then regenerate Markdown/JSON/chart outputs.

### 11.2 Matched FP32 Dolly results

The completed three-seed study (TinyStories 2K, five clients, FP32) measured
final global and worst-client perplexity on complete holdouts. Lower is better.

| Method | Loss setting | Global perplexity | Worst-client perplexity | Upload KiB/tick |
| --- | --- | ---: | ---: | ---: |
| Centralized LoRA | pooled | 1,652.9 ± 60.2 | 1,828.9 ± 129.1 | 0.0 |
| FedIT | 0% | 2,727.3 ± 76.4 | 2,967.6 ± 217.9 | 80.0 |
| FedIT | 30% correlated | 2,839.4 ± 125.4 | 3,086.5 ± 237.9 | 56.0 |
| FFA-LoRA | 0% | 7,292.7 ± 460.3 | 7,732.3 ± 813.0 | 40.0 |
| FFA-LoRA | 30% correlated | 7,532.1 ± 527.9 | 7,986.1 ± 772.1 | 28.0 |
| FLoRA | 0% | 4,024.4 ± 145.6 | 4,337.7 ± 296.6 | 76.0 |
| FLoRA | 30% correlated | 4,245.0 ± 54.8 | 4,554.0 ± 210.1 | 58.3 |
| FlexLoRA | 0% | 2,760.1 ± 149.5 | 3,027.1 ± 333.7 | 76.0 |
| FlexLoRA | 30% correlated | 2,922.1 ± 187.3 | 3,165.2 ± 298.6 | 58.3 |
| Compact SVD | 0% | 5,128.2 ± 93.4 | 5,454.2 ± 314.6 | 76.0 |
| Compact SVD | 30% correlated | 5,116.7 ± 111.1 | 5,433.0 ± 219.1 | 58.3 |

Interpretation from the recorded study:

- Fixed-rank FedIT had the best final federated quality in both conditions.
- FlexLoRA was the closest heterogeneous-rank method.
- FFA-LoRA uploaded the least, at a quality cost on this workload.
- Compact SVD's buffered update path was slower to reach the same quality and
  accepted fewer updates in the loss run; it still improved holdout loss and
  converged in every seed.
- Rank spread costs are large for slot-padding and small for compact SVD:
  wide ranks raised global perplexity by 53.9% for FedIT-padded versus 2.7% for
  compact SVD against their flat-rank controls.
- These numbers use a small, restricted-vocabulary model and one tokenizer;
  they are comparisons within this setup, not universal rankings.

### 11.3 MASSIVE results

Three compact-SVD runs with seeds 17, 23, and 41, three devices, six device-job
rounds, zero simulated loss, and 2,974 official test examples:

| Seed | Initial accuracy | Federated accuracy | Initial loss | Federated loss |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 65.87% | 69.57% | 1.3028 | 1.1902 |
| 23 | 63.08% | 67.89% | 1.3854 | 1.2343 |
| 41 | 64.09% | 67.25% | 1.3248 | 1.2347 |
| Mean | 64.35% | 68.24% | 1.3377 | 1.2197 |

Across nine device-seed pairs, mean accuracy on intents outside a device's
training shard was 68.22% with the shared adapter and 46.74% with local-only
controls; the shared adapter won all nine. The demo's final test scores also
include per-device seen/unseen intents. The dataset is public and the model is
tiny; this demonstrates knowledge sharing in the harness rather than a
production-grade classifier.

### 11.4 Dropout, policy, and clipping findings

- The short full-vocabulary dropout sweep compared 10/30/50% random, bursty, and
  correlated loss using eight global validation examples per split. Loss counts
  were exact (2, 6, or 10 of 20 planned uploads). Correlated loss sometimes had
  lower worst-client perplexity than random loss at these small budgets; this is
  schedule-/budget-specific.
- Under a full-holdout 30% correlated-loss comparison, compact SVD with a 3,000
  example cap, 0.5 clip bound, and staleness exponent 1 produced mean global
  perplexity 5,116.7 (worst-client 5,433.0, influence Gini 0.387) across seeds.
  Disabling the cap produced 4,914.1; disabling clipping produced 3,589.1;
  disabling the staleness discount produced 4,776.6 in the same comparison.
  In that setting, cap and clipping reduced influence concentration at a
  quality cost, while disabling the staleness discount improved the measured
  metrics but still left expiration in force.
- Clipping threshold search selected 0.75 as a locked experimental bound for a
  50% stress trace, improving global/worst-client perplexity vs 0.5 while
  increasing Gini modestly. This is an empirical configuration with recorded
  budgets, not a universal recommendation.
- All these results depend on the Dolly splits, model, stages, and seeds; the
  reports preserve per-seed and per-client detail.

### 11.5 Precision and system costs

Mixed-precision runs produced final compact-SVD global perplexities of
5,116.7 ± 111.1 (FP32), 5,130.0 ± 111.5 (FP16), and 5,115.7 ± 96.4 (mixed) in
the recorded comparison. Across five methods at 30% loss the largest absolute
mean paired change was 0.59% (FlexLoRA). Isolated client measurements showed
frozen storage of about 1.381 MiB (FP32), 0.690 MiB (FP16), and 0.550 MiB
(NF4), with peak RSS staying roughly 810–837 MiB. On the tested CPU, low
precision was slower for local training, so it trades model quality/storage
against time, not a universal speed-up.

Server profiling on identical replies showed compact SVD's reduced SVD input
(32 KiB → 6.125 KiB per layer for two low-rank clients) and lower median merge
time (6.61 ms → 5.49 ms) in that case, but dense SVD was faster with all five
clients when the reduced core reached layer size (13.78 ms vs 19.44 ms). The
aggregation benchmark and `auto` live route reflect that trade-off.

### 11.6 Flower and TCP verification

- Five-client Flower trace runs matched explicit FedIT and FlexLoRA controls on
  final fixture error, accepted cohorts, and uploaded bytes in recorded tests.
- A live synthetic GPT-Neo Flower run selected Dense SVD first and Compact SVD
  on the next two commits, accepted stale replies, and applied staleness
  discounts.
- A three-client TCP fixture rehearsal accepted six uploads and reached version
  2; a two-client LLaMA TCP benchmark published versioned NPZ and GGUF files.
- A loopback LLaMA TCP client profile (rank 8, two steps) had a median launch to
  first acknowledged upload of 2.46 s across six processes; the isolated
  two-step job took 0.514 s, with most time in transformer computation and
  vocabulary projection/softmax/loss. Median client peak RSS was 155 MiB.
- On an Intel Core i3-3217U, median time to final adapter for a two-round LLaMA
  TCP run fell from 20.41 s (converter per version) to 9.97 s (shared process)
  to 4.95 s (direct GGUF writer). GGUF write time was 17 ms from aggregation
  start; adapter versions matched the reference byte for byte and loaded in
  llama.cpp.
- The TinyStories GPT-Neo cold-start work deferred version-0 validation and
  reduced median time to first commit (TCP 24.2→23.1 s, Flower trace
  61.8→51.1 s) with matched accepted updates and checkpoint arrays. Warm-job
  latency and final validation time increased; this is a trade-off rather than
  a universal optimization.
- The TinyStories demo performance work added supervised-token vocabulary
  projection, bounded evaluation batches, client model reuse with a fresh
  optimizer, background diagnostics, and dense-when-full-core fallback. Recorded
  x86-64 measurements: rank-2 warm job median 1.02→0.46 s, full holdout
  evaluation 359→207 s, two-client TCP run 55.5→37.8 s.

### 11.7 What the results do and do not establish

The results establish that the toolkit can train adapters across heterogeneous
simulated and real TCP/Flower clients, preserve versioned updates under
concurrency, and improve held-out metrics on two public tasks. They do not
establish that one aggregation method is universally best, that influence
metrics imply privacy, or that any specific device-class timing generalises to
other hardware. The fixture and tiny models are deliberately cheap and should
be used for correctness and plumbing claims, not for state-of-the-art language
model claims.

## 12. Testing, CI, and packaging

### 12.1 Test suite

The `unittest` suite in [`tests/`](tests) covers:

- factor stacking, projection, compact/dense equivalence, clipping and discount
  bounds, and effective-distance invariance;
- FedIT, FFA, FLoRA, FlexLoRA, padded averaging, and aggregation study conditions;
- heterogeneous profiles, outage schedules, stale/late replies, missing
  clients, single-client omission, and influence/Gini calculations;
- TCP framing, truncated requests, malformed/expired/duplicate uploads,
  sessions, dynamic join/leave, dataset download, and reconnect;
- Flower records, live scheduling, `auto` selection, and dashboard-to-Flower
  settings;
- Dolly split validity, tokenization/masking, checkpoint load/save, model
  inference and TinyStories projection parity;
- GPT-Neo, NF4, LLaMA GQA/untied-head, and GGUF publication;
- dashboard state, ports, TCP launch, client web controls, inference catalog,
  chat validation, and checkpoint discovery;
- study resumption, report validation, and message-filter behavior.

The feature-freeze record reports the full offline regression suite passing
with optional NF4 dependencies and a prepared LLaMA bundle. Run locally with:

```sh
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m unittest discover -s tests -v
```

### 12.2 CI workflows

- **`stability.yml`**: Ubuntu 24.04, Python 3.13, pinned CPU requirements,
  editable package install, `pip check`, the full unittest suite, and a
  three-client TCP fixture run that asserts three uploads and a final commit.
- **`client-binary.yml`**: matrix build for Linux x86-64, Linux ARM64, Windows
  x86-64, and macOS ARM64 using PyInstaller. It installs CPU PyTorch, packaging
  dependencies, builds the client spec, runs a TinyStories-smoke training job,
  and uploads the archive. Runs on version tags or manually.

The binary spec bundles torch/transformers/peft metadata, the client UI assets,
and lazy Transformers model imports. It intentionally excludes bitsandbytes.

### 12.3 Packaging and cross-architecture builds

- The client executable entry point is `scripts/client_binary/entry.py`, using
  `freeze_support()` and the same TCP client CLI.
- `client.spec` includes hidden imports for GPT-Neo/Bloom and GPT-2
  tokenizer classes, plus the client HTML/CSS/JS.
- `scripts/client_binary/smoke.py` copies the binary outside the checkout, starts
  a server, runs the packaged client, and verifies an upload, commit, token
  counts, and (for LLaMA) version-1 NPZ/GGUF publication.
- For Linux ARM64, `build_arm64.sh` combines a checksum-pinned standalone
  CPython 3.13.18, PEX for wheel resolution, and Science for a single-file
  runtime. Profiles are `full` and `stories-llama`.
- The Android path uses the source client in Termux. A native Bionic-compatible
  Tokenizers build and a physical-phone run remain open; earlier ARM64 builds
  were verified under QEMU. The server remains on a host on the same LAN.

### 12.4 Dependency pins and environment reproducibility

The project package pins `flwr[simulation]==1.43.0`; the pinned CPU environment
adds exact versions for PyTorch 2.15.0+cpu, NumPy 2.5.5, Transformers 4.57.6,
PEFT 0.22.0, Tokenizers 0.22.2, Ray 2.55.1, and others. Optional extras use
version ranges. The LLaMA client requirements file pins
`llama-cpp-python==0.3.19` and adds tokenizer/GGUF packages. See
[`scripts/requirements-cpu-linux-py313.txt`](scripts/requirements-cpu-linux-py313.txt)
and [`scripts/client_binary/runtime-requirements.txt`](scripts/client_binary/runtime-requirements.txt).

Prepared Dolly/model caches and generated reports are kept under `outputs/`,
which is gitignored. The repository's verification record references those
artifacts, but they are generated evidence rather than source.

## 13. Configuration reference

### 13.1 Flower run configuration

The `[tool.flwr.app]` components are:

```toml
serverapp = "fedlora.distributed.flower_server:app"
clientapp = "fedlora.distributed.flower_client:app"
```

Default run fields (from [`scripts/pyproject.toml`](scripts/pyproject.toml)):

| Key | Default | Notes |
| --- | --- | --- |
| `model` | `fixture` | `fixture`, `gpt-neo`, `tinystories`, `tinystories-2k`, `stories-llama` via server options |
| `tinystories-demo` | `false` | Use the TinyStories demo trainer path |
| `llama-source`, `llama-bundle`, `llama-adapters`, `llama-cpp` | empty | LLaMA export/training paths |
| `method` | `compact` | Registry name or Flower `auto` |
| `outages` | `correlated` | `none`, `random`, `bursty`, `correlated`; used in trace mode |
| `dropout-rate` | `0.3` | Fraction of upload slots lost in trace mode |
| `ticks` | `8` | Per-device attempts in Flower scheduling |
| `seed` | `17` | Training and trace seed |
| `example-cap` | `25` | Buffered-method base-weight cap; 0 disables |
| `clip-norm` | `1.0` | Buffered-method norm bound; 0 disables |
| `staleness-power` | `1.0` | Buffered-method age exponent; 0 makes age neutral |
| `dataset-dir` | empty | Prepared Dolly split directory |
| `max-length` | `128` | Sequence length (model-dependent limits) |
| `eval-max-examples` | `64` | Examples per split; 0 means all |
| `learning-rate` | `0.005` | Local optimizer learning rate |
| `precision-profile` | `fp32` | `fp32`, `fp16`, `mixed` |
| `transport-mode` | `trace` | `trace` or `live` |
| `buffer-size` | `3` | Replies needed for a buffered commit |
| `max-staleness` | `2` | Maximum accepted age in adapter versions |
| `live-reply-timeout` | `120.0` | Flower live reply timeout seconds |
| `live-buffer-wait` | `1.0` | Flower live commit wait seconds |
| `live-reply-delay` | `0.0` | Seconds per profile delay tick |
| `buffer-wait-ticks` | `1` | Trace buffer wait in logical ticks |
| `measure` | `false` | Record influence, timing, and download bytes |
| `telemetry-path` | empty | JSONL event sink |
| `checkpoint-path` | empty | Final NPZ path |
| `device-ranks`, `device-steps`, `device-delays` | empty | Five comma-separated overrides in Flower |

Flower startup validates model/dataset compatibility, method/transport
compatibility, fixed ranks, and node counts for prepared splits. Live mode
rejects round-based methods; seeded outages are a trace-mode concept and are
not simulated in live mode. `stories-llama` requires the three
source/bundle/adapter paths and FP32. The LLaMA server verifies the source-weight
fingerprint against the prepared bundle when it opens the publisher.

### 13.2 TCP server defaults and bounds

The lower-level server CLI defaults include:

| Option | Default |
| --- | --- |
| `--listen` | `127.0.0.1` |
| `--port` | `5100` |
| `--min-clients`, `--max-clients` | `2`, `128` |
| `--join-timeout`, `--join-window`, `--shutdown-grace` | `60`, `2`, `2` seconds |
| `--reply-timeout` | `120` seconds |
| `--model` | `fixture` |
| `--method` | `compact` |
| `--ticks` | `4` |
| `--seed` | `17` |
| `--max-length` | `96` |
| `--eval-max-examples` | `24` |
| `--learning-rate` | `0.005` |
| `--buffer-size` | `3` |
| `--buffer-wait` | `0.75` seconds |
| `--max-staleness` | `2` |
| `--example-cap` | `25` |
| `--clip-norm` | `1` |
| `--staleness-power` | `1` |

`--dynamic` enables continuous clients; `--events` appends JSONL; `--checkpoint`
saves text checkpoints; `--llama-*` controls artifacts; `--dataset-dir` enables
server shard serving. Data models require a client local shard or server
dataset. LLaMA paths require `--model stories-llama`, and LLaMA/fixture clients
are FP32 only. The dashboard-controlled server binds `0.0.0.0` and is dynamic.

TCP client defaults include host `127.0.0.1`, port `5100`, ID equal to the host
name, rank 8, 4 steps, 20 examples, FP32, no reply delay/dropout, poll interval
0.15 s, reconnect timeout 30 s, and optional `--web-ui` on 8766. IDs are 1–64
characters from letters/digits/dots/hyphens/underscores. A client can supply a
local `--train-file`, or (for a data model) omit it and request a server shard;
synthetic models use `--examples` when no file is given. A client can persist a
session with `--session-file`. LLaMA requires a bundle and local shard and
verifies the server's base fingerprint.

### 13.3 Dashboard run defaults and bounds

The console's validated defaults (from `dashboard.py`) differ from the raw
Flower defaults:

| Field group | Defaults and bounds |
| --- | --- |
| Model/method/mode | model `stories-llama`, method `compact`, transport `trace`, outages `correlated`, precision `fp32`; method list includes `auto`; model menus add fixture, GPT-Neo, TinyStories 2K, and TinyStories GPT-Neo |
| Numeric limits | ticks 1–100, seed 0–2³²−1, max-length 16–2048 (LLaMA ≤256), eval examples 0–100,000, example cap 0–1,000,000, buffer 1–5, buffer-wait-ticks 0–100, max-staleness 0–100, workers 1–5 |
| Rates/weights | dropout 0–1, clip 0–1,000,000, staleness power 0–20, learning rate 1e−8–1, live reply timeout 0.1–3600, live buffer wait 0–300, live reply delay 0–300 |
| Default run | ticks 4, seed 17, example cap 3,000, clip 0.5, staleness power 1, sequence 128, eval budget 24, learning rate 0.005, buffer size 3, buffer wait ticks 1, max staleness 2, live timeout 120, live wait 1 |
| Devices | ranks `[16, 8, 8, 4, 2]`, steps `[8, 4, 4, 2, 1]`, delays `[0, 0, 1, 1, 2]`; exactly five values; fixed-rank methods force rank 8 |
| Measurements | `measure` defaults `true` in the dashboard |

Live mode requires Auto/Compact/Dense and no seeded outages. All
Dolly-backed models (TinyStories, TinyStories 2K, and LLaMA) require a prepared
Dolly split. Prepared splits, validation files, LLaMA bundle/source paths, and
dataset directories are auto-detected when possible. Model-specific precision
restrictions apply (LLaMA/fixture FP32). TinyStories LLaMA max length is capped
at 256 in the console.

### 13.4 TCP console server defaults

The dashboard's TCP view defaults to the LLaMA 15M model, method compact, port
0 (ephemeral) unless prefilled by `fedlora.server --port`, 2 ticks, seed 17,
buffer size 3, buffer wait 0.75 s, reply timeout 120 s, length 64, eval budget
24, and learning rate 0.005. It launches up to 16 local clients, defaulting to
three with ranks 4, 8, and 16. Client fields include rank, steps (1–64),
examples (up to 1,000,000), precision, reply delay, dropout rate, and training
file. Its server option validation resolves
and checks local paths and server-dataset directories before launch.

### 13.5 MASSIVE settings

Defaults: 6 rounds (allowed 1–20), 3 clients (allowed 3–5), seed 17, method
`compact` (or `dense`/`fedit`), and dropout 0 (allowed 0–1). The `fedit` path
uses fixed ranks, while compact/dense accept heterogeneous ranks. The data cache
is `outputs/massive-cache` by default.

## 14. Security, privacy, limitations, and open work

### 14.1 Privacy and security boundaries

Privacy in this project means that the prototype does not centrally collect raw
training rows. It does not mean that sharing an adapter is safe. A trained
adapter can encode information about its training distribution, and gradient
or update inversion is an active research area. The project does not implement
differential privacy, secure aggregation, encryption, attestation, or
membership-inference defenses. The server also receives example counts,
precision, rank, step counts, timing, and influence-related metadata.

Operational controls are limited to:

- local-first HTTP UIs and explicit remote binds;
- optional shared TCP token and per-device session ownership;
- strict packet/shape/schema/range validation;
- finite-value checks and shared-basis digest checks;
- path validation and explicit dataset leases;
- local cache selection that does not override explicit environment settings;
- no raw-data upload during standard federated training (the optional
  server-shard service is intentionally a distribution path).

These controls improve robustness and usability; they are not a security
boundary for adversarial deployments.

### 14.2 Known limitations

- **Freeze scope:** no new features during the freeze; open research and device
  validation are tracked in TASKS.
- **Model scale:** main language models are under five million parameters
  (except the 15M LLaMA workload); conclusions about larger models are not
  established.
- **Aggregation benchmark:** the completed matrix is the fixture matrix; a
  full-holdout language-model benchmark across every method/condition remains
  open. Fixture rankings must not be presented as LM-quality claims.
- **Scheduling study:** full matched synchronous-versus-buffered comparisons
  with identical workloads are still listed as open work.
- **Dropout coverage:** the short sweep uses small validation budgets; complete
  holdouts and additional seeds are a planned extension.
- **Android:** native Termux depends on a compatible Tokenizers build and a
  physical-arm device verification; QEMU evidence is not native-device proof.
- **Hosted release:** the PyInstaller GitHub matrix is configured, but hosted
  builds require a configured Git remote and a workflow run; local Linux
  verification is the primary evidence.
- **Precision:** FP16/NF4 are implemented for the PEFT path and are not a
  universal accelerator; on the recorded CPU they were slower. LLaMA and
  fixture are FP32 only.
- **Security:** no TLS, differential privacy, secure aggregation, or robust
  poisoning defenses. Public-LAN use is operator-managed.
- **Conversational quality:** chat is a supplementary interface; evaluation
  claims rely on held-out loss/perplexity or classification accuracy.
- **Environment:** Python 3.14 is outside the declared support range and the
  editable package refuses it; Termux may provide a newer Python. Some
  platform-specific build paths are validated only as recorded.
- **Feature compatibility:** live mode is intentionally limited to buffered
  methods; fixed-rank methods cannot run mixed-rank rosters; models have
  different sequence limits and precision support.

### 14.3 Open work (from TASKS.md)

| Task | Status / next evidence |
| --- | --- |
| `FREEZE-01` | Feature freeze; track bug fixes, usability, docs, and release checks |
| `CLIENT-01` | Footprint and larger-model scaling still open |
| `DEVICE-01` | Native Termux/ARM64 phone run, Tokenizers build, and device metrics pending |
| `RELEASE-01` | Hosted desktop builds and an ARM64 APK require prerequisites |
| `FED-01` | Matched synchronous-versus-buffered scheduling comparison remains open |
| `EVAL-01` | Full-holdout dropout sweep under a chosen runtime budget |
| `EVAL-02` | Full-holdout language-model aggregation benchmark remains open |

See [TASKS.md](TASKS.md) for completion criteria and [STATE.md](STATE.md) for
the verified evidence trail.

## 15. Glossary and source map

### 15.1 Glossary

| Term | Definition |
| --- | --- |
| Adapter | Mapping of layer names to LoRA factor pairs |
| Age | Current global version minus a reply's dispatch version |
| Attempt / tick | A client's local job index |
| Buffered method | A versioned aggregation method that accepts replies asynchronously |
| Commit | Publishing a new global adapter version |
| Compact SVD | SVD after QR reduction of stacked LoRA factors |
| Dense SVD | SVD on a materialised effective update |
| Delta | Trained effective adapter minus the dispatched effective adapter |
| Dolly | The public instruction-response dataset used for LM experiments |
| Dropout | A mode that omits an upload; in trace mode it is seeded |
| FFA-LoRA | Freeze shared A and train/aggregate B |
| FedIT | Weighted averaging of A and B factors |
| FLoRA | Stacked accumulated effective updates with local reset |
| FlexLoRA | Weighted effective-update average followed by SVD |
| Frozen weights | Base parameters not updated by clients |
| Gini | Concentration measure over cumulative influence values |
| Holdout | Validation data excluded from a client's training |
| Influence | Frobenius change in the published adapter when a client is omitted |
| LLaMA in this repo | The 15M Xenova TinyStories checkpoint trained with NumPy |
| LoRA | Low-rank adaptation of frozen weights |
| MASSIVE | Amazon's multilingual intent dataset; this project uses US English |
| Control | A matched run that omits or varies one mechanism to isolate its effect |
| NPZ | NumPy archive used for checkpoints and base arrays |
| PEFT | Parameter-efficient fine-tuning library used for Torch training |
| Rank | Number of factor rows/columns; in a stacked representation, the total stacked rank |
| Round | Synchronous collection of jobs before the next dispatch |
| Staleness | Age of a reply; optionally discounted by buffered methods |
| Supervised tokens | Label tokens included in loss (responses, not prompts) |
| Static roster | A server/client arrangement with a fixed client set and configured end state |
| Trace mode | Deterministic, seeded scheduling; delays/drops are logical |
| Dynamic mode | TCP server that keeps accepting clients and runs until stopped |
| Version | Global adapter commit index; version 0 is initial |
| Warm start | Dispatch of current adapter factors to a client |
| Worst-client perplexity | Maximum held-out perplexity among client splits |

### 15.2 Where to read further

- [README.md](README.md): user-facing quick start and platform setup.
- [STATE.md](STATE.md): current handoff, run recipes, verified results, and
  detailed research record.
- [TASKS.md](TASKS.md): planned work, dependencies, and completion criteria.
- [AGENTS.md](AGENTS.md): contributor rules, code boundaries, and fix/verify
  workflow.
- [`scripts/pyproject.toml`](scripts/pyproject.toml): package metadata, extras,
  Flower components, and default run config.
- [`scripts/client_binary/`](scripts/client_binary): packaging scripts and
  smoke checks.
- [`.github/workflows/`](.github/workflows): CI definitions.
- `outputs/`: generated evidence referenced by STATE and TASKS; it is ignored by
  Git and intended for local verification.

The source modules linked throughout this document are the authoritative
implementation. Where this overview and a code default disagree, follow the
code and the run's recorded `study.json`/`run.toml`; the project records settings
precisely so experiments can be reproduced rather than inferred from prose.

---

*This reference was written for the feature-freeze snapshot. It aims to describe
the system as implemented, including its limits and unresolved work; it does not
authorize new feature work during the freeze.*
