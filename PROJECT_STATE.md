# Project handoff

State verified on 12 December 2026 at implementation revision `9a0bdba`. Use [TASKS.md](TASKS.md) to choose follow-up work.

## System map

| Area | Where to start |
| --- | --- |
| Distributed training | [`distributed/`](scripts/fedlora/distributed/) contains independent TCP server and client commands, the Flower apps, and local job preparation. [`live.py`](scripts/fedlora/live.py) schedules buffered live updates and [`simulation.py`](scripts/fedlora/simulation.py) handles seeded traces and versioned commits. |
| Aggregation | [`aggregation/`](scripts/fedlora/aggregation/) contains the registry and per-method implementations. The buffered server supports clipping, example caps, staleness discounts, and exact client influence diagnostics. |
| Demos | [`demos/`](scripts/fedlora/demos/) contains full TinyStories, MASSIVE intent classification, the synthetic incident classifier, and launchers. The NumPy fixture and synthetic GPT-Neo support fast local checks. |
| Browser and inference | [`dashboard.py`](scripts/fedlora/dashboard.py) controls training. [`inference/`](scripts/fedlora/inference/) contains the separate checkpoint loading, inference, and Chat tools. |
| Release | [`scripts/client_binary/`](scripts/client_binary/) contains native CPU packaging, ARM64 cross-build, and [Android setup](scripts/client_binary/ANDROID.md). [GitHub Actions workflows](.github/workflows/) configure the regression and binary jobs. |

The pinned Flower submodule is `4f9be0f` and the package uses Flower 1.43.0. The project README is the command reference. The [full project record](PROJECT_DETAILS.md) contains datasets, study protocols, and numerical results through the earlier reporting milestone.

## Verified state

- **Regression suite.** All 55 tests passed in the local environment with optional NF4 dependencies installed. The five-client TinyStories Flower dashboard run emitted per-version influence and validation events and saved its final adapter.
- **TinyStories demo performance.** The demo uses supervised-token vocabulary projection, bounded length-aware evaluation batches, and client model reuse with a fresh optimizer per job. Optional diagnostics run off the publish path, and compact aggregation uses dense SVD when the reduced core reaches the layer size. On the measured x86-64 CPU, rank-2 warm job median went from 1.02 s to 0.46 s, full holdout evaluation from 359 s to 207 s, and the two-client TCP run from 55.5 s to 37.8 s. Both TCP runs accepted all six updates. [Baseline](outputs/performance-profile/PERFORMANCE_PLAN.md), [Stage comparison](outputs/tinystories-performance/stage-comparison.json), [Optimized TCP trace](outputs/tinystories-performance/tcp-timeline.json)
- **TinyStories cold start.** TCP and Flower demos dispatch version 0 as soon as its adapter is ready and evaluate it during finalization. On the x86-64 CPU, median time to first commit went from 24.2 s to 23.1 s for TCP and from 61.8 s to 51.1 s for Flower trace. Server peak RSS went from 557 to 558 MiB and 798 to 806 MiB, respectively. The paired runs had identical sampled validation metrics, accepted updates, and checkpoint arrays. Warm latency and time to final validation were higher in these runs. A separate Flower live run committed all 15 replies and saved version 5. [Cold-start benchmark](outputs/cold-start/README.md)
- **Research results.** In the matched FP32 Dolly study, fixed-rank FedIT had the lowest final perplexity among federated methods. Under wide ranks, compact SVD's global perplexity rose 2.7% against its flat-rank run, compared with 53.9% for padded factor averaging. In the three-seed MASSIVE comparison, accuracy rose from 64.35% to 68.24% and the shared adapter beat local-only models on unseen intents in all nine device–seed comparisons. [Dolly results](outputs/matched-fp32/results.md), [MASSIVE results](PROJECT_DETAILS.md#bert-tiny-on-amazon-massive)
- **Device deployment.** Local Linux x86-64 and ARM64 release archives were retained from earlier builds. The ARM64 archive completed fixture and TinyStories jobs in emulated Debian 13 and dates from before the TinyStories optimization. Physical phone verification and a fresh optimized release are pending. [Packaging guide](scripts/client_binary/README.md)
- **Generated evidence.** The last cleanup reduced `outputs/` from about 7.0 GiB to 723 MiB and retained model and data caches, reports, checkpoints, and release tarballs. `outputs/` is Git-ignored. In another checkout, regenerate the needed data or results using the README.
