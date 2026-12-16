# Federated LoRA — Judge Demo Playbook

A rehearsed, low-risk demo for a hackathon, research review, or investor-style
judging panel. The goal is to make three points before Q&A:

1. The problem is real: data is isolated, devices differ, and updates are
   unreliable.
2. The system works end to end, not just as a simulator.
3. The results are measured and the boundaries are honest.

The demo is built around one live network segment and two fast pre-run
segments, so the judges do not spend the slot watching model startup.

**Verified snapshot:** 16 December 2026. On the machine used for this rehearsal,
the LAN address was `10.67.208.83`; substitute your current address.

## 1. The opening (about 45 seconds)

> "Organizations increasingly have useful training data on phones, laptops, and
> edge machines that cannot pool their records. Federated learning lets those
> devices train together, but the usual assumption is that every client returns
> a compatible update at the same time. LoRA makes the update small, but it also
> makes that assumption harder: two clients can train different ranks, their
> factor matrices need not share a basis, and a late update has already been
> overtaken. We built a federated LoRA system that handles those conditions,
> runs over Flower and plain TCP, and measures not just accuracy but upload
> cost, aggregation cost, and who influenced the model. We will show it on
> TinyStories and Amazon MASSIVE."

Then show the workflow, not a feature list.

## 2. What to highlight

Lead with these, in this order:

| Feature | Why judges should care | Where to show it |
| --- | --- | --- |
| Heterogeneous LoRA aggregation | Clients can use ranks 2/4/8/16; FedIT-style averaging is not valid for different shapes | Fixture run settings; rank-spread result |
| Versioned buffered updates | Late/out-of-date replies are down-weighted, not silently overwritten or automatically discarded | **Inspect merge** after the pre-run |
| Live network membership | A device can join the same listener while training is already running | **TCP server** live segment |
| Shared core across transports | Flower simulation and independent TCP clients use the same scheduling and aggregation layer | Left rail: Flower views and **TCP server** |
| Measurement beyond accuracy | Worst-client holdout, upload bytes, merge time, leave-one-out influence, and Gini coefficient | Aggregation card, **Inspect merge** |
| Real workloads | One task interface supports language generation (TinyStories/LLaMA) and intent classification (MASSIVE/BERT-Tiny) | MASSIVE view; LLaMA artifact |
| Reproducibility and release work | Pinned environment, offline cache, 79 regression cases, manifests, deterministic seeds, packaging | Mention in close; evidence in repo |

### Three proof points

Use these when the judging rubric rewards evidence:

- **Rank heterogeneity is a real failure mode for factor-space averaging.** On the matched Dolly-15k study
  (TinyStories 2K, three seeds, full holdouts), moving from flat ranks to wide
  ranks raised global perplexity by **53.9% ± 6.9%** with FedIT-padded factor
  averaging, versus **2.7% ± 2.8%** with compact SVD. The rank-spread chart is
  at [`outputs/matched-fp32/rank-spread.png`](outputs/matched-fp32/rank-spread.png).
- **The global model transfers knowledge.** In the completed three-seed MASSIVE
  study, overall test accuracy rose from **64.35% to 68.24%**. On intents absent
  from a device's own training shard, the shared adapter averaged **68.22%**
  against **46.74%** for local-only controls across nine device-seed pairs, and
  won all nine. These are the six-round, three-seed published results.
- **The engineering is reproducible.** The checked-in design separates adapter
  algebra, scheduling, aggregation, transport, and task code; the offline
  regression suite and TCP/Flower runs were verified. This is a toolkit, not a
  one-off demo script.

### Do not overclaim

- Do **not** say "the data never leaves the device" without "by default." The
  server can optionally lease a preconfigured shard, and adapters themselves can
  carry information.
- Do **not** call the fixture or chat results evidence of language-model
  quality. The fixture isolates the aggregation mechanics; the Dolly and
  MASSIVE holdouts are the quality evidence.
- Do **not** present this as secure/private federated learning. There is no
  TLS, differential privacy, secure aggregation, or Byzantine robustness.
  Say: "data locality by default; security hardening and privacy guarantees are
  future work."
- Do **not** claim one aggregation method is universally best. FedIT performed
  best at equal rank; SVD methods tolerate rank spread and versioned updates.
  The comparison is part of the contribution.
- Keep the chat interface qualitative; do not use its output as a benchmark.

The most useful framing is: **"A late update is neither blindly trusted nor
blindly discarded."**

## 3. Start the dashboard and pre-run the heavy parts

Run these commands from the repository root, **at least 5–10 minutes before**
the slot:

```sh
cd /path/to/federated-lora
source .venv/bin/activate
export PATH="$PWD/.venv/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m fedlora.server --port 5100 --dashboard-port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The wrapper opens the
**TCP server** view with port 5100 prefilled. Keep this dashboard process open;
the pre-runs are stored in its memory.

### 3.1 Pre-run the five-client Flower fixture (about 40 s)

1. Click **TinyStories LLaMA** in the left rail.
2. Click **Run settings**.
3. Click the **Fixture smoke test** preset.
4. Set **Training ticks** to **5**. Confirm:
   - **Model**: Linear LoRA fixture
   - **Aggregation**: Compact SVD
   - **Execution mode**: Seeded trace
   - **Outage pattern**: Capability-correlated
   - **Dropout rate (%):** 30
   - **Seed**: 17
   - Device profiles remain the defaults (ranks 16/8/8/4/2, steps
     8/4/4/2/1, delays 0/0/1/1/2)
5. Click **Start run**. The page returns to the overview.
6. Wait for **Run status: Complete**. The rehearsed result is initial validation
   MSE `0.1394` and final MSE `0.0669`, with **five adapter versions**.

Why five ticks? With the default six ticks the final merge happened to accept
only one late client. Five ticks produced a final merge with two stale clients,
which is a better illustration of the weighting policy.

Leave this completed run on the overview. Do not start another Flower run while
judges are watching.

### 3.2 Optional: pre-run the MASSIVE dashboard

If you have 10+ minutes, this gives you an interpretable real-model segment.
It takes about **107 s** on the recorded CPU:

1. Click **Massive** in the left rail.
2. Set **Rounds** to **1** (the published study used six rounds and three seeds;
   one round is a demo-budget choice).
3. Keep **Devices** at 3, **Aggregation** at Compact SVD, **Seed** 17,
   **Dropout (%)** 0.
4. Click **Run demo** and wait for completion.
5. On the result view, confirm baseline vs shared accuracy, then switch
   **Evaluate on** to **Unseen labels** and open **Knowledge transfer**.
6. For the prediction demo, click the **Music** example
   ("Play something by Miles Davis.") and **Compare predictions**. In the
   recorded one-round run, the correct `play_music` probability rose from
   `0.362` to `0.412`.

If you would rather not spend the pre-run time, keep the precomputed results at
[`outputs/verification/20261216-dashboard-massive/runs/massive/20261216-135559-ba8c12/results.json`](outputs/verification/20261216-dashboard-massive/runs/massive/20261216-135559-ba8c12/results.json)
and use the evidence segment instead. Do **not** launch MASSIVE live.

### 3.3 Prepare the live LAN client

Find the server's LAN address:

```sh
# on the server host
SERVER_IP=$(hostname -I | awk '{print $1}')
echo "$SERVER_IP"
```

On the recorded machine this was `10.67.208.83`. Have a second terminal (or a
second device) ready. The live command will be:

```sh
cd /path/to/federated-lora
source .venv/bin/activate
SERVER_IP=10.67.208.83   # replace with the server's current address
PYTHONPATH=scripts python -m fedlora.distributed.client \
  --host "$SERVER_IP" --port 5100 --id judge-device --rank 2 --steps 2 \
  --examples 30
```

For the live segment, switch to **TCP server**, select **Linear LoRA fixture**,
confirm **port 5100** and **Jobs per client** 2, and click **Start server**.
Wait for the local clients to appear, then run the command above in the second
terminal. Stop the server after the remote client has uploaded.

If you are demonstrating from a **different physical device**, use the same
command there with `SERVER_IP` set to the server's address, a checkout/venv for
the client, and TCP 5100 allowed through the server firewall. A phone/Termux client needs the Termux setup path in
[STATE.md](STATE.md#run-the-arm64-client-on-android-with-termux).

### 3.4 Final pre-flight

- [ ] Browser zoom is around 90%; no notifications will interrupt the screen.
- [ ] The overview is showing the completed fixture run.
- [ ] The MASSIVE run is completed, if you plan to use it.
- [ ] Port 5100 is free; no previous TCP server is still running.
- [ ] The LAN address is current, and the remote client command is ready.
- [ ] Prepared chart tabs are open:
  [`rank-spread.png`](outputs/matched-fp32/rank-spread.png) and
  [`overall-ranking.png`](outputs/aggregation-benchmark/overall-ranking.png).
- [ ] A screen recording or the saved verification artifacts are available if
  the machine or network fails.
- [ ] `outputs/` exists with the prepared caches and evidence. The demo can run
  offline with those caches.
- [ ] For the live segment, the **TCP server** view has **Linear LoRA fixture**
  selected, **port 5100**, and **Jobs per client** set to **2**.

## 4. Eight-minute run of show

The timings leave room to talk. The two pre-run segments are shown, not
executed, in the slot. Only the TCP roster is started live.

| Time | Screen | Do / show | Say |
| --- | --- | --- | --- |
| 0:00–0:45 | Optional title slide or dashboard | Stand still; no clicking | The opening in Section 1 |
| 0:45–2:15 | **TinyStories LLaMA** overview (pre-run) | Point to validation curve, client progress, device table; click **Inspect merge** | "Five heterogeneous devices with mixed ranks and local budgets, reply delays, and 30% correlated loss. Five ticks produced five versions and MSE 0.139 to 0.067. This final merge accepts two age-1 replies. Base weights 0.7 and 0.3; the staleness factor is 0.5, so effective weights are 0.35 and 0.15. That is the core difference from averaging stale models." |
| 2:15–4:00 | **TCP server** | Select fixture, start the server, wait for local uploads; run the LAN client in the second terminal; wait for its upload; click **Stop server** | "Same aggregation core, plain TCP. The roster is dynamic: this rank-2 device joins after training has started, on all interfaces. No preconfigured total. I can click Add simulated client too, but this one came over the LAN." |
| 4:00–5:25 | **Massive** (pre-run) | Show phases, baseline vs shared, **Knowledge transfer → Unseen labels**, then **Compare predictions** with the Music example | "Same scheduler and adapter layer, a different task: BERT-Tiny, public MASSIVE, devices restricted to different domains. The shared adapter improves held-out accuracy and transfers to intents a device never trained on. The full six-round, three-seed study is 64.35 to 68.24 overall and 68.22 vs 46.74 on unseen labels." |
| 5:25–6:30 | Chart tab / terminal | Show rank-spread chart; optionally show LLaMA artifact manifest and GGUF files | "This is why the aggregation choice matters: padding rank slots degrades sharply; compact SVD barely moves. We also train a 15M LLaMA with frozen NumPy weights and publish direct NPZ/GGUF adapters; this is the tested artifact." |
| 6:30–7:30 | Close | No new clicks | "It works end to end, it measures quality, cost and influence, and it keeps the data-local boundary explicit. The next steps are secure aggregation, larger models, and native Android. Happy to go deeper on any method." |
| 7:30–8:00 | Q&A | — | Use Section 6 |

**Optional closing number:** the MASSIVE three-seed result is the strongest
public-data evidence. The Dolly rank-spread chart is the strongest technical
result. Do not recite both tables; pick the one that matches the audience.

If the judges ask about the six-tick vs five-tick difference: the six-tick
preset also works (final version 5, MSE `0.0673`), but five gives a more
informative final merge for inspection. This choice affects the demo
configuration, not the research results.

## 5. Four-minute cut

For a strict four-minute slot:

| Time | Segment |
| --- | --- |
| 0:00–0:30 | Opening pitch |
| 0:30–1:30 | Pre-run overview; **Inspect merge** with two stale clients |
| 1:30–2:45 | Live TCP server + remote LAN client + Stop |
| 2:45–3:30 | One proof point (rank-spread chart) and the data-locality boundary |
| 3:30–4:00 | Close: next steps |

Skip MASSIVE. Keep the TCP live segment because it is the strongest evidence
that the same core works outside the simulator.

## 6. Judge Q&A

**"How is this different from FedAvg or FedIT?"**
FedAvg assumes compatible, synchronized updates. This work targets LoRA factor
aggregation: factorisations are non-unique, ranks differ, and a late reply may
be based on an older global model. We implement FedIT as a baseline and add
rank-aware and versioned methods, plus influence and cost measurement.

**"Why average the effective update instead of A and B?"**
The effective change is `B @ A`. Averaging factors is not averaging updates,
and it requires matching shapes. For heterogeneous ranks we reconstruct the
effective update, truncate in effective space, or share A. The rank-spread
experiment isolates exactly this effect.

**"Which method should we use?"**
There is no universal winner in our measurements. FedIT was strongest at equal
rank; FlexLoRA performed well across ranks; compact SVD adds buffered stale
safety and reduces server SVD work when the stacked rank is small; FFA-LoRA
minimizes upload bytes. The point is to make the trade-off measurable.

**"What is actually new?"**
The contribution is the working composition: a transport-independent
versioned scheduler, heterogeneous LoRA aggregation methods, a shared backend
interface, local network clients, and measurements of quality, upload volume,
aggregation time, and influence across real language and classification
workloads. Many individual methods are published baselines; the system and
evidence are the contribution.

**"Is the data private?"**
To be precise: no raw record is sent by the default training path; clients send
adapter factors and job metadata. That is a locality property, not
a privacy proof. We explicitly list the missing layers: no TLS, no differential
privacy, no secure aggregation, and no defense against a participant that
submits a plausible poisoned adapter.

**"Does it work on phones?"**
The source client supports Termux, and a Linux ARM64 build was verified in
emulation. Native physical-phone verification is still open. That is why we do
not claim a production Android release yet.

**"How fast is it?"**
The demo runs on CPU with small models. The LLaMA profile trains Q/V LoRA with
NumPy and no PyTorch on the client. The server publishes NPZ and GGUF directly.
Recorded LLaMA loopback runs had a median launch-to-first-acknowledged-upload of
2.46 s and a two-step job of 0.514 s; these are hardware-specific measurements,
not a general promise.

**"Why not just centrally fine-tune?"**
The premise is that centralising the records is unavailable or undesirable.
The system's value is local optimisation and controlled update exchange, while
making the cost of heterogeneity and unreliability visible.

**"What happens when a client is slow?"**
The server tracks each job against a dispatch version and an expiry. A reply
older than `max_staleness` is rejected; a younger reply can be accepted as a
delta with `(1 + age)^(-power)` discount. Duplicate or expired tickets are
ignored. The buffered methods only accept valid factor updates and refactor the
result to the server rank.

**"What is Auto?"**
A transparent Flower selector. In trace mode it chooses FedIT when every
client has rank 8 and FlexLoRA otherwise. In live mode it uses compact SVD and
routes each layer to dense or compact based on a measured-size heuristic. It is
not a learned policy. The event stream records the reason.

**"Is the adapter communication safe from malformed inputs?"**
The TCP path validates framing, dimensions, shapes, finite values, and session
or ticket ownership. The shared-`A` basis has a digest check. That protects
runtime integrity, not model quality against an adversarial client.

**"How do you measure influence?"**
Re-run the commit without one client's reply, aggregate the remaining replies
with the same weights and truncation, and take the Frobenius distance between
the two published effective adapters. We report per-commit and cumulative
scores plus a Gini coefficient; it is a diagnostic, not a causal measure of
data value.

**"Can I add another model or task?"**
Yes. A task supplies a `Backend` with an initial-adapter factory, local
training, and evaluation. The scheduler, versioning, aggregation, and transports
stay unchanged. The repository already uses this contract for a linear fixture,
GPT-Neo/TinyStories, LLaMA, and BERT-Tiny classification.

**"How many clients can it handle?"**
Flower simulations and the studies deliberately use small rosters so the split
and statistics stay interpretable. The TCP server has a configurable maximum
(default 128) and the dashboard can launch up to 16 local simulated clients.
Large-scale performance testing is future work.

**"What is not solved yet?"**
Privacy/security guarantees, much larger models, and native Android. The system
is a research prototype; we try to make the remaining work explicit rather than
hide it.

**"What is the evidence?"**
Holdout metrics, not training curves: global and per-client perplexity/loss,
worst-client perplexity, classification accuracy/loss, upload bytes, merge
time, and leave-one-out influence/Gini. Results are reported with seeds and
conditions; the full design and limits are in
[PROJECT.md](PROJECT.md) and [STATE.md](STATE.md).

**"What is next?"**
Native Android/Termux verification, larger models, secure aggregation and
privacy guarantees, full-holdout language-model benchmarks for every
method/condition, and a matched synchronous-vs-buffered scheduling study.

## 7. Failure recovery

| Failure | Recovery |
| --- | --- |
| Dashboard lost the pre-run state | Restart and re-run; the Flower fixture takes about 40 s. If time is short, show generated evidence from [`outputs/verification`](outputs/verification) |
| Flower/Ray cannot start | Skip to the **TCP server** segment. It is the live one; the pre-run overview can be shown from saved logs/charts |
| Remote LAN client cannot connect | Click **Add simulated client** in the running TCP view. Explain that a remote device was already verified; check firewall/IP if there is time |
| Port 5100 is occupied | Restart the wrapper with another `--port`, update the prefilled TCP port and remote command |
| MASSIVE was not pre-run | Skip it. Use the rank-spread chart and the six-round/three-seed numbers instead |
| Chat output is weak or slow | Do not show chat live. It is qualitative; the holdout results are the evidence |
| Model cache missing | Run with the settings from [`AGENTS.md`](AGENTS.md#reproduce-the-cpu-demo-environment); the demo's core fixture/TCP segments only need NumPy |
| Laptop display / network changes | Have a pre-recorded screen capture and the evidence directory available |

## 8. Supporting assets

- [PROJECT.md](PROJECT.md) — full conceptual and technical reference.
- [STATE.md](STATE.md) — verified workflows, research record, and detailed run recipes.
- [TASKS.md](TASKS.md) — open work and completion criteria.
- [Rank-spread chart](outputs/matched-fp32/rank-spread.png) — heterogeneous-rank evidence.
- [Aggregation benchmark report](outputs/aggregation-benchmark/results.md) and [overall ranking chart](outputs/aggregation-benchmark/overall-ranking.png).
- [Completed five-tick Flower run](outputs/verification/20261216-dashboard-flower-5ticks/runs/20261216-135959-d4094b/events.jsonl) — the pre-run used in this flow.
- [Completed MASSIVE run](outputs/verification/20261216-dashboard-massive/runs/massive/20261216-135559-ba8c12/results.json) — baseline, shared, local-only, and per-device results.
- [Verified LLaMA adapter manifest](outputs/verification/20261216-local-network-llama/adapters/latest.json) — NPZ and GGUF publication.

Mention only what you can defend: the system is a working research prototype
with measured trade-offs. Judges respond better to an explicit boundary than to
an overstated privacy or performance claim.
