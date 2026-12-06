"use strict";

(() => {
  const form = $("class-config");
  const predictForm = $("class-predict");
  const config = form.querySelector("fieldset");
  const start = $("class-start");
  const stop = $("class-stop");
  const predictButton = $("class-predict-button");
  const view = $("classification");
  const state = { demo: null, options: null, run: null, active: null, action: false, predicting: false };
  const percent = (value) => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
  const change = (value) => Number.isFinite(value) ? `${value > 0 ? "+" : ""}${(value * 100).toFixed(1)} pp` : "—";
  const post = (demo, path, body) => request(`/api/${demo}/${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });

  function reset() {
    Object.assign(state, {
      eventCount: 0, logCount: 0, devices: new Map(), clientIds: new Map(), points: new Map(),
      logs: [], local: null, test: null, profile: null, evaluation: null, lastCommit: null, merging: null, buffer: new Set(),
      uploads: 0, bytes: 0, drops: 0, dispatched: false,
    });
    $("class-predictions").hidden = true;
  }

  function loadSettings(settings) {
    for (const [name, value] of Object.entries(settings)) {
      form.elements.namedItem(name).value = name === "dropout" ? value * 100 : value;
    }
  }

  function receive(event) {
    const { client, device, client_id, version, event: kind } = event;
    if (kind === "prepared") state.profile = event.devices;
    if (kind === "registered") {
      state.clientIds.set(String(client_id), device);
      state.devices.set(device, { rank: event.rank, progress: 0, status: "Connected", tone: "info" });
    }
    const id = device || state.clientIds.get(String(client));
    const node = state.devices.get(id);
    if (kind === "dispatch" || kind === "client-start") {
      state.dispatched = true;
      if (node && (node.attempt ?? -1) < event.attempt) {
        Object.assign(node, {
          attempt: event.attempt, progress: 0, version: event.dispatch_version, status: "Training", tone: "running",
        });
      }
    } else if (kind === "client-step" && node) {
      Object.assign(node, {
        progress: event.step, status: event.step === event.steps ? "Ready to upload" : "Training", tone: "running",
      });
    } else if (kind === "client-upload" && node) {
      Object.assign(node, { status: "Uploaded", tone: "good" });
      state.uploads++;
      state.bytes += event.bytes;
    } else if (kind === "control-progress" && node) {
      Object.assign(node, { control: event, status: "Local control", tone: "running" });
    } else if (kind === "control-scored" && node) {
      Object.assign(node, { status: "Control scored", tone: "good" });
    } else if (kind === "result" && node) {
      if (event.status === "buffered") state.buffer.add(String(client));
      if (!["buffered", "received"].includes(event.status)) {
        if (event.status === "dropped") state.drops++;
        Object.assign(node, { status: event.status.replaceAll("-", " "), tone: "warn" });
      }
    } else if (kind === "aggregate-start") {
      state.merging = version;
    } else if ((kind === "commit" || kind === "tick") && Object.keys(event.accepted_ages).length) {
      state.lastCommit = event;
      state.merging = null;
      for (const id of Object.keys(event.accepted_ages)) state.buffer.delete(id);
    } else if (kind === "final") {
      state.evaluation = event;
      state.merging = null;
    } else if (kind === "local-only") {
      state.local = event.devices;
    } else if (kind === "test-scores") {
      state.test = event;
    }
    if (event.classification) state.points.set(version, event.classification);
  }

  function phase(id, phaseStatus, label, tone) {
    const element = $("class-phase-" + id);
    element.dataset.phase = phaseStatus;
    setBadge(element.querySelector(".badge"), label, tone);
  }

  function renderPhases() {
    const active = state.active === state.demo;
    const finished = !!state.evaluation;
    const evaluated = state.points.has(0);
    phase("base", evaluated ? "done" : active ? "active" : "waiting",
      evaluated ? "Scored" : active ? "Preparing" : "Waiting", evaluated ? "good" : active ? "running" : "neutral");
    phase("train", finished ? "done" : state.dispatched && active ? "active" : "waiting",
      finished ? "Finished" : state.dispatched && active ? "Running" : "Waiting",
      finished ? "good" : state.dispatched && active ? "running" : "neutral");
    phase("eval", state.local ? "done" : finished && active ? "active" : "waiting",
      state.local ? "Compared" : finished && active ? "Scoring controls" : "Waiting",
      state.local ? "good" : finished && active ? "running" : "neutral");
  }

  function renderDevices() {
    const method = state.run?.settings.method || form.elements.namedItem("method").value;
    const rows = (state.profile || state.options.devices).map((device) => {
      const node = state.devices.get(device.id);
      const row = make("div", "class-device");
      const detail = make("div");
      const rank = node?.rank ?? (method === "fedit" ? 8 : device.rank);
      detail.append(
        make("strong", "", device.name),
        make("small", "", `${(device.domains || device.labels).join(" · ")} • ${device.examples.toLocaleString()} ${state.options.items} • Rank ${rank}`),
      );
      const badge = make("span");
      setBadge(badge, node?.status || "Ready", node?.tone || "neutral");
      const steps = make("div", "class-device-progress");
      const progress = make("progress");
      const control = node?.control;
      progress.max = control?.jobs ?? device.steps;
      progress.value = control?.completed ?? node?.progress ?? 0;
      progress.setAttribute("aria-label", `${device.name} ${control ? "local-only jobs" : "local steps"}`);
      const summary = control ? `${control.completed}/${control.jobs} local-only jobs`
        : node?.attempt === undefined ? `${device.steps} steps / job`
        : `Job ${node.attempt + 1} · ${progress.value}/${device.steps} steps`;
      steps.append(progress, make("span", "", summary));
      row.append(detail, badge, steps);
      return row;
    });
    $("class-device-list").replaceChildren(...(rows.length ? rows : [
      make("p", "class-busy-note", "Start training to see the domain assigned to each device."),
    ]));
  }

  function renderAggregation() {
    const { lastCommit, merging, buffer, evaluation } = state;
    const method = state.run?.settings.method || form.elements.namedItem("method").value;
    $("class-method").textContent = methods[method];
    const version = evaluation?.version ?? lastCommit?.version ?? (state.points.has(0) ? 0 : null);
    setBadge($("class-version"), merging !== null ? `Merging v${merging}` : version === null ? "Waiting" : `Adapter v${version}`,
      merging !== null ? "running" : version > 0 ? "good" : "neutral");
    $("class-commits").textContent = version ?? "0";
    $("class-merge-time").textContent = duration(lastCommit?.aggregation_seconds);
    $("class-drops").textContent = String(state.drops);
    $("class-cohort-label").textContent = buffer.size && !evaluation ? "Buffered uploads" : "Latest commit";
    const cohort = $("class-cohort");
    const ids = buffer.size && !evaluation ? [...buffer] : Object.keys(lastCommit?.accepted_ages || {});
    const rows = ids.map((id) => {
      const row = make("div", "class-cohort-entry");
      const device = (state.profile || state.options.devices).find((item) => item.id === state.clientIds.get(id));
      const policy = lastCommit?.update_policy?.[id];
      const weight = buffer.size && !evaluation ? "Queued" : policy
        ? `${percent(policy.effective_weight)} effective` : "Merged";
      row.append(make("span", "", device?.name || `Device ${id}`), make("span", "", weight));
      return row;
    });
    cohort.replaceChildren(...(rows.length ? rows : [
      document.createTextNode(evaluation ? "No updates merged" : "Waiting for device updates"),
    ]));
  }

  function reportAccuracy(id, lossId, scores, defaultLoss) {
    $(id).textContent = percent(scores?.accuracy);
    $(lossId).textContent = scores
      ? `Loss ${scores.loss.toFixed(3)} · ${scores.count.toLocaleString()} ${state.options.items}` : defaultLoss;
  }

  function averageUnseen(metrics) {
    if (!metrics) return NaN;
    const scores = Object.values(metrics.devices).map((device) => device.unseen);
    return scores.reduce((sum, value) => sum + value.accuracy * value.count, 0)
      / scores.reduce((sum, value) => sum + value.count, 0);
  }

  function showChange(el, value) {
    el.textContent = change(value);
    el.className = value > 0 ? "class-positive" : value < 0 ? "class-negative" : "";
  }

  function renderResults() {
    const base = state.test ? state.test.pretrained : state.points.get(0);
    const version = state.evaluation?.version ?? state.lastCommit?.version;
    const shared = state.test ? state.test.federated : version > 0 ? state.points.get(version) : null;
    reportAccuracy("class-base-accuracy", "class-base-loss", base?.overall, "Waiting for baseline evaluation");
    reportAccuracy("class-shared-accuracy", "class-shared-loss", shared?.overall,
      state.evaluation?.version === 0 ? "No updates merged" : "Waiting for shared evaluation");
    $("class-unseen-accuracy").textContent = percent(averageUnseen(shared));
    $("class-unseen-reference").textContent = base
      ? `${percent(averageUnseen(base))} baseline${state.local ? ` · ${percent(averageUnseen({ devices: state.local }))} local only` : ""}`
      : "On labels absent from each device’s training shard";
    $("class-bytes").textContent = state.uploads ? byteLabel(state.bytes) : "—";
    $("class-uploads").textContent = state.uploads ? `${state.uploads} adapter uploads received` : "Across all successful uploads";
    const devices = state.profile || state.options.devices;
    const useDomains = devices.some((device) => device.domains);
    const labels = new Set(devices.flatMap((device) => device.domains || device.labels));
    const split = $("class-split").value;
    const filter = {
      unseen: "Intents absent from each device’s shard", seen: "Intents present in each device’s shard",
      overall: "All intents",
    }[split];
    const splitName = state.test ? "Official MASSIVE test split" : state.options.history;
    $("class-transfer-description").textContent = `${filter} · ${splitName}`;
    $("class-transfer-delta").textContent = state.local ? "Shared vs. local-only" : "Shared vs. baseline";
    $("class-transfer-rows").replaceChildren(...devices.map((device) => {
      const row = make("tr");
      const title = make("td");
      const assigned = useDomains ? device.domains : device.labels;
      const displayedLabels = [...labels].filter((label) => split === "overall" || assigned.includes(label) === (split === "seen"));
      title.append(make("strong", "", device.name), make("small", "", displayedLabels.join(" · ")));
      const before = base?.devices[device.id]?.[split]?.accuracy;
      const local = state.local?.[device.id]?.[split]?.accuracy;
      const after = shared?.devices[device.id]?.[split]?.accuracy;
      const delta = make("td");
      showChange(delta, after - (state.local ? local : before));
      row.append(title, make("td", "", percent(before)), make("td", "", percent(local)),
        make("td", "", percent(after)), delta);
      return row;
    }));
    if (state.points.size) {
      const rows = [...state.points].reverse().map(([number, metrics]) => {
        const row = make("tr");
        row.append(...[number ? `Adapter v${number}` : "Baseline", percent(metrics.overall.accuracy),
          metrics.overall.loss.toFixed(3), String(metrics.overall.count)].map((value) => make("td", "", value)));
        return row;
      });
      $("class-history-rows").replaceChildren(...rows);
    } else {
      const cell = make("td", "", "Waiting for baseline evaluation");
      cell.colSpan = 4;
      const row = make("tr");
      row.append(cell);
      $("class-history-rows").replaceChildren(row);
    }
  }

  function render() {
    if (!state.options) return;
    const running = state.active === state.demo;
    const stopping = state.run?.status === "stopping";
    config.disabled = running || state.action;
    start.disabled = !!state.active || state.action;
    stop.hidden = !running;
    stop.disabled = !!stopping || state.action;
    const notice = $("class-busy-note");
    const stopped = state.run?.status === "stopped";
    notice.hidden = (!state.active || running) && !stopped;
    notice.textContent = state.active && !running ? "Finish the active run to start this demo." : "Classification run stopped.";
    $("class-export").hidden = state.run?.status !== "completed";
    predictButton.disabled = !state.run?.base_ready || state.predicting;
    $("class-predict-note").textContent = state.run?.checkpoint ? "Both models are ready."
      : state.run?.base_ready ? "The baseline is ready. Shared predictions appear after an adapter is saved."
        : "Start a demo to prepare the baseline classifier.";
    $("class-log").textContent = state.logs.join("\n") || "No run output yet.";
    renderPhases();
    renderDevices();
    renderAggregation();
    renderResults();
  }

  function showError(message) {
    const notice = $("class-error");
    notice.textContent = message;
    notice.hidden = !message;
  }

  let polling = false;
  async function poll() {
    if (view.hidden) return;
    const demo = location.hash === "#classification/massive" ? "massive" : "classification";
    if (state.demo !== demo) {
      Object.assign(state, { demo, options: null, run: null, predicting: false });
      reset();
      showError("");
      start.disabled = true;
      stop.hidden = true;
      predictButton.disabled = true;
      $("class-export").hidden = true;
      $("class-demo").value = demo;
      $("class-text").value = "";
    }
    if (polling) return;
    polling = true;
    try {
      if (!state.options) {
        const options = await request(`/api/${demo}/options`);
        if (state.demo !== demo) return;
        state.options = options;
        loadSettings(options.defaults);
        $("class-title").textContent = options.title;
        $("class-description").textContent = options.description;
        $("class-history-split").textContent = options.history;
        $("class-text-label").textContent = options.input;
        $("class-client-control").hidden = demo !== "massive";
        $("class-export").href = `/api/${demo}/export`;
        $("class-parameters").textContent = options.parameters.toLocaleString();
        $("class-examples").replaceChildren(...options.examples.map((example) => {
          const button = make("button", "button small ghost", example.label);
          button.type = "button";
          button.addEventListener("click", () => { $("class-text").value = example.text; });
          return button;
        }));
      }
      const query = new URLSearchParams({ run: state.run?.id || "", events: state.eventCount, logs: state.logCount });
      const update = await request(`/api/${demo}/run?${query}`);
      if (state.demo !== demo) return;
      const changedRun = state.run?.id !== update.run?.id;
      if (changedRun) {
        reset();
        if (update.run) loadSettings(update.run.settings);
      }
      state.run = update.run;
      state.active = update.active;
      for (const event of update.events) receive(event);
      state.eventCount += update.events.length;
      state.logCount += update.logs.length;
      state.logs.push(...update.logs);
      if (update.run?.error) showError(update.run.error);
      render();
    } catch (error) {
      showError(error.message);
    } finally {
      polling = false;
    }
  }

  async function runAction(path, body) {
    const demo = state.demo;
    state.action = true;
    showError("");
    render();
    try {
      await post(demo, path, body);
      if (path === "run") state.active = demo;
    } catch (error) {
      showError(error.message);
    } finally {
      state.action = false;
      render();
      await poll();
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (start.disabled) return;
    const values = new FormData(form);
    const settings = { rounds: +values.get("rounds"), method: values.get("method"),
      dropout: +values.get("dropout") / 100, seed: +values.get("seed") };
    if (state.demo === "massive") settings.clients = +values.get("clients");
    runAction("run", settings);
  });
  form.addEventListener("change", render);
  $("class-demo").addEventListener("change", () => {
    location.hash = $("class-demo").value === "massive" ? "classification/massive" : "classification";
  });
  $("class-split").addEventListener("change", renderResults);
  stop.addEventListener("click", () => runAction("stop", {}));

  function predictionPanel(title, predictions) {
    const panel = make("section");
    panel.append(make("h3", "", title));
    if (!predictions) {
      panel.append(make("p", "", "Waiting for a saved adapter."));
      return panel;
    }
    predictions.forEach(({ label, probability }, index) => {
      const row = make("div", "class-prediction-row");
      const bar = make("div", "class-score-bar");
      const fill = make("span");
      fill.style.width = `${probability * 100}%`;
      bar.append(fill);
      row.append(make(index === 0 ? "b" : "span", "", label), make("span", "", percent(probability)), bar);
      panel.append(row);
    });
    return panel;
  }

  predictForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (predictButton.disabled) return;
    state.predicting = true;
    const runId = state.run.id;
    showError("");
    render();
    try {
      const result = await post(state.demo, "predict", { text: $("class-text").value });
      if (state.run?.id === runId) {
        const panel = $("class-predictions");
        panel.replaceChildren(predictionPanel(state.options.base, result.base), predictionPanel("Shared adapter", result.shared));
        panel.hidden = false;
      }
    } catch (error) {
      showError(error.message);
    } finally {
      state.predicting = false;
      render();
    }
  });

  reset();
  window.addEventListener("DOMContentLoaded", poll);
  window.addEventListener("hashchange", poll);
  setInterval(poll, 400);
})();
