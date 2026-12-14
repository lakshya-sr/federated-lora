"use strict";

const form = $("settings-form");
const field = (name) => form.elements.namedItem(name);
const deviceKeys = ["device-ranks", "device-steps", "device-delays"];
const quickFields = ["model", "method", "transport-mode"];
const llamaModel = "stories-llama";
const dollyModels = new Set(["tinystories", "tinystories-2k", llamaModel]);
const deviceCount = 5;
const clientNumber = (id) => String(Number(id) + 1).padStart(2, "0");
const deviceName = (id) => `Device ${clientNumber(id)}`;
const modeName = (settings) => settings["transport-mode"] === "live" ? "Live arrivals" : "Seeded trace";
const running = () => ["starting", "running", "stopping"].includes(run?.status);
const fixed = (method) => ["fedit", "ffa-lora"].includes(method);
const buffered = (method, live) => ["compact", "dense"].includes(method) || (live && method === "auto");
const titleCase = (word) => word[0].toUpperCase() + word.slice(1);
const compactNumber = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 2 });
const precision = (settings, index) => settings["precision-profile"] === "mixed"
  ? (index < 3 ? "fp16" : "nf4") : settings["precision-profile"];
const timeFormat = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
const outcomes = {
  buffered: ["Buffered", "info"], delayed: ["Delayed", "warn"], dropped: ["Dropped", "bad"],
  expired: ["Expired", "bad"], repeated: ["Duplicate skipped", "warn"], invalid: ["Invalid", "bad"],
  missing: ["No reply", "bad"], "client-error": ["Client error", "bad"],
  "timed-out": ["Timed out", "bad"], "dispatch-rejected": ["Rejected", "bad"],
};
const errorOutcomes = new Set(["dropped", "expired", "invalid", "missing", "client-error", "timed-out", "dispatch-rejected"]);

let defaults;
let models;
let run = null;
let connected = false;
let busy = false;
let runRequest;
let activeWorkload = null;
let eventCursor = 0;
let logCursor = 0;
let logs = [];
let inferenceLog = "Waiting for inference logs…";
let inferenceLogPending = false;
let inferenceLogUpdated = -Infinity;
let data;
const validationChart = new TrainingChart($("quality-chart"), $("chart-empty"), $("quality-legend"), $("quality-readout"));
const progressChart = new TrainingChart($("training-progress-chart"), $("training-progress-empty"),
  $("training-progress-legend"), $("training-progress-readout"));

function freshData(settings) {
  return {
    devices: Array.from({ length: deviceCount }, (_, client_id) => ({
      client_id, rank: settings["device-ranks"][client_id], steps: settings["device-steps"][client_id],
      precision: precision(settings, client_id), examples: null, attempt: -1,
      progress: 0, status: "Ready", tone: "neutral", upload: null, uploadedAttempt: -1, perplexity: null,
    })),
    buffer: new Map(), points: new Map(), progress: new TrainingProgress(), feed: [], version: null, metricVersion: -1, merging: null,
    commit: null, selection: null, attempts: 0, failures: 0, bytes: 0, entries: 0,
  };
}



function byteLabel(bytes) {
  if (bytes === null || bytes === undefined) return "—";
  if (bytes >= 1048576) return `${shortNumber(bytes / 1048576, 1)} MiB`;
  if (bytes >= 1024) return `${shortNumber(bytes / 1024, 1)} KiB`;
  return `${bytes} B`;
}


function metricFor(settings) {
  if (settings.model === "fixture") return ["fixture_mse", "Validation MSE", "Held-out error by adapter version"];
  if (settings["dataset-dir"]) return ["global_perplexity", "Validation perplexity", "Dolly holdout by adapter version"];
  return ["synthetic_perplexity", "Synthetic perplexity", "Synthetic holdout by adapter version"];
}

function recordActivity(event, title, detail, tone = "", icon = "·") {
  data.feed.push({ at: event.at, title, detail, tone, icon });
  if (data.feed.length > 50) data.feed.shift();
  data.entries += 1;
}

function aggregationLabel(settings, commit) {
  if (settings.method !== "auto") return methods[settings.method];
  if (!data.selection) return "Auto";
  if (data.selection.transport === "trace") return `Auto · ${methods[data.selection.selected_method]}`;
  const solvers = Object.keys(commit?.svd_solver_layers || {}).sort().map((solver) => methods[solver]);
  return `Auto · ${solvers.join(" + ") || "Buffered SVD"}`;
}

function updateDevice(device, event, label, tone) {
  if (event.attempt >= device.attempt) {
    if (event.attempt > device.attempt) device.progress = 0;
    Object.assign(device, { attempt: event.attempt, status: label, tone });
    return true;
  }
  return false;
}

function receive(event) {
  data.progress.record(event);
  const { client, version, accepted_ages: ages } = event;
  const device = data.devices[client];
  const attempt = `Attempt ${event.attempt + 1} · from v${event.dispatch_version}`;
  if (event.event === "roster") {
    for (const profile of event.profiles) Object.assign(data.devices[profile.client_id], profile);
    recordActivity(event, "Flower devices registered", "5 simulated clients ready", "good", "⊞");
  }
  if (event.event === "aggregation-selection") {
    data.selection = event;
    const reasons = {
      "rank-8-roster": "Every device uses rank 8",
      "ranks-outside-fixed-rank-8": "The roster includes ranks other than 8",
      "live-versioned-replies": "SVD solver chosen per layer at each commit",
    };
    recordActivity(event, aggregationLabel(run.settings), reasons[event.reason], "info");
  }
  if (event.event === "dispatch") {
    data.attempts += 1;
    if (device.attempt < event.attempt || device.status === "Ready") updateDevice(device, event, "Queued", "neutral");
  }
  if (event.event === "client-start") {
    updateDevice(device, event, "Training", "running");
    recordActivity(event, `${deviceName(client)} started training`, attempt, "running", "▷");
  }
  if (event.event === "client-step") {
    const last = event.step === event.steps;
    if (updateDevice(device, event, last ? "Reply pending" : "Training", "running")) {
      device.progress = event.step;
    }
  }
  if (event.event === "client-upload") {
    updateDevice(device, event, "Uploading", "info");
    if (event.attempt >= device.uploadedAttempt) {
      device.uploadedAttempt = event.attempt;
      device.upload = event.bytes;
    }
    data.bytes += event.bytes;
    recordActivity(event, `${deviceName(client)} sent an adapter`, `${byteLabel(event.bytes)} · ${attempt}`, "", "⇡");
  }
  if (event.event === "result") {
    const [label, tone] = outcomes[event.status] || [event.status, "neutral"];
    updateDevice(device, event, label, tone);
    if (event.status === "buffered") data.buffer.set(String(client), event.attempt);
    if (errorOutcomes.has(event.status)) data.failures += 1;
    if (errorOutcomes.has(event.status) || (event.age > 0 && event.status === "buffered")) {
      const detail = event.age > 0 ? `${attempt} · ${event.age} version${event.age === 1 ? "" : "s"} old`
        : event.reason ? `${attempt} · ${event.reason.slice(0, 125)}` : attempt;
      recordActivity(event, `${deviceName(client)} · ${label}`, detail, errorOutcomes.has(event.status) ? "bad" : "", "·");
    }
  }
  if (event.event === "aggregate-start") {
    data.merging = event;
    recordActivity(event, `Merging adapter v${version}`, `${Object.keys(ages).length} client updates`, "running", "◇");
  }
  if ((event.event === "commit" || event.event === "tick") && Object.keys(ages || {}).length) {
    data.commit = event;
    data.version = version;
    for (const id of Object.keys(ages)) {
      const attemptNumber = data.merging?.accepted_attempts[id] ?? data.buffer.get(id);
      if (attemptNumber === data.devices[id].attempt) {
        updateDevice(data.devices[id], { attempt: attemptNumber }, "Merged", "good");
      }
      data.buffer.delete(id);
    }
    data.merging = null;
    const stale = Object.values(ages).filter((age) => age > 0).length;
    recordActivity(event, `Released adapter v${version}`, `${Object.keys(ages).length} merged · ${stale} stale`, "good", "◆");
  }
  if (event.event === "initial") {
    data.version = version;
    const label = event.validation_pending ? "Base adapter ready" : "Base adapter evaluated";
    recordActivity(event, label, "Global version 0", "", "◇");
  }
  if (event.event === "validation" && version === 0 && !data.points.has(version)) {
    recordActivity(event, "Base adapter evaluated", "Global version 0", "", "◇");
  }
  if (event.event === "influence" && data.commit?.version === version) {
    Object.assign(data.commit, {
      influence_gini: event.influence_gini,
      leave_one_out_influence: event.leave_one_out_influence,
      cumulative_influence: event.cumulative_influence,
    });
  }
  if (event.event === "final") {
    data.version = version;
    recordActivity(event, "Training completed", `Final global version v${version}`, "good", "✓");
  }
  if (Number.isFinite(event[metricFor(run.settings)[0]])) {
    data.points.set(version, event);
    if (version >= data.metricVersion) {
      data.metricVersion = version;
      for (const profile of data.devices) {
        const perplexity = event[`client_${profile.client_id}_perplexity`];
        if (Number.isFinite(perplexity)) profile.perplexity = perplexity;
      }
    }
  }
}

function configureProfileFields() {
  const header = ["Device", "Rank", "Steps", "Delay"].map((text) => make("span", "", text));
  $("profile-form").replaceChildren(...header);
  for (let i = 0; i < deviceCount; i += 1) {
    const rank = make("select");
    rank.name = `rank-${i}`;
    for (const n of [2, 4, 8, 16]) rank.add(new Option(n, n));
    const steps = make("input");
    Object.assign(steps, { name: `steps-${i}`, type: "number", min: 1, max: 64, step: 1, required: true });
    const delay = make("input");
    Object.assign(delay, { name: `delay-${i}`, type: "number", min: 0, max: 8, step: 1, required: true });
    for (const [node, label] of [[rank, "rank"], [steps, "steps"], [delay, "delay multiplier"]]) {
      node.setAttribute("aria-label", `${deviceName(i)} ${label}`);
    }
    $("profile-form").append(make("span", "", deviceName(i)), rank, steps, delay);
  }
}

function readSettings() {
  const settings = {};
  for (const key of Object.keys(defaults)) {
    if (deviceKeys.includes(key)) continue;
    const input = field(key);
    settings[key] = input.type === "checkbox" ? input.checked
      : input.type === "number" ? Number(input.value) : input.value;
  }
  settings["dropout-rate"] /= 100;
  for (const [i, prefix] of ["rank", "steps", "delay"].entries()) {
    settings[deviceKeys[i]] = Array.from({ length: deviceCount }, (_, device) => Number(field(`${prefix}-${device}`).value));
  }
  if (settings["transport-mode"] === "live") settings.outages = "none";
  if (settings.model !== llamaModel) settings["llama-source"] = settings["llama-bundle"] = "";
  return settings;
}

function loadSettings(settings) {
  for (const [key, value] of Object.entries(settings)) {
    const input = field(key);
    if (!input) continue;
    if (input.type === "checkbox") input.checked = value;
    else input.value = key === "dropout-rate" ? value * 100 : value;
  }
  for (const [i, prefix] of ["rank", "steps", "delay"].entries()) {
    settings[deviceKeys[i]].forEach((value, device) => { field(`${prefix}-${device}`).value = value; });
  }
  syncSettings();
}

function syncSettings(event) {
  const model = field("model").value;
  const live = field("transport-mode").value === "live";
  if (live && !buffered(field("method").value, live)) field("method").value = "compact";
  for (const option of field("method").options) option.disabled = live && !buffered(option.value, live);
  const method = field("method").value;
  const llama = model === llamaModel;
  if (llama && event?.target.name === "model") {
    for (const key of ["llama-source", "llama-bundle"]) {
      if (!field(key).value) field(key).value = defaults[key];
    }
  }
  const fp32Only = model === "fixture" || llama;
  if (fp32Only) field("precision-profile").value = "fp32";
  const showDataset = dollyModels.has(model);
  if (!showDataset) field("dataset-dir").value = "";
  else if (!field("dataset-dir").value && event?.target.name === "model") {
    field("dataset-dir").value = defaults["dataset-dir"];
  }
  field("dataset-dir").required = showDataset;
  $("dataset-setting").hidden = !showDataset;
  field("precision-profile").disabled = fp32Only;
  const maxLength = field("max-length");
  maxLength.max = llama ? 256 : 2048;
  if (llama && Number(maxLength.value) > 256) maxLength.value = 256;
  field("dropout-rate").disabled = field("outages").value === "none";
  for (const label of form.querySelectorAll("[data-trace], [data-live], [data-buffered], [data-lm], [data-llama]")) {
    label.hidden = (label.hasAttribute("data-trace") && live)
      || (label.hasAttribute("data-live") && !live)
      || (label.hasAttribute("data-buffered") && !buffered(method, live))
      || (label.hasAttribute("data-lm") && model === "fixture")
      || (label.hasAttribute("data-llama") && !llama);
    for (const input of label.querySelectorAll("input, select")) {
      input.disabled = label.hidden || (input.name === "dropout-rate" && field("outages").value === "none");
      if (label.hasAttribute("data-llama")) input.required = llama;
    }
  }
  for (let i = 0; i < deviceCount; i += 1) {
    const rank = field(`rank-${i}`);
    if (fixed(method)) rank.value = 8;
    else if (rank.disabled && event?.target.name === "method") rank.value = defaults["device-ranks"][i];
    rank.disabled = fixed(method);
    field(`delay-${i}`).disabled = !buffered(method, live);
  }
  $("transport-note").textContent = live
    ? "Uses actual reply arrivals and timeouts. Ticks set the maximum attempts per device."
    : "Runs real client training against a reproducible outage and delay schedule.";
  $("profile-note").textContent = fixed(method)
    ? "This method uses fixed rank 8 and synchronous rounds."
    : method === "auto" && !live ? "Auto uses FedIT when every device has rank 8 and FlexLoRA for other rank layouts."
      : !buffered(method, live) ? "This method uses synchronous rounds. Device reply delays do not apply."
      : live ? "Reply delay equals this multiplier times the reply delay unit."
        : "Reply delay is measured in logical ticks and also drives capability-correlated outages.";
  for (const key of quickFields) {
    const source = field(key);
    const quick = $(`quick-${key}`);
    for (const [index, option] of [...source.options].entries()) {
      quick.options[index].disabled = option.disabled;
    }
    quick.value = source.value;
  }
}

function renderDevices(settings) {
  const showValidation = Boolean(settings["dataset-dir"]);
  $("device-validation").hidden = !showValidation;
  const rows = data.devices.map((device) => {
    const row = make("tr");
    const name = make("div", "device-name");
    name.append(make("span", "device-icon", clientNumber(device.client_id)), make("span", "", deviceName(device.client_id)));
    if (device.examples !== null) name.append(make("span", "device-example", `${shortNumber(device.examples, 0)} ex.`));
    row.insertCell().append(name);
    const badge = make("span");
    let { status, tone } = device;
    if (!running() && run && ["Ready", "Queued", "Training", "Reply pending", "Uploading", "Buffered", "Delayed"].includes(status)) {
      [status, tone] = run.status === "stopped" ? ["Stopped", "neutral"]
        : run.status === "failed" ? ["Interrupted", "bad"] : [status, tone];
    }
    setBadge(badge, status, tone);
    row.insertCell().append(badge);
    const rank = row.insertCell();
    rank.append(document.createTextNode(`r${device.rank}`), make("span", "rank-detail", device.precision.toUpperCase()));
    const progress = make("div", "step-cell");
    const track = make("span", "step-track");
    const fill = make("i");
    fill.style.width = `${device.progress / device.steps * 100}%`;
    track.append(fill);
    track.setAttribute("aria-hidden", "true");
    progress.append(track, document.createTextNode(`${device.progress}/${device.steps}`));
    row.insertCell().append(progress);
    const upload = row.insertCell();
    upload.className = "td-muted";
    upload.textContent = byteLabel(device.upload);
    if (showValidation) row.insertCell().textContent = shortNumber(device.perplexity, 2);
    return row;
  });
  $("device-rows").replaceChildren(...rows);
  $("device-attempts").textContent = `${data.attempts} / ${settings.ticks * deviceCount} jobs dispatched`;
  $("device-outages").textContent = `${data.failures} drop${data.failures === 1 ? "" : "s"} or failures`;
}

function renderActivity() {
  if (!data.feed.length) {
    $("activity").replaceChildren(emptyFeed());
  } else {
    const entries = data.feed.slice(-15).reverse().map((entry) => {
      const item = make("div", "feed-item");
      const main = make("div");
      main.append(make("strong", "", entry.title), make("small", "", entry.detail));
      const clock = make("time", "", timeFormat.format(entry.at * 1000));
      clock.dateTime = new Date(entry.at * 1000).toISOString();
      item.append(make("span", `feed-icon ${entry.tone}`, entry.icon), main, clock);
      return item;
    });
    const top = $("activity").scrollTop;
    $("activity").replaceChildren(...entries);
    $("activity").scrollTop = top;
  }
  $("event-count").textContent = `${data.entries} event${data.entries === 1 ? "" : "s"}`;
  setBadge($("feed-status"), running() ? "Live" : run ? "Recorded" : "Standby", running() ? "good" : "neutral");
}

function emptyFeed() {
  const empty = make("div", "empty-feed");
  empty.append(
    make("span", "empty-feed-icon", "≋"), make("strong", "", "Nothing to show yet"),
    make("small", "", "Dispatches, uploads, and commits appear here."),
  );
  return empty;
}

function renderAggregation(settings) {
  const merging = running() ? data.merging : null;
  const cohort = merging || data.commit;
  const usesBuffer = buffered(settings.method, settings["transport-mode"] === "live");
  $("aggregation-method").textContent = aggregationLabel(settings, data.commit);
  $("llama-artifacts").hidden = !run?.llama_adapter_path;
  $("llama-artifact-path").textContent = run?.llama_adapter_path || "";
  $("buffer-label").textContent = usesBuffer ? "Buffered updates" : "Pending round updates";
  $("buffer-value").textContent = usesBuffer ? `${data.buffer.size} / ${settings["buffer-size"]}` : data.buffer.size;
  $("merge-time").textContent = duration(data.commit?.aggregation_seconds);
  $("gini").textContent = shortNumber(data.commit?.influence_gini);
  $("cohort-label").textContent = merging ? `Merging v${cohort.version}` : cohort ? `Latest commit · v${cohort.version}` : "Latest commit";
  const chips = $("cohort-clients");
  if (cohort) {
    chips.replaceChildren(...Object.entries(cohort.accepted_ages).map(([id, age]) => {
      const chip = make("span", `cohort-client${age ? " stale" : ""}`, `D${clientNumber(id)}${age ? ` · +${age}` : ""}`);
      chip.title = `${deviceName(id)} · update age ${age}`;
      return chip;
    }));
  } else chips.textContent = "No updates committed";
  const badge = merging ? ["Merging", "running"] : running() && data.buffer.size ? ["Collecting", "info"]
    : run?.status === "completed" && data.commit ? ["Complete", "good"]
      : run?.status === "stopped" ? ["Stopped", "neutral"] : ["Waiting", "neutral"];
  setBadge($("aggregation-badge"), ...badge);
  $("aggregate-summary").textContent = data.bytes ? `${byteLabel(data.bytes)} sent by clients` : "No adapter uploads";
  $("inspect-commit").disabled = !data.commit;
}

function renderMerge() {
  const commit = data.commit;
  if (!commit) return;
  $("commit-title").textContent = `Merge details · v${commit.version}`;
  $("commit-description").textContent = `${aggregationLabel(run.settings, commit)} · ${Object.keys(commit.accepted_ages).length} client updates`;
  const rows = Object.entries(commit.accepted_ages).map(([id, age]) => {
    const values = commit.update_policy?.[id] || {};
    const row = make("tr");
    for (const text of [deviceName(id), age, ...["base_weight", "staleness_factor", "clip_factor", "effective_weight"]
      .map((key) => shortNumber(values[key])), shortNumber(commit.leave_one_out_influence?.[id], 5)]) {
      row.insertCell().textContent = text;
    }
    return row;
  });
  $("commit-rows").replaceChildren(...rows);
}

function renderOverview() {
  if (!defaults || !data) return;
  const settings = run?.settings || readSettings();
  const [metric, label, subtitle] = metricFor(settings);
  $("overview-title").textContent = models[settings.model] || "Federated training";
  $("overview-profile").textContent = ["Flower", modeName(settings), aggregationLabel(settings, data.commit)].join(" · ");
  const active = running() ? data.devices.filter((d) => ["Training", "Reply pending", "Uploading"].includes(d.status)).length : 0;
  $("run-status").textContent = run ? titleCase(run.status) : "Idle";
  $("run-sub").textContent = run
    ? `${modeName(settings)} · ${duration((run.ended_at || Date.now() / 1000) - run.started_at)}` : "Ready to start";
  $("active-devices").replaceChildren(document.createTextNode(`${active} `), make("span", "", "/ 5"));
  $("active-sub").textContent = running() ? `${data.devices.filter((d) => d.status === "Queued").length} queued` : "Five simulated devices";
  $("version").textContent = data.version === null ? "—" : `v${data.version}`;
  $("version-sub").textContent = data.version === null ? "Awaiting initial model" : `${data.version} server commit${data.version === 1 ? "" : "s"}`;
  $("metric-label").textContent = label;
  $("chart-context").textContent = settings["transport-mode"] === "live"
    ? "Evaluated at the start and end of live runs" : subtitle;
  const evaluations = [...data.points].sort((a, b) => a[0] - b[0]);
  const scores = evaluations.map(([version, event]) => [version, event[metric]]);
  const [first, last] = [scores[0], scores.at(-1)];
  const displayedQuality = last ? shortNumber(last[1], settings.model === "fixture" ? 5 : 2) : "—";
  $("quality").textContent = last?.[1] >= 10000 ? compactNumber.format(last[1]) : displayedQuality;
  $("quality").title = displayedQuality;
  const delta = last && first[1] !== 0 ? 100 * (last[1] / first[1] - 1) : 0;
  $("quality-sub").textContent = last
    ? first !== last ? `${delta > 0 ? "+" : ""}${shortNumber(delta, 1)}% since v${first[0]}` : `Evaluation at v${last[0]}`
    : "No evaluation yet";
  renderTrainingCharts(settings, evaluations);
  renderDevices(settings);
  renderActivity();
  renderAggregation(settings);
}

function renderTrainingCharts(settings, evaluations) {
  const fixture = settings.model === "fixture";
  const dolly = Boolean(settings["dataset-dir"]);
  const metricControl = $("quality-metric");
  const scope = $("quality-scope");
  metricControl.hidden = fixture;
  scope.hidden = !dolly;
  const metricName = metricControl.value;
  const metric = fixture ? "fixture_mse" : `${dolly ? "global" : "synthetic"}_${metricName}`;
  const series = [];
  const add = (label, color, value) => series.push({
    label, color, points: evaluations.flatMap(([version, event]) => Number.isFinite(event[value]) ? [[version, event[value]]] : []),
  });
  if (dolly && scope.value === "devices") {
    data.devices.forEach(({ client_id }) =>
      add(deviceName(client_id), chartColors[client_id % chartColors.length], `client_${client_id}_${metricName}`));
  } else {
    add("Global", "#a5c6ff", metric);
    if (dolly && metricName === "perplexity") add("Worst client", "#f3c385", "worst_client_perplexity");
  }
  const label = fixture ? "Validation MSE" : metricName === "loss" ? "Validation loss" : "Validation perplexity";
  validationChart.update(series, {
    label, axis: (value) => Math.abs(value) >= 1000 ? chartShort.format(value) : chartNumber.format(value),
    xLabel: (version) => `v${version}`, maxX: data.version || 0,
  });

  const deviceSelect = $("training-progress-scope");
  const devices = data.devices.map(({ client_id }) => [client_id, deviceName(client_id)]);
  syncChartDevices(deviceSelect, devices);
  data.progress.render(progressChart, $("training-progress-metric").value, deviceSelect.value, devices);
}

function renderControls() {
  const disabled = busy || run?.status === "stopping" || !connected || !defaults
    || (activeWorkload && activeWorkload !== "flower");
  for (const button of document.querySelectorAll(".run-button")) {
    button.disabled = disabled;
    const label = run?.status === "stopping" ? "Stopping…" : running() ? "Stop run" : "Start run";
    if (button.textContent !== label) {
      button.replaceChildren(make("span", running() ? "stop-icon" : "play-icon"), document.createTextNode(label));
    }
  }
  $("settings-fields").disabled = running() || busy;
  $("quick-settings").disabled = running() || busy || !connected || !defaults;
  $("settings-lock").hidden = !running();
  for (const button of [$("reset"), ...document.querySelectorAll(".preset")]) button.disabled = running() || busy || !defaults;
  const connection = $("connection");
  connection.className = `connection ${connected ? "online" : "offline"}`;
  connection.replaceChildren(make("span", "status-dot"), document.createTextNode(connected ? "Console online" : "Console offline"));
  const exports = document.querySelectorAll(".export");
  for (const item of exports) {
    item.setAttribute("aria-disabled", String(!run));
    item.tabIndex = run ? 0 : -1;
  }
  $("log-id").textContent = viewingInferenceLog() ? "Model discovery and local generation"
    : run?.flower_id ? `Flower run ${run.flower_id}`
      : run ? `Local run ${run.id}` : "No run started";
  $("chat-trained").hidden = !run?.checkpoint;
  const footer = document.querySelector(".view:not([hidden])")?.dataset.footer;
  $("footer-runtime").textContent = footer || (run ? `Local run ${run.id}` : "Local Flower simulation");
}

function route() {
  const [view, section] = location.hash.slice(1).split("/");
  const links = [...document.querySelectorAll("nav [data-view]")];
  const target = view === "classification" && section === "massive" ? "massive" : view;
  const current = links.find((link) => link.dataset.view === target) || links[0];
  const page = current.dataset.view;
  for (const el of document.querySelectorAll(".view")) el.hidden = el.id !== page;
  for (const link of links) {
    if (link.dataset.view === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("location").textContent = current.textContent.trim();
  $("rail-runtime").textContent = $(page).dataset.runtime || "Flower runtime";
  $("rail-mode").textContent = $(page).dataset.mode || "Local simulation";
  if (page === "settings" && section === "devices") $("profile-settings").scrollIntoView({ block: "nearest" });
  else {
    window.scrollTo(0, 0);
    // The browser applies a direct #view link after this handler, so repeat the reset on the next frame.
    requestAnimationFrame(() => window.scrollTo(0, 0));
  }
  if (page === "logs") {
    updateLogView();
    if (viewingInferenceLog()) refreshInferenceLog(true);
  }
  if (page === "chat") {
    if (typeof refreshChatModels === "function") {
      refreshChatModels(section === "latest" ? (run?.id || "latest") : undefined);
    } else {
      showChatCatalogNotice("This dashboard process cannot serve Chat. Restart it, then reload this page.", "Chat unavailable", true);
      $("retry-models").onclick = () => location.reload();
      setBadge($("chat-state"), "Unavailable", "neutral");
    }
  }
}

function viewingInferenceLog() {
  return location.hash === "#logs/chat";
}

function updateLogView() {
  const inference = viewingInferenceLog();
  for (const [id, active] of [["flower-log-link", !inference], ["chat-log-link", inference]]) {
    if (active) $(id).setAttribute("aria-current", "true");
    else $(id).removeAttribute("aria-current");
  }
  $("export-chat").hidden = !inference;
  $("export-log").hidden = inference;
  $("export-events").hidden = inference;
  $("log-title").textContent = inference ? "Model inference" : "Flower output";
  $("terminal").setAttribute("aria-label", inference ? "Model inference log" : "Flower run log");
  renderControls();
  showLogs();
}

function showLogs() {
  const terminal = $("terminal");
  const text = viewingInferenceLog() ? inferenceLog
    : logs.length ? logs.slice(-1200).join("\n") : run ? "Waiting for Flower output…" : "Start a run to see Flower output.";
  if (terminal.textContent !== text) {
    const position = terminal.scrollTop;
    terminal.textContent = text;
    terminal.scrollTop = position;
  }
  if ($("follow").checked) terminal.scrollTop = terminal.scrollHeight;
}

async function refreshInferenceLog(force = false) {
  if (inferenceLogPending || (!force && performance.now() - inferenceLogUpdated < 1200)) return;
  inferenceLogPending = true;
  try {
    const result = await request("/api/chat/logs");
    inferenceLog = result.lines.join("").trimEnd() || "No inference events have been recorded yet.";
  } catch (error) {
    inferenceLog = error.status === 404
      ? "This dashboard process lacks inference logs. Restart it, then reload this page."
      : `Could not read inference logs. ${error.message}`;
  } finally {
    inferenceLogPending = false;
    inferenceLogUpdated = performance.now();
    if (viewingInferenceLog()) showLogs();
  }
}


function alertUser(message) {
  $("alert-text").textContent = message;
  $("alert").hidden = !message;
}


async function refreshRun() {
  try {
    const query = new URLSearchParams({ run: run?.id || "", events: eventCursor, logs: logCursor });
    const update = await request(`/api/run?${query}`);
    activeWorkload = update.active;
    const previousRun = run;
    run = update.run;
    const changedRun = previousRun?.id !== run?.id;
    if (changedRun) {
      data = freshData(run?.settings || readSettings());
      eventCursor = logCursor = 0;
      logs = [];
      if (run) loadSettings(run.settings);
      alertUser("");
    }
    for (const event of update.events) receive(event);
    eventCursor += update.events.length;
    logCursor += update.logs.length;
    logs = logs.concat(update.logs);
    if (changedRun || update.logs.length) showLogs();
    if (run?.error && run.error !== previousRun?.error) alertUser(run.error);
    if (run?.checkpoint && (changedRun || !previousRun?.checkpoint) && !$("chat").hidden
        && typeof refreshChatModels === "function") refreshChatModels();
    connected = true;
    $("connection").removeAttribute("title");
  } catch (error) {
    connected = false;
    $("connection").title = error.message;
  }
  renderControls();
  renderOverview();
}

async function poll() {
  if (!busy) {
    runRequest = refreshRun();
    try {
      await runRequest;
    } finally {
      runRequest = undefined;
    }
  }
  if (viewingInferenceLog()) refreshInferenceLog();
  setTimeout(poll, 350);
}

async function runAction() {
  if (busy || !connected || !defaults) return;
  const stop = running();
  if (!stop && !form.checkValidity()) {
    location.hash = "settings";
    requestAnimationFrame(() => form.reportValidity());
    return;
  }
  const settings = stop ? {} : readSettings();
  busy = true;
  renderControls();
  alertUser("");
  try {
    await runRequest;
    await request(stop ? "/api/stop" : "/api/run", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    });
    if (!stop) location.hash = "overview";
    await refreshRun();
  } catch (error) {
    alertUser(error.message);
  } finally {
    busy = false;
    renderControls();
  }
}

async function initialize() {
  try {
    const options = await request("/api/options");
    defaults = options.defaults;
    models = options.models;
    field("model").replaceChildren(...Object.entries(models).map(([value, label]) => new Option(label, value)));
    field("method").replaceChildren(...options.methods.map((method) => new Option(methods[method] || "Auto", method)));
    for (const key of quickFields) {
      const quick = $(`quick-${key}`);
      quick.replaceChildren(...[...field(key).options].map((option) => option.cloneNode(true)));
      quick.onchange = () => {
        const source = field(key);
        source.value = quick.value;
        source.dispatchEvent(new Event("input", { bubbles: true }));
      };
    }
    $("datasets").replaceChildren(...options.datasets.map((path) => new Option(path)));
    configureProfileFields();
    loadSettings(defaults);
    data = freshData(defaults);
    alertUser("");
    for (const button of document.querySelectorAll(".run-button")) button.addEventListener("click", runAction);
    $("reset").addEventListener("click", () => {
      loadSettings(defaults);
      if (!run) data = freshData(defaults);
      renderOverview();
    });
    for (const button of document.querySelectorAll(".preset")) button.addEventListener("click", () => {
      let settings = defaults;
      if (button.dataset.preset === "live") {
        settings = { ...defaults, "transport-mode": "live", outages: "none", "live-reply-delay": 2, workers: 3, ticks: 4 };
      }
      if (button.dataset.preset === "trace") {
        settings = { ...defaults, model: "fixture", "dataset-dir": "", "example-cap": 25, "clip-norm": 1, ticks: 6 };
      }
      loadSettings(settings);
      if (!run) data = freshData(settings);
      renderOverview();
    });
    form.addEventListener("input", (event) => {
      syncSettings(event);
      if (!run) data = freshData(readSettings());
      renderOverview();
    });
    poll();
  } catch (error) {
    alertUser(`Could not reach the dashboard. ${error.message}`);
    renderControls();
    setTimeout(initialize, 1500);
  }
}

$("dismiss").addEventListener("click", () => alertUser(""));
$("follow").addEventListener("change", showLogs);
$("inspect-commit").addEventListener("click", () => {
  renderMerge();
  $("commit-dialog").showModal();
});
$("close-commit").addEventListener("click", () => $("commit-dialog").close());
window.addEventListener("hashchange", route);
for (const id of ["quality-metric", "quality-scope", "training-progress-metric", "training-progress-scope"]) {
  $(id).addEventListener("change", renderOverview);
}

window.addEventListener("DOMContentLoaded", () => {
  route();
  initialize();
});
