"use strict";

(() => {
  const view = $("local-tcp");
  const form = $("tcp-config");
  const roster = $("tcp-roster");
  const serverFields = $("tcp-server");
  const start = $("tcp-start");
  const stop = $("tcp-stop");
  const add = $("tcp-add");
  const modeField = $("tcp-mode");
  const rosterCard = $("tcp-roster-card");
  const rosterFields = $("tcp-roster-fields");
  const remoteNote = $("tcp-remote-note");
  const startLabel = $("tcp-start-label");
  const stopLabel = $("tcp-stop-label");
  const api = "/api/local-tcp/";
  const serverField = (name) => serverFields.querySelector(`[name="${name}"]`);
  let options;
  let run;
  let active;
  let connected = false;
  let busy = false;
  let pending;
  let connectionError = "";
  let actionError = "";
  let eventCursor = 0;
  let logCursor = 0;
  let logs = [];
  let address, version, metric;
  const devices = new Map();
  const clientIds = new Map();

  function setValues(container, values) {
    for (const field of container.querySelectorAll("input[name], select[name]")) {
      field.value = field.name === "dropout-rate" ? values[field.name] * 100 : values[field.name];
    }
  }

  function readValues(container) {
    return Object.fromEntries(
      [...container.querySelectorAll("input[name], select[name]")]
        .filter(field => !field.disabled)
        .map((field) => {
          let value = field.type === "number" || field.name === "rank" ? Number(field.value) : field.value.trim();
          if (field.name === "dropout-rate") value /= 100;
          return [field.name, value];
        }),
    );
  }

  function addClient(values) {
    const row = $("tcp-client-template").content.firstElementChild.cloneNode(true);
    row.querySelector('[name="rank"]').replaceChildren(...options.ranks.map(rank => new Option(rank, rank)));
    row.querySelector('[name="precision"]').replaceChildren(...options.precisions.map(precision => new Option(precision.toUpperCase(), precision)));
    row.querySelector("button").addEventListener("click", () => {
      const focus = row.nextElementSibling || row.previousElementSibling;
      row.remove();
      syncFields();
      focus?.querySelector('[name="id"]').focus();
    });
    setValues(row, values);
    roster.append(row);
    return row;
  }

  function syncFields() {
    const remote = modeField.value === "remote";
    const model = serverField("model").value;
    const llama = model === options.llama_model;
    const withData = options.data_models.includes(model);
    const fp32Only = llama || model === "fixture";
    const fixed = options.fixed_rank_methods.includes(serverField("method").value);
    const context = serverField("max-length");
    context.max = llama ? 256 : 2048;
    if (Number(context.value) > Number(context.max)) context.value = context.max;
    rosterCard.hidden = remote;
    rosterFields.disabled = remote;
    remoteNote.hidden = !remote;
    startLabel.textContent = remote ? "Start server" : "Start run";
    stopLabel.textContent = remote ? "Stop server" : "Stop run";
    for (const [selector, shown] of [
      ["[data-tcp-data]", withData], ["[data-tcp-llama]", llama],
      ["[data-tcp-synthetic]", !withData], ["[data-tcp-remote]", remote],
    ]) {
      for (const label of form.querySelectorAll(selector)) {
        label.hidden = !shown;
        label.querySelector("input").disabled = !shown;
      }
    }
    [...roster.children].forEach((row, index) => {
      row.setAttribute("aria-label", `Client ${index + 1}`);
      const rank = row.querySelector('[name="rank"]');
      if (fixed && !rank.disabled) {
        rank.dataset.previousRank = rank.value;
        rank.value = 8;
      } else if (!fixed && rank.disabled) {
        rank.value = rank.dataset.previousRank;
      }
      rank.disabled = fixed;
      const precision = row.querySelector('[name="precision"]');
      if (fp32Only && !precision.disabled) {
        precision.dataset.previousPrecision = precision.value;
        precision.value = "fp32";
      } else if (!fp32Only && precision.disabled) {
        precision.value = precision.dataset.previousPrecision;
      }
      precision.disabled = fp32Only;
      const remove = row.querySelector("button");
      remove.disabled = roster.children.length === 1;
      remove.setAttribute("aria-label", `Remove client ${index + 1}`);
    });
    $("tcp-roster-count").textContent = `${roster.children.length} of ${options.max_clients} local clients`;
    add.disabled = roster.children.length >= options.max_clients;
  }

  function loadConfig(config) {
    modeField.value = config.mode || "local";
    setValues(serverFields, config.server);
    roster.replaceChildren();
    (config.clients || []).forEach(addClient);
    syncFields();
  }

  function receive(event) {
    if (event.event === "listening") address = `${event.host}:${event.port}`;
    if (event.event === "registered") {
      clientIds.set(String(event.client_id), event.device);
      if (!devices.has(event.device)) {
        devices.set(event.device, {
          rank: event.rank, status: "Registered", uploads: 0, job: 0, step: 0, steps: event.steps,
        });
      }
    }
    const device = devices.get(event.device || clientIds.get(String(event.client)));
    if (device) {
      if (event.event === "registered") Object.assign(device, { status: "Registered", rank: event.rank });
      if (event.event === "client-start" || event.event === "client-step") {
        Object.assign(device, { job: event.attempt + 1, step: event.step, steps: event.steps, status: "Training" });
      }
      if (event.event === "client-upload") {
        device.uploads += 1;
        device.status = "Uploaded";
      }
      if (event.event === "result" && ["dropped", "client-error", "expired", "invalid", "timed-out", "disconnected"].includes(event.status)) {
        device.status = event.status.replaceAll("-", " ");
      }
    }
    if (["initial", "commit", "tick", "validation", "final"].includes(event.event) && Number.isInteger(event.version)) {
      version = Math.max(version ?? 0, event.version);
    }
    if (event.version === version) {
      if (Number.isFinite(event.fixture_mse)) metric = `Validation MSE ${shortNumber(event.fixture_mse, 5)}`;
      const perplexity = event.global_perplexity ?? event.synthetic_perplexity;
      if (Number.isFinite(perplexity)) metric = `Perplexity ${shortNumber(perplexity, 2)}`;
    }
  }

  function render() {
    const running = active === "local-tcp";
    const status = run?.status || "idle";
    $("tcp-fields").disabled = busy || running || !options;
    start.disabled = busy || !connected || !!active;
    stop.hidden = !running;
    stop.disabled = busy || !connected || status === "stopping";
    $("tcp-busy").hidden = !active || running;
    const message = connectionError || actionError || run?.error || "";
    $("tcp-error").textContent = message;
    $("tcp-error").hidden = !message;
    $("tcp-status").textContent = status[0].toUpperCase() + status.slice(1);
    $("tcp-address").textContent = address || "Server address pending";
    const expected = modeField.value === "remote" ? Number(serverField("client-count").value) : roster.children.length;
    $("tcp-registered").textContent = run ? `${clientIds.size} / ${expected || "—"}` : "—";
    $("tcp-uploads").textContent = run ? [...devices.values()].reduce((sum, device) => sum + device.uploads, 0) : "—";
    $("tcp-version").textContent = version == null ? "—" : `v${version}`;
    $("tcp-validation").textContent = metric || "Waiting for evaluation";
    $("tcp-progress").hidden = $("tcp-output").hidden = !run;
    if (!run) return;
    $("tcp-run-id").textContent = run.id;
    const artifact = $("tcp-artifact");
    artifact.hidden = !run.checkpoint && !run.llama_adapter_path;
    artifact.textContent = run.llama_adapter_path ? `NPZ and GGUF adapters saved in ${run.llama_adapter_path}`
      : `Checkpoint saved to ${run.checkpoint_path}`;
    $("tcp-client-status").replaceChildren(...[...devices].map(([id, device]) => {
      const row = make("tr");
      const name = make("th", "", id);
      name.scope = "row";
      row.append(name);
      const state = status === "stopped" ? "Stopped" : status === "failed" ? "Ended" : device.status;
      for (const value of [device.rank, device.job ? `#${device.job} · ${device.step}/${device.steps}` : "—", device.uploads, state]) {
        row.insertCell().textContent = value;
      }
      return row;
    }));
    const log = $("tcp-log");
    const lines = logs.join("\n") || "Waiting for process output.";
    if (log.textContent !== lines) {
      const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 24;
      log.textContent = lines;
      if (atEnd) log.scrollTop = log.scrollHeight;
    }
  }

  async function refresh() {
    try {
      if (!options) {
        options = await request(api + "options");
        serverField("model").replaceChildren(...Object.entries(options.models).map(([key, name]) => new Option(name, key)));
        serverField("method").replaceChildren(...options.methods.map(method => new Option(methods[method], method)));
        loadConfig(options);
      }
      const query = new URLSearchParams({ run: run?.id || "", events: eventCursor, logs: logCursor });
      const update = await request(`${api}run?${query}`);
      if (run?.id !== update.run?.id) {
        eventCursor = logCursor = 0;
        logs = [];
        address = version = metric = undefined;
        actionError = "";
        devices.clear();
        clientIds.clear();
        if (update.run) {
          loadConfig(update.run.settings);
          for (const client of update.run.settings.clients) {
            devices.set(client.id, { rank: client.rank, status: "Waiting", uploads: 0 });
          }
        }
      }
      run = update.run;
      active = update.active;
      for (const event of update.events) receive(event);
      eventCursor += update.events.length;
      logCursor += update.logs.length;
      logs = logs.concat(update.logs).slice(-250);
      connected = true;
      connectionError = "";
    } catch (error) {
      connected = false;
      connectionError = error.message;
    }
    render();
  }

  async function poll() {
    if (view.hidden || busy || pending) return;
    pending = refresh();
    try {
      await pending;
    } finally {
      pending = undefined;
    }
  }

  async function action(path, body) {
    if (busy) return;
    busy = true;
    actionError = "";
    render();
    try {
      await pending;
      await request(api + path, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      await refresh();
    } catch (error) {
      actionError = error.message;
    } finally {
      busy = false;
      render();
    }
  }

  add.addEventListener("click", () => {
    const ids = new Set([...roster.querySelectorAll('[name="id"]')].map(field => field.value));
    let index = 1;
    while (ids.has(`client-${index}`)) index++;
    const row = addClient({ ...options.client, id: `client-${index}` });
    syncFields();
    row.querySelector('[name="id"]').focus();
  });
  $("tcp-reset").addEventListener("click", () => loadConfig(options));
  serverField("model").addEventListener("change", syncFields);
  serverField("method").addEventListener("change", syncFields);
  modeField.addEventListener("change", syncFields);
  form.addEventListener("invalid", (event) => {
    const details = event.target.closest("details");
    if (details) details.open = true;
  }, true);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (start.disabled) return;
    const remote = modeField.value === "remote";
    action("run", {
      mode: modeField.value,
      server: readValues(serverFields),
      clients: remote ? [] : [...roster.children].map(readValues),
    });
  });
  stop.addEventListener("click", () => action("stop", {}));
  window.addEventListener("DOMContentLoaded", poll);
  window.addEventListener("hashchange", poll);
  setInterval(poll, 500);
})();
