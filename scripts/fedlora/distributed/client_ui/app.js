"use strict";

const form = document.querySelector("#settings");
const fields = document.querySelector("#fields");
const notice = document.querySelector("#form-error");
const start = document.querySelector("#start");
const stop = document.querySelector("#stop");
const badge = document.querySelector("#status");
const detail = document.querySelector("#detail");
const model = document.querySelector("#model");
const progress = document.querySelector("#progress");
const events = document.querySelector("#events");
const clock = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const active = new Set(["connecting", "loading", "waiting", "training", "uploading", "stopping"]);
const labels = {
  idle: "Idle", connecting: "Connecting", loading: "Loading model", waiting: "Waiting for job",
  training: "Training", uploading: "Uploading", stopping: "Stopping",
  completed: "Completed", stopped: "Stopped", failed: "Failed",
};
const descriptions = {
  idle: "Start the client to see its progress.",
  connecting: "Registering with the training server.",
  loading: "Connected. Preparing the local training backend.",
  waiting: "Waiting for the server to send a job or finish.",
  training: "Running local optimizer steps.",
  uploading: "Sending the local adapter to the server.",
  stopping: "Stopping at the next safe point.",
  completed: "This client run has ended.",
  stopped: "The client has stopped. Start again when a server is accepting clients.",
};
let snapshot;
let sending = false;
let read = false;
let online = false;
let action = 0;
let lastLog = "";

function message(value) {
  notice.textContent = value;
  notice.hidden = !value;
}

function controls() {
  const running = snapshot && active.has(snapshot.status);
  fields.disabled = !online || sending || Boolean(running);
  start.disabled = fields.disabled;
  stop.disabled = !online || sending || !running || snapshot.status === "stopping";
}

function eventText(row) {
  switch (row.event) {
    case "start": return `Connecting to ${row.host}:${row.port}`;
    case "connected": return `Registered as ${row.device}`;
    case "ready": return "Local training backend ready";
    case "progress": return row.step ? `Job ${row.attempt + 1} · Step ${row.step} of ${row.steps}`
      : `Started job ${row.attempt + 1} from adapter v${row.version}`;
    case "upload": return row.server === "ack"
      ? `Upload acknowledged · ${(row.bytes / 1024).toLocaleString(undefined, { maximumFractionDigits: 1 })} KiB`
      : `Upload response: ${row.server}`;
    case "client-error": return `Job ${row.attempt + 1} error: ${row.reason}`;
    case "dropped": return `Job ${row.attempt + 1} upload skipped`;
    case "stopping": return "Stop requested";
    case "stopped": return "Client stopped";
    case "completed": return "Client run ended";
    case "failed": return row.reason || "Client failed";
    default: return row.event;
  }
}

function render(data) {
  if (!snapshot) {
    for (const [key, value] of Object.entries(data.settings)) {
      form.elements.namedItem(key).value = value;
    }
  }
  snapshot = data;
  online = true;
  if (badge.dataset.state !== data.status) {
    badge.dataset.state = data.status;
    badge.textContent = labels[data.status];
  }
  detail.textContent = data.error || descriptions[data.status] || "";
  model.textContent = data.model || "";
  model.hidden = !data.model;
  const job = data.progress;
  document.querySelector("#job").textContent = job ? `#${job.attempt + 1}` : "—";
  document.querySelector("#step").textContent = job ? `${job.step} / ${job.steps}` : "—";
  document.querySelector("#uploads").textContent = data.uploads;
  progress.max = job ? job.steps : 1;
  progress.value = job ? job.step : 0;

  const signature = JSON.stringify(data.events);
  if (signature !== lastLog) {
    lastLog = signature;
    document.querySelector("#empty").hidden = data.events.length > 0;
    const follow = events.scrollHeight - events.scrollTop - events.clientHeight < 24;
    const items = data.events.map(row => {
      const item = document.createElement("li");
      const timestamp = document.createElement("time");
      const at = new Date(row.at * 1000);
      timestamp.dateTime = at.toISOString();
      timestamp.textContent = clock.format(at);
      const text = document.createElement("span");
      text.textContent = eventText(row);
      item.append(timestamp, text);
      return item;
    });
    events.replaceChildren(...items);
    if (follow) events.scrollTop = events.scrollHeight;
  }
  controls();
}

async function request(path, data) {
  const options = { signal: AbortSignal.timeout(8000) };
  if (data !== undefined) Object.assign(options, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
  });
  const response = await fetch(path, options);
  if (!response.headers.get("Content-Type")?.includes("application/json")) {
    throw new Error(`Client UI request failed (HTTP ${response.status}).`);
  }
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "The request failed.");
  return body;
}

async function refresh() {
  if (sending || read) return;
  const precedingAction = action;
  read = true;
  try {
    const data = await request("/api/client");
    if (!sending && precedingAction === action) render(data);
  } catch {
    if (sending || precedingAction !== action) return;
    online = false;
    badge.dataset.state = "offline";
    badge.textContent = "UI disconnected";
    detail.textContent = "Check that the client UI is running. This page will retry.";
    controls();
  } finally {
    read = false;
  }
}

async function act(path, data) {
  action++;
  sending = true;
  controls();
  message("");
  try {
    render(await request(path, data));
  } catch (error) {
    message(error.message);
  } finally {
    sending = false;
    controls();
    refresh();
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  if (start.disabled) return;
  const data = Object.fromEntries(new FormData(form));
  for (const key of ["port", "rank", "steps"]) data[key] = Number(data[key]);
  act("/api/start", data);
});
stop.addEventListener("click", () => act("/api/stop", {}));
refresh();
setInterval(refresh, 850);
