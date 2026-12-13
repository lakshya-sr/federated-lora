"use strict";

const $ = (id) => document.getElementById(id);

const methods = {
  compact: "Compact SVD", dense: "Dense SVD", fedit: "FedIT", "fedit-padded": "Padded FedIT",
  "ffa-lora": "FFA-LoRA", flora: "FLoRA", flexlora: "FlexLoRA", auto: "Auto",
};

function make(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function setBadge(el, title, tone) {
  el.className = `badge ${tone}`;
  el.replaceChildren(make("i"), document.createTextNode(title));
}

const shortNumber = (n, digits = 3) => Number.isFinite(n)
  ? n.toLocaleString(undefined, { maximumFractionDigits: digits }) : "—";

function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 1) return `${shortNumber(seconds * 1000, 1)} ms`;
  if (seconds < 60) return `${shortNumber(seconds, 1)} s`;
  return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
}

function showChatCatalogNotice(message, placeholder, retry) {
  $("chat-catalog-notice").hidden = !message;
  $("chat-catalog-message").textContent = message;
  $("retry-models").hidden = !retry;
  if (placeholder) {
    $("chat-model").replaceChildren(new Option(placeholder, ""));
    $("chat-model").disabled = true;
  }
}

async function request(path, options) {
  const response = await fetch(path, { signal: AbortSignal.timeout(8000), ...options });
  const json = response.headers.get("Content-Type")?.includes("application/json");
  if (!response.ok || !json) {
    const result = json ? await response.json() : {};
    throw Object.assign(new Error(result.error || `Dashboard request failed (HTTP ${response.status}).`), { status: response.status });
  }
  return response.json();
}
