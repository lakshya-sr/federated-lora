"use strict";

const chatForm = $("chat-form");
const chatPrompt = $("chat-prompt");
const chatSelect = $("chat-model");
const chatTokenLimit = $("chat-tokens");
const chatTemperature = $("chat-temperature");
const chatMode = $("chat-mode");
const chatStrength = $("chat-strength");
let chatModels = [];
let chatHistory = [];
let chatReady = false;
let chatRequest = 0;
let chatController = null;
let describedChatModel = null;

const examples = {
  story: [
    ["Little fox", "Once upon a time, a little fox found a"],
    ["Hidden door", "One day, Mia found a small blue door in the garden. She"],
    ["Robot friend", "There once was a tiny robot who wanted to make a friend."],
  ],
  instruction: [
    ["Forest animals", "Name two animals that live in a forest."],
    ["Rainy-day story", "Write a short story about a rainy day."],
    ["Colors", "List three colors."],
  ],
};

function selectedChatModel() {
  return chatModels.find((model) => model.id === chatSelect.value);
}

function modelLabel(model) {
  return model.run_id ? `${model.name} · v${model.version} · ${methods[model.method] || model.method}` : `${model.name} · pretrained`;
}

function chatError(message = "") {
  $("chat-error").textContent = message;
  $("chat-error").hidden = !message;
}

function chatControls() {
  const active = Boolean(chatController);
  const model = selectedChatModel();
  $("send-chat").hidden = active;
  $("send-chat").disabled = !chatReady || !model || !chatPrompt.value.trim();
  $("stop-chat").hidden = !active;
  $("new-chat").disabled = active;
  chatSelect.disabled = active || !chatModels.length;
  chatTokenLimit.readOnly = active;
  chatTemperature.readOnly = active;
  chatMode.disabled = active || !model?.dolly;
  chatStrength.disabled = active || !model?.run_id;
  if (!active) setBadge($("chat-state"), chatReady ? "Ready" : "Unavailable", chatReady ? "good" : "neutral");
}

function describeChatModel() {
  const model = selectedChatModel();
  if (!model) return;
  if (model.id !== describedChatModel) {
    chatMode.value = "story";
    chatStrength.value = Math.round((model.adapter_strength ?? 0.25) * 100);
    describedChatModel = model.id;
  }
  $("chat-mode-field").hidden = !model.dolly;
  $("chat-strength-field").hidden = !model.run_id;
  updateChatStrength();
  $("chat-model-title").textContent = model.name;
  $("chat-model-caption").textContent = model.run_id ? `Global adapter v${model.version} · ${methods[model.method] || model.method}` : "Pretrained backbone";
  $("chat-model-info").textContent = model.run_id ? `Run ${model.run_id}` : "Original weights before federated training.";
  setBadge($("chat-source"), model.run_id ? "Federated checkpoint" : "Pretrained", model.run_id ? "info" : "neutral");
  $("chat-context").textContent = `Local CPU · ${model.context} context tokens`;
  chatTokenLimit.max = Math.min(128, Math.floor(model.context / 2));
  if (Number(chatTokenLimit.value) > Number(chatTokenLimit.max)) chatTokenLimit.value = chatTokenLimit.max;
  updatePromptExamples();
  chatControls();
}

function updateChatStrength() {
  $("chat-strength-value").textContent = `${chatStrength.value}%`;
}

function updatePromptExamples() {
  const instruction = chatMode.value === "dolly";
  $("chat-hint").textContent = instruction
    ? "Send a short instruction to this Dolly-trained adapter."
    : "Start a story and see how the model continues it.";
  $("chat-examples").replaceChildren(...examples[instruction ? "instruction" : "story"].map(([label, text]) => {
    const button = make("button", "button ghost small", label);
    button.type = "button";
    button.addEventListener("click", () => {
      chatPrompt.value = text;
      chatControls();
      chatPrompt.focus();
    });
    return button;
  }));
}

async function refreshChatModels(runId) {
  const requestId = ++chatRequest;
  $("retry-models").disabled = true;
  try {
    const options = await request("/api/chat/models");
    if (requestId !== chatRequest) return;
    const previousSource = chatSelect.value;
    if (!Array.isArray(options.models)) throw new Error("Invalid model catalog response.");
    chatModels = options.models;
    chatReady = options.ready && chatModels.length > 0;
    if (!chatModels.length) {
      showChatCatalogNotice("No text models were reported by the dashboard.", "No text models", true);
      chatControls();
      return;
    }
    const checkpoints = chatModels.filter((model) => model.run_id);
    const baseModels = chatModels.filter((model) => !model.run_id);
    const groups = [["Federated runs", checkpoints], ["Pretrained", baseModels]].filter(([, models]) => models.length);
    chatSelect.replaceChildren(...groups.map(([label, models]) => {
      const group = make("optgroup");
      group.label = label;
      for (const model of models) {
        const date = model.run_id ? ` · ${model.run_id.replace(/-[a-f0-9]{6}$/, "")}` : "";
        group.append(new Option(modelLabel(model) + date, model.id));
      }
      return group;
    }));
    chatSelect.value = checkpoints.find((model) => model.run_id === runId)?.id
      || (runId === "latest" ? checkpoints[0]?.id : undefined)
      || chatModels.find((model) => model.id === previousSource)?.id
      || baseModels[0]?.id;
    describeChatModel();
    const missing = options.missing?.join(", ");
    const setup = `${missing ? `Missing packages: ${missing}. ` : ""}Install the training extra with python -m pip install -e './scripts[training]'.`;
    showChatCatalogNotice(chatReady ? "" : setup, null, !chatReady);
  } catch (error) {
    if (requestId !== chatRequest) return;
    chatReady = false;
    chatModels = [];
    const message = error.status === 404
      ? "This dashboard process lacks the Chat API. Restart it, then reload this page."
      : error.name === "TimeoutError" ? "The model catalog timed out. Retry or check the inference log."
        : `Could not load chat models. ${error.message}`;
    showChatCatalogNotice(message, "Models unavailable", true);
    chatControls();
  } finally {
    if (requestId === chatRequest) $("retry-models").disabled = false;
  }
}

function chatTurn(role, title, content) {
  const element = make("div", `chat-turn ${role}`);
  const text = make("p", "", content);
  const stats = make("small");
  element.append(make("strong", "", title), text);
  if (role === "assistant") element.append(stats);
  $("chat-turns").append(element);
  $("chat-empty").hidden = true;
  return { text, stats };
}

function scrollChat() {
  const messages = $("chat-messages");
  messages.scrollTop = messages.scrollHeight;
}

function chatPayload(model, prompt) {
  const messages = [...chatHistory.slice(-16), { role: "user", text: prompt }];
  const encode = () => JSON.stringify({
    model: model.id, messages, max_tokens: Number(chatTokenLimit.value), temperature: Number(chatTemperature.value),
    prompt_mode: model.dolly ? chatMode.value : "story",
    adapter_strength: model.run_id ? Number(chatStrength.value) / 100 : 0,
  });
  const encoder = new TextEncoder();
  while (messages.length > 1 && encoder.encode(encode()).length > 16384) messages.splice(0, 2);
  return encode();
}

async function readChatStream(response, update) {
  const contentType = response.headers.get("Content-Type") || "";
  if (!response.ok || !contentType.includes("application/x-ndjson")) {
    const body = contentType.includes("application/json") ? await response.json() : {};
    throw new Error(body.error || `Model request failed (HTTP ${response.status}).`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) update(JSON.parse(line));
    }
  } finally {
    reader.releaseLock();
  }
}

async function sendChat(event) {
  event.preventDefault();
  const model = selectedChatModel();
  const prompt = chatPrompt.value.trim();
  if (!chatReady || !model || !prompt || chatController) return;
  const payload = chatPayload(model, prompt);
  if (new TextEncoder().encode(payload).length > 16384) {
    chatError("Shorten the message before sending.");
    return;
  }

  chatError();
  chatPrompt.value = "";
  chatTurn("user", "You", prompt);
  const title = model.run_id ? `${modelLabel(model)} · ${chatStrength.value}%` : modelLabel(model);
  const assistant = chatTurn("assistant", title, "Loading model…");
  assistant.text.classList.add("pending");
  chatController = new AbortController();
  chatControls();
  setBadge($("chat-state"), "Loading model", "info");
  scrollChat();

  let answer = "";
  let completed = false;
  let stopped = false;
  try {
    const response = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: chatController.signal,
      body: payload,
    });
    await readChatStream(response, (update) => {
      if (update.type === "error") throw new Error(update.message);
      if (update.type === "start") {
        setBadge($("chat-state"), "Generating", "running");
        assistant.text.textContent = "Generating…";
      }
      if (update.type === "text") {
        answer = update.text.trimStart();
        if (answer) {
          assistant.text.classList.remove("pending");
          assistant.text.textContent = answer;
        }
        assistant.stats.textContent = `${update.tokens} tokens`;
      }
      if (update.type === "done") {
        completed = true;
        assistant.stats.textContent = `${update.tokens} tokens · ${duration(update.seconds)}`;
        if (!answer) assistant.text.textContent = "The model ended its reply without producing text.";
      }
      scrollChat();
    });
    if (!completed) throw new Error("The response ended before generation finished.");
  } catch (error) {
    if (error.name === "AbortError") {
      stopped = true;
      if (!answer) assistant.text.textContent = "Response stopped.";
      assistant.stats.textContent = "Stopped";
    } else {
      if (!answer) assistant.text.textContent = "No response.";
      if (!chatPrompt.value) chatPrompt.value = prompt;
      chatError(error.message);
    }
  } finally {
    assistant.text.classList.remove("pending");
    if ((completed || stopped) && answer.trim()) {
      chatHistory.push({ role: "user", text: prompt }, { role: "assistant", text: answer.trim().slice(0, 3000) });
    }
    chatController.abort();
    chatController = null;
    chatControls();
    scrollChat();
  }
}

chatForm.addEventListener("submit", sendChat);
chatPrompt.addEventListener("input", chatControls);
chatPrompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("send-chat").disabled && !chatController) chatForm.requestSubmit();
  }
});
chatSelect.addEventListener("change", describeChatModel);
chatMode.addEventListener("change", updatePromptExamples);
chatStrength.addEventListener("input", updateChatStrength);
$("retry-models").addEventListener("click", () => refreshChatModels());
$("stop-chat").addEventListener("click", () => chatController?.abort());
$("new-chat").addEventListener("click", () => {
  chatHistory = [];
  $("chat-turns").replaceChildren();
  $("chat-empty").hidden = false;
  chatPrompt.value = "";
  if (chatReady) chatError();
  chatControls();
  chatPrompt.focus();
});
