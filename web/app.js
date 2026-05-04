const engineSelect = document.querySelector("#engineSelect");
const voiceSelect = document.querySelector("#voiceSelect");
const ttsLanguage = document.querySelector("#ttsLanguage");
const instruct = document.querySelector("#instruct");
const speed = document.querySelector("#speed");
const temperature = document.querySelector("#temperature");
const topP = document.querySelector("#topP");
const topK = document.querySelector("#topK");
const repetitionPenalty = document.querySelector("#repetitionPenalty");
const doSample = document.querySelector("#doSample");
const ttsText = document.querySelector("#ttsText");
const startButton = document.querySelector("#startButton");
const stopButton = document.querySelector("#stopButton");
const clearButton = document.querySelector("#clearButton");
const streamOutput = document.querySelector("#streamOutput");
const player = document.querySelector("#player");
const segmentRows = document.querySelector("#segmentRows");
const queueSummary = document.querySelector("#queueSummary");
const engineStatus = document.querySelector("#engineStatus");

const stageMetric = document.querySelector("#stageMetric");
const firstAudioMetric = document.querySelector("#firstAudioMetric");
const lastGenerationMetric = document.querySelector("#lastGenerationMetric");
const lastTokenMetric = document.querySelector("#lastTokenMetric");
const queueMetric = document.querySelector("#queueMetric");
const playingMetric = document.querySelector("#playingMetric");

const TOKEN_RATE_HZ = 12;
const TOKEN_MARGIN = 1.8;
const MIN_TOKENS = 32;
const MAX_TOKENS = 360;
const STREAM_INTERVAL_MS = 34;
const MAX_ZH_CHARS = 36;
const MAX_EN_WORDS = 18;
const PREBUFFER_SEGMENTS = 2;
const PREBUFFER_SECONDS = 3.0;

const endPunctuation = new Set(["\u3002", "\uff01", "\uff1f", "\uff1b", ".", "!", "?", ";"]);
const softPunctuation = new Set(["\uff0c", "\u3001", "\uff1a", ",", ":", "\n"]);
const sentencePunctuation = new Set([...endPunctuation, ...softPunctuation]);

let allEngines = [];
let allVoices = [];
let segments = [];
let generationQueue = [];
let streamTimer = 0;
let streamIndex = 0;
let streamBuffer = "";
let isStreaming = false;
let isGenerating = false;
let isPlaying = false;
let hasStartedPlayback = false;
let nextPlayIndex = 1;
let currentPlayingSegment = null;
let playbackToken = 0;
let activeRequest = null;
let runId = 0;
let runSettings = null;
let streamStartedAt = 0;
let firstAudioAt = 0;

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

async function loadRegistryData() {
  const [engineResponse, voiceResponse] = await Promise.all([
    fetch("/api/tts-engines"),
    fetch("/api/voices"),
  ]);
  const engineData = await engineResponse.json();
  const voiceData = await voiceResponse.json();
  allEngines = engineData.engines;
  allVoices = voiceData.voices;

  engineSelect.replaceChildren(
    ...allEngines.map((engine, index) => {
      const option = document.createElement("option");
      option.value = engine.id;
      option.textContent = `${index + 1}. ${engine.label} / ${engine.status}`;
      option.title = engine.description;
      return option;
    }),
  );
  const kokoro = allEngines.find((engine) => engine.id === "sherpa_kokoro_v1_1");
  if (kokoro) engineSelect.value = kokoro.id;
  refreshEngineControls();
}

function selectedEngine() {
  return allEngines.find((engine) => engine.id === engineSelect.value);
}

function selectedVoice() {
  return allVoices.find((voice) => voice.id === voiceSelect.value);
}

function refreshVoiceList() {
  const engine = selectedEngine();
  const previousVoiceId = voiceSelect.value;
  const voices = allVoices.filter((voice) => voice.engines.includes(engineSelect.value));
  voiceSelect.replaceChildren(
    ...voices.map((voice) => {
      const option = document.createElement("option");
      option.value = voice.id;
      option.textContent = `${voice.label} / ${voice.native_language}`;
      option.title = voice.description;
      return option;
    }),
  );
  if (voices.some((voice) => voice.id === previousVoiceId)) {
    voiceSelect.value = previousVoiceId;
  } else if (engine && voices.some((voice) => voice.id === engine.default_voice_id)) {
    voiceSelect.value = engine.default_voice_id;
  }
}

function refreshEngineControls() {
  refreshVoiceList();
  updateEngineStatus();
}

function updateEngineStatus() {
  const engine = selectedEngine();
  const status = engine?.status || "missing";
  const family = engine?.family || "candidate";
  const order = allEngines.findIndex((item) => item.id === engine?.id) + 1;
  engineStatus.textContent = engine
    ? `Model #${order}: ${status} / ${family}`
    : "Model status: missing";

  document.querySelectorAll(".sampling-field").forEach((node) => {
    node.hidden = !engine?.supports_sampling;
  });
  lastTokenMetric.textContent = engine?.supports_token_budget ? "--" : "n/a";
  startButton.disabled = status !== "installed";
}

function hasChinese(text) {
  return /[\u3400-\u9fff]/.test(text);
}

function countChineseChars(text) {
  return (text.match(/[\u3400-\u9fff]/g) || []).length;
}

function countWords(text) {
  return (text.match(/[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?/g) || []).length;
}

function trailingPause(text) {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  const last = trimmed.at(-1);
  if (endPunctuation.has(last)) return 0.35;
  if (softPunctuation.has(last)) return 0.15;
  return 0.1;
}

function estimateMaxTokens(text) {
  const zhChars = countChineseChars(text);
  const words = countWords(text);
  const pause = trailingPause(text);
  const estimatedSeconds = zhChars > 0
    ? Math.max(1.0, zhChars / 4.5 + pause)
    : Math.max(1.0, words / 2.4 + pause);
  return clamp(Math.ceil(estimatedSeconds * TOKEN_RATE_HZ * TOKEN_MARGIN), MIN_TOKENS, MAX_TOKENS);
}

function shouldForceSplit(text) {
  return hasChinese(text) ? countChineseChars(text) >= MAX_ZH_CHARS : countWords(text) >= MAX_EN_WORDS;
}

function shouldSplitBuffer(buffer, char) {
  if (!buffer.trim()) return false;
  if (sentencePunctuation.has(char)) return true;
  return shouldForceSplit(buffer);
}

function splitForcedBuffer(buffer) {
  const trimmed = buffer.trim();
  if (!trimmed) return ["", ""];

  let lastBreak = -1;
  for (let index = 0; index < trimmed.length; index += 1) {
    if (sentencePunctuation.has(trimmed[index])) lastBreak = index;
  }
  if (lastBreak >= 0 && lastBreak < trimmed.length - 1) {
    return [trimmed.slice(0, lastBreak + 1), trimmed.slice(lastBreak + 1)];
  }

  if (hasChinese(trimmed)) return [trimmed.slice(0, MAX_ZH_CHARS), trimmed.slice(MAX_ZH_CHARS)];

  const words = trimmed.split(/\s+/);
  if (words.length <= MAX_EN_WORDS) return [trimmed, ""];
  return [words.slice(0, MAX_EN_WORDS).join(" "), words.slice(MAX_EN_WORDS).join(" ")];
}

function setStage(value) {
  stageMetric.textContent = value;
}

function formatMs(value) {
  return Number.isFinite(value) ? `${Math.round(value)} ms` : "--";
}

function formatSeconds(value) {
  return Number.isFinite(value) ? `${value.toFixed(2)}s` : "--";
}

function formatValue(value) {
  if (value === null || value === undefined || value === "") return "n/a";
  return String(value);
}

function updateMetrics() {
  const waiting = generationQueue.length;
  const generated = segments.filter((segment) => ["ready", "playing", "done"].includes(segment.status)).length;
  const done = segments.filter((segment) => segment.status === "done").length;
  queueMetric.textContent = `${waiting} waiting`;
  queueSummary.textContent = `${segments.length} segments / ${generated} generated / ${done} done`;
  playingMetric.textContent = currentPlayingSegment ? `#${currentPlayingSegment.index}` : "--";
}

function updateSegmentRow(segment) {
  let row = segment.row;
  if (!row) {
    row = document.createElement("tr");
    row.innerHTML = `
      <td class="number"></td>
      <td class="model"></td>
      <td class="voice"></td>
      <td class="segment-text"></td>
      <td class="tokens"></td>
      <td class="generation"></td>
      <td class="audio"></td>
      <td class="rtf"></td>
      <td class="silence"></td>
      <td class="retry"></td>
      <td class="content-check"></td>
      <td class="status"></td>
    `;
    segmentRows.append(row);
    segment.row = row;
  }

  row.dataset.status = segment.status;
  row.querySelector(".number").textContent = segment.index;
  row.querySelector(".model").textContent = segment.engineLabel;
  row.querySelector(".voice").textContent = segment.voiceLabel;
  row.querySelector(".segment-text").textContent = segment.text;
  row.querySelector(".tokens").textContent = segment.budgetLabel;
  row.querySelector(".generation").textContent = segment.elapsedMs ? formatMs(segment.elapsedMs) : "--";
  row.querySelector(".audio").textContent = segment.durationS ? formatSeconds(segment.durationS) : "--";
  row.querySelector(".rtf").textContent = formatValue(segment.rtf);
  row.querySelector(".silence").textContent = formatValue(segment.silence);
  row.querySelector(".retry").textContent = formatValue(segment.retry);
  row.querySelector(".content-check").textContent = formatValue(segment.contentCheck);
  row.querySelector(".status").textContent = segment.status;
  updateMetrics();
}

function createSegment(text) {
  const cleanText = text.trim();
  if (!cleanText) return null;
  const settings = runSettings || readCurrentSettings();
  const maxNewTokens = estimateMaxTokens(cleanText);
  const segment = {
    id: crypto.randomUUID(),
    index: segments.length + 1,
    text: cleanText,
    engineId: settings.engineId,
    engineLabel: settings.engineLabel,
    voiceId: settings.voiceId,
    voiceLabel: settings.voiceLabel,
    usesTokenBudget: settings.supportsTokenBudget,
    maxNewTokens,
    budgetLabel: settings.supportsTokenBudget ? String(maxNewTokens) : "n/a",
    elapsedMs: 0,
    durationS: 0,
    rtf: null,
    silence: null,
    retry: null,
    contentCheck: null,
    audioUrl: "",
    status: "queued",
    row: null,
  };
  segments.push(segment);
  generationQueue.push(segment);
  updateSegmentRow(segment);
  processGenerationQueue();
  return segment;
}

function enqueueBuffer(force = false) {
  if (!streamBuffer.trim()) return;
  if (force) {
    while (streamBuffer.trim()) {
      const [chunk, rest] = splitForcedBuffer(streamBuffer);
      createSegment(chunk);
      streamBuffer = rest;
      if (!rest.trim()) break;
    }
    return;
  }
  createSegment(streamBuffer);
  streamBuffer = "";
}

function getGenerationPayload(segment) {
  const settings = runSettings || readCurrentSettings();
  return {
    text: segment.text,
    engine: segment.engineId,
    voice_id: segment.voiceId,
    language: settings.language,
    instruct: settings.instruct,
    speed: settings.speed,
    temperature: settings.temperature,
    top_p: settings.topP,
    top_k: settings.topK,
    repetition_penalty: settings.repetitionPenalty,
    max_new_tokens: segment.maxNewTokens,
    min_new_tokens: 0,
    do_sample: settings.doSample,
  };
}

function readCurrentSettings() {
  const engine = selectedEngine();
  const voice = selectedVoice();
  return {
    engineId: engine?.id || engineSelect.value,
    engineLabel: engine?.label || engineSelect.value,
    supportsTokenBudget: Boolean(engine?.supports_token_budget),
    language: ttsLanguage.value,
    voiceId: voice?.id || voiceSelect.value,
    voiceLabel: voice?.label || voiceSelect.value,
    instruct: instruct.value.trim(),
    speed: Number(speed.value),
    temperature: Number(temperature.value),
    topP: Number(topP.value),
    topK: Number.parseInt(topK.value, 10),
    repetitionPenalty: Number(repetitionPenalty.value),
    doSample: doSample.checked,
  };
}

function setControlsLocked(locked) {
  engineSelect.disabled = locked;
  voiceSelect.disabled = locked;
  ttsLanguage.disabled = locked;
  instruct.disabled = locked;
  speed.disabled = locked;
  temperature.disabled = locked;
  topP.disabled = locked;
  topK.disabled = locked;
  repetitionPenalty.disabled = locked;
  doSample.disabled = locked;
}

async function processGenerationQueue() {
  if (isGenerating || generationQueue.length === 0) return;

  const segment = generationQueue.shift();
  isGenerating = true;
  segment.status = "generating";
  updateSegmentRow(segment);
  setStage(`Generating #${segment.index}`);

  const currentRun = runId;
  activeRequest = new AbortController();

  try {
    const response = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getGenerationPayload(segment)),
      signal: activeRequest.signal,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "TTS failed");
    if (currentRun !== runId) return;

    segment.elapsedMs = data.elapsed_ms || 0;
    segment.durationS = data.duration_s || 0;
    segment.rtf = data.rtf;
    segment.silence = data.silence;
    segment.retry = data.retry;
    segment.contentCheck = data.content_check;
    segment.audioUrl = `${data.audio_url}?t=${Date.now()}`;
    segment.status = "ready";
    lastGenerationMetric.textContent = formatMs(segment.elapsedMs);
    lastTokenMetric.textContent = segment.budgetLabel;
    updateSegmentRow(segment);
    processPlaybackQueue();
  } catch (error) {
    if (currentRun !== runId || error.name === "AbortError") return;
    segment.status = "failed";
    segment.contentCheck = error.message;
    updateSegmentRow(segment);
    processPlaybackQueue();
    setStage(`Failed #${segment.index}`);
  } finally {
    if (currentRun === runId) {
      isGenerating = false;
      activeRequest = null;
      processGenerationQueue();
      updateDoneStage();
    }
  }
}

function processPlaybackQueue() {
  if (isPlaying) return;

  const segment = segments[nextPlayIndex - 1];
  if (!segment) return;

  if (segment.status === "failed" || segment.status === "skipped") {
    nextPlayIndex += 1;
    processPlaybackQueue();
    return;
  }
  if (segment.status !== "ready") return;
  if (!hasStartedPlayback && !isInitialBufferReady()) {
    setStage("Buffering");
    return;
  }

  hasStartedPlayback = true;
  isPlaying = true;
  currentPlayingSegment = segment;
  playbackToken += 1;
  const currentPlaybackToken = playbackToken;
  segment.status = "playing";
  updateSegmentRow(segment);
  setStage(`Playing #${segment.index}`);

  if (!firstAudioAt) {
    firstAudioAt = performance.now();
    firstAudioMetric.textContent = formatMs(firstAudioAt - streamStartedAt);
  }

  player.src = segment.audioUrl;
  player.play().catch((error) => {
    if (currentPlaybackToken !== playbackToken || currentPlayingSegment !== segment) return;
    segment.status = "failed";
    segment.contentCheck = error.message;
    isPlaying = false;
    currentPlayingSegment = null;
    nextPlayIndex += 1;
    updateSegmentRow(segment);
    processPlaybackQueue();
    updateDoneStage();
  });
}

function updateDoneStage() {
  if (isStreaming || isGenerating || isPlaying) return;
  if (generationQueue.length > 0) return;
  if (segments.length === 0) {
    setStage("Idle");
    setControlsLocked(false);
    updateEngineStatus();
    return;
  }
  if (nextPlayIndex > segments.length) {
    setStage("Done");
    setControlsLocked(false);
    updateEngineStatus();
  }
}

function isInitialBufferReady() {
  let readySegments = 0;
  let readySeconds = 0;
  for (let index = nextPlayIndex - 1; index < segments.length; index += 1) {
    const segment = segments[index];
    if (!segment || segment.status !== "ready") break;
    readySegments += 1;
    readySeconds += segment.durationS || 0;
  }
  if (readySegments >= PREBUFFER_SEGMENTS) return true;
  if (readySeconds >= PREBUFFER_SECONDS) return true;
  return !isStreaming && !isGenerating && generationQueue.length === 0;
}

player.addEventListener("ended", () => {
  const current = currentPlayingSegment;
  if (!current) return;
  current.status = "done";
  updateSegmentRow(current);
  isPlaying = false;
  currentPlayingSegment = null;
  playbackToken += 1;
  nextPlayIndex += 1;
  const nextDelay = /[\u3002\uff01\uff1f\uff1b.!?;]$/.test(current.text) ? 40 : 0;
  window.setTimeout(() => {
    processPlaybackQueue();
    updateDoneStage();
  }, nextDelay);
});

function streamTick() {
  const text = ttsText.value;
  if (streamIndex >= text.length) {
    window.clearInterval(streamTimer);
    streamTimer = 0;
    isStreaming = false;
    enqueueBuffer(true);
    processPlaybackQueue();
    setStage(isGenerating || isPlaying || nextPlayIndex <= segments.length ? "Draining" : "Done");
    startButton.disabled = false;
    stopButton.disabled = false;
    if (!isGenerating && !isPlaying && nextPlayIndex > segments.length) setControlsLocked(false);
    return;
  }

  const char = text[streamIndex];
  streamIndex += 1;
  streamBuffer += char;
  streamOutput.textContent += char;
  streamOutput.scrollTop = streamOutput.scrollHeight;

  if (shouldSplitBuffer(streamBuffer, char)) {
    enqueueBuffer(shouldForceSplit(streamBuffer) && !sentencePunctuation.has(char));
  }
}

function resetRuntime(clearText = false) {
  runId += 1;
  window.clearInterval(streamTimer);
  streamTimer = 0;
  streamIndex = 0;
  streamBuffer = "";
  isStreaming = false;
  isGenerating = false;
  isPlaying = false;
  hasStartedPlayback = false;
  nextPlayIndex = 1;
  currentPlayingSegment = null;
  playbackToken += 1;
  runSettings = null;
  firstAudioAt = 0;
  activeRequest?.abort();
  activeRequest = null;
  player.pause();
  player.removeAttribute("src");
  player.load();
  segments = [];
  generationQueue = [];
  segmentRows.replaceChildren();
  streamOutput.textContent = "";
  if (clearText) ttsText.value = "";
  firstAudioMetric.textContent = "--";
  lastGenerationMetric.textContent = "--";
  lastTokenMetric.textContent = "--";
  playingMetric.textContent = "--";
  setStage("Idle");
  startButton.disabled = false;
  stopButton.disabled = true;
  setControlsLocked(false);
  updateEngineStatus();
  updateMetrics();
}

function releaseBackendResources() {
  fetch("/api/release", {
    method: "POST",
    keepalive: true,
  }).catch(() => {});
}

startButton.addEventListener("click", () => {
  const engine = selectedEngine();
  const text = ttsText.value.trim();
  if (!text || engine?.status !== "installed") return;
  resetRuntime(false);
  runId += 1;
  runSettings = readCurrentSettings();
  streamStartedAt = performance.now();
  isStreaming = true;
  startButton.disabled = true;
  stopButton.disabled = false;
  setControlsLocked(true);
  setStage("Streaming text");
  streamTimer = window.setInterval(streamTick, STREAM_INTERVAL_MS);
});

stopButton.addEventListener("click", () => {
  resetRuntime(false);
  releaseBackendResources();
});

clearButton.addEventListener("click", () => {
  resetRuntime(true);
  releaseBackendResources();
});

engineSelect.addEventListener("change", refreshEngineControls);

loadRegistryData().catch((error) => {
  setStage(error.message);
});

doSample.checked = false;
