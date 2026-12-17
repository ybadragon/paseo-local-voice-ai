// Local OpenAI-compatible STT proxy for Paseo Voice Mode:
// Paseo WAV audio -> CPU speaker guard (CAM++ + TitaNet-Large) -> custom Whisper (whisper-server) -> local Qwen3-1.7B turn gate -> { text }.
// Usage: node server.mjs
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn, execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import {
  ASSISTANT_NAME,
  WHISPER_PROMPT,
  TURN_Q,
  COMPACT_TURN_Q,
  cleanTranscript,
  isRepetitionLoop,
  inferActiveListener,
  applyDecisionRule,
} from "./gate.mjs";
import {
  extractSpeakerEmbedding,
  loadVoiceprint,
  saveVoiceprint,
  scoreAgainstVoiceprint,
  DEFAULT_VOICEPRINT_PATH,
} from "./speaker.mjs";

const require = createRequire(import.meta.url);

const ROOT = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const VISION_ROOT = process.env.VISION_TEST_DIR || path.join(os.homedir(), "vision-test");

function findFirstExisting(paths) {
  for (const p of paths) {
    if (p && fs.existsSync(p)) return p;
  }
  return null;
}

function resolveWhisperBin() {
  if (process.env.WHISPER_BIN) return process.env.WHISPER_BIN;
  const binName = process.platform === "win32" ? "whisper-server.exe" : "whisper-server";
  const localHit = findFirstExisting([
    path.join(ROOT, "bin", binName),
    path.join(VISION_ROOT, "whisper", "Release", binName),
  ]);
  if (localHit) return localHit;
  // Fall back to whisper-server on PATH (e.g., brew install whisper-cpp on macOS, apt/cmake on Linux)
  return binName;
}

function resolveWhisperModel() {
  if (process.env.PASEO_WHISPER_MODEL) return process.env.PASEO_WHISPER_MODEL;
  if (process.env.WHISPER_MODEL) return process.env.WHISPER_MODEL;
  return (
    findFirstExisting([
      path.join(ROOT, "models", "whisper", "ggml-large-v3-turbo-paseo-q8_0.bin"),
      path.join(VISION_ROOT, "models", "whisper", "ggml-large-v3-turbo-paseo-q8_0.bin"),
      path.join(ROOT, "models", "whisper", "ggml-large-v3-turbo-q8_0.bin"),
      path.join(VISION_ROOT, "models", "whisper", "ggml-large-v3-turbo-q8_0.bin"),
    ]) || path.join(ROOT, "models", "whisper", "ggml-large-v3-turbo-paseo-q8_0.bin")
  );
}

const PORT = Number(process.env.PASEO_JEV_STT_PORT || 8093);
const WHISPER_PORT = Number(process.env.WHISPER_PORT || 8092);
const WHISPER_BIN = resolveWhisperBin();
const WHISPER_MODEL = resolveWhisperModel();
const BUFFER_TTL_MS = Number(process.env.BUFFER_TTL_MS || 15_000);
const WHISPER_IDLE_MS = Number(process.env.WHISPER_IDLE_MS || 3 * 60 * 1000);
const STT_ENGINE = process.env.STT_ENGINE || "hybrid"; // "hybrid" | "whisper" | "parakeet"
const SPEAKER_GUARD = process.env.SPEAKER_GUARD !== "false";
const MAX_REJECTED_CLIPS = Number(process.env.MAX_REJECTED_CLIPS ?? 20);
const REJECTED_DIR = path.join(ROOT, "rejected-clips");
const GATE_FAIL_OPEN = (process.env.PASEO_GATE_FAIL_OPEN ?? process.env.JEV_FAIL_OPEN) !== "false";
// 100% local default gate: distilled Qwen3-1.7B (71/73 accuracy, 0.72s wakeup after 3-min silence, ~25-30ms)
// with automatic background lazy-start if Docker/WSL container is stopped (no cloud fallback).
const LOCAL_GATE_URL = process.env.PASEO_LOCAL_GATE_URL || "http://127.0.0.1:8094/v1/systemone";
const LOCAL_GATE_HEALTH_URL = LOCAL_GATE_URL.replace(/\/v1\/systemone$/, "/health");
const LOCAL_GATE_UNLOAD_URL = LOCAL_GATE_URL.replace(/\/v1\/systemone$/, "/unload");
const LOCAL_GATE_LAUNCHER = path.join(ROOT, "tuning", "distill", "local_qwen_gate.ps1");
const GATE_URL = process.env.PASEO_GATE_URL || LOCAL_GATE_URL;
const GATE_MODEL = process.env.PASEO_GATE_MODEL || "qwen3-1.7b-lora";
const GATE_PROMPT_MODE = process.env.PASEO_GATE_PROMPT || "prod"; // "prod" | "compact"
const GATE_QUESTION = GATE_PROMPT_MODE === "compact" ? COMPACT_TURN_Q : TURN_Q;
let lastLocalGateStartAttempt = 0;

function ensureLocalGateStarted() {
  if (process.platform !== "win32") return;
  if (GATE_URL !== LOCAL_GATE_URL || !fs.existsSync(LOCAL_GATE_LAUNCHER)) return;
  const now = Date.now();
  if (now - lastLocalGateStartAttempt < 60_000) return;
  lastLocalGateStartAttempt = now;
  logLine("info", "[gate] lazy-starting local Qwen3-1.7B gate server in background...");
  try {
    const child = spawn(
      "powershell.exe",
      ["-NoProfile", "-WindowStyle", "Hidden", "-File", LOCAL_GATE_LAUNCHER, "-Action", "start"],
      { detached: true, stdio: "ignore", windowsHide: true },
    );
    child.unref();
  } catch (err) {
    logLine("error", `[gate] failed spawning local gate launcher: ${err.message}`);
  }
}

async function isLocalGateUp() {
  try {
    const r = await fetch(LOCAL_GATE_HEALTH_URL, { signal: AbortSignal.timeout(600) });
    return r.ok;
  } catch {
    return false;
  }
}

function logLine(level, msg) {
  const line = `${new Date().toISOString()} [${level}] ${msg}`;
  if (level === "error") console.error(line);
  else console.log(line);
  try {
    fs.appendFileSync(path.join(ROOT, "server.log"), line + "\n");
  } catch {}
}

const PASEO_DAEMON_LOG = process.env.PASEO_DAEMON_LOG || path.join(os.homedir(), ".paseo", "daemon.log");

// Read up to the last 32KB of Paseo's daemon.log to find the assistant's most recent speak text
// (within the last 2 minutes) so the turn gate has real conversational context for short/no-name replies.
function getLastAssistantReply(maxAgeMs = 120_000) {
  try {
    if (!fs.existsSync(PASEO_DAEMON_LOG)) return undefined;
    const stat = fs.statSync(PASEO_DAEMON_LOG);
    const readSize = Math.min(32 * 1024, stat.size);
    if (readSize <= 0) return undefined;
    const fd = fs.openSync(PASEO_DAEMON_LOG, "r");
    const buf = Buffer.alloc(readSize);
    fs.readSync(fd, buf, 0, readSize, stat.size - readSize);
    fs.closeSync(fd);
    const lines = buf.toString("utf8").split(/\r?\n/);
    const now = Date.now();
    for (let i = lines.length - 1; i >= 0; i--) {
      const line = lines[i];
      if (!line.includes("Voice speak tool call received by session handler")) continue;
      try {
        const entry = JSON.parse(line);
        if (typeof entry.time === "number" && now - entry.time > maxAgeMs) return undefined;
        if (typeof entry.preview === "string" && entry.preview.trim()) {
          return entry.preview.trim();
        }
      } catch {}
    }
  } catch {}
  return undefined;
}

let whisperProc = null;
let whisperReady = null;
let whisperIdleTimer = null;

function scheduleWhisperIdleUnload() {
  if (whisperIdleTimer) clearTimeout(whisperIdleTimer);
  if (WHISPER_IDLE_MS <= 0) return;
  whisperIdleTimer = setTimeout(() => {
    whisperIdleTimer = null;
    if (whisperProc) {
      logLine("info", `[whisper] idle for ${Math.round(WHISPER_IDLE_MS / 1000)}s; unloading to free VRAM`);
      stopWhisper();
    }
  }, WHISPER_IDLE_MS);
  whisperIdleTimer.unref?.();
}

async function isWhisperUp() {
  try {
    const r = await fetch(`http://127.0.0.1:${WHISPER_PORT}/`, { signal: AbortSignal.timeout(1000) });
    return r.status < 500;
  } catch {
    return false;
  }
}

function ensureWhisper() {
  if (whisperReady) return whisperReady;
  whisperReady = (async () => {
    if (await isWhisperUp()) {
      logLine("info", `[whisper] reusing running server on 127.0.0.1:${WHISPER_PORT}`);
      return;
    }
    const binHasPath = WHISPER_BIN.includes("/") || WHISPER_BIN.includes("\\");
    if (binHasPath && !fs.existsSync(WHISPER_BIN)) throw new Error(`whisper-server not found at ${WHISPER_BIN}`);
    if (!fs.existsSync(WHISPER_MODEL)) throw new Error(`whisper model not found at ${WHISPER_MODEL}`);

    const tStart = Date.now();
    logLine("info", `[whisper] lazy-starting ${path.basename(WHISPER_BIN)} on 127.0.0.1:${WHISPER_PORT}...`);
    const log = [];
    const c = spawn(
      WHISPER_BIN,
      [
        "-m",
        WHISPER_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        String(WHISPER_PORT),
        "-l",
        "en",
        "-nt",
        "-t",
        "8",
        "-mc",
        "0",
        "-sns",
        "--no-speech-thold",
        "0.6",
      ],
      { cwd: binHasPath ? path.dirname(WHISPER_BIN) : ROOT, windowsHide: true },
    );
    whisperProc = c;
    const onData = (d) => {
      for (const l of String(d).split(/\r?\n/)) {
        if (l) {
          log.push(l);
          if (log.length > 80) log.shift();
        }
      }
    };
    c.stdout.on("data", onData);
    c.stderr.on("data", onData);
    c.on("exit", () => {
      if (whisperProc === c) {
        whisperProc = null;
        whisperReady = null;
      }
    });

    const deadline = Date.now() + 120_000;
    while (Date.now() < deadline) {
      if (whisperProc !== c) throw new Error("whisper-server exited:\n" + log.slice(-15).join("\n"));
      if (await isWhisperUp()) {
        logLine("info", `[whisper] ready in ${Date.now() - tStart}ms`);
        return;
      }
      await new Promise((r) => setTimeout(r, 150));
    }
    throw new Error("timed out starting whisper-server");
  })();
  whisperReady.catch(() => {
    whisperReady = null;
  });
  return whisperReady;
}

function stopWhisper() {
  if (whisperIdleTimer) {
    clearTimeout(whisperIdleTimer);
    whisperIdleTimer = null;
  }
  if (!whisperProc) return false;
  try {
    if (process.platform === "win32") {
      execFileSync("taskkill", ["/PID", String(whisperProc.pid), "/T", "/F"]);
    } else {
      whisperProc.kill("SIGTERM");
    }
  } catch {}
  whisperProc = null;
  whisperReady = null;
  return true;
}

let parakeetCtx = null;
function getParakeet() {
  if (parakeetCtx) return parakeetCtx;
  try {
    const sherpa = require("sherpa-onnx-node");
    const modelDir =
      process.env.PARAKEET_MODEL_DIR ||
      path.join(os.homedir(), ".paseo", "models", "local-speech", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8");
    const rec = new sherpa.OfflineRecognizer({
      featConfig: { sampleRate: 16000, featureDim: 80 },
      modelConfig: {
        transducer: {
          encoder: path.join(modelDir, "encoder.int8.onnx"),
          decoder: path.join(modelDir, "decoder.int8.onnx"),
          joiner: path.join(modelDir, "joiner.int8.onnx"),
        },
        modelType: "nemo_transducer",
        tokens: path.join(modelDir, "tokens.txt"),
        numThreads: 4,
        debug: 0,
        provider: "cpu",
      },
    });
    parakeetCtx = { sherpa, rec };
    logLine("info", "[parakeet] CPU fallback recognizer initialized");
    return parakeetCtx;
  } catch (err) {
    logLine("error", `[parakeet] unavailable: ${err.message}`);
    return null;
  }
}

function transcribeWavWithParakeet(wavBuf) {
  const ctx = getParakeet();
  if (!ctx) return null;
  const { sherpa, rec } = ctx;
  const sampleRate = wavBuf.length >= 28 ? wavBuf.readUInt32LE(24) : 24000;
  let dataOff = 44;
  let dataLen = Math.max(0, wavBuf.length - 44);
  const idx = wavBuf.indexOf(Buffer.from("data"));
  if (idx >= 0 && idx + 8 <= wavBuf.length) {
    dataOff = idx + 8;
    dataLen = Math.min(wavBuf.readUInt32LE(idx + 4), wavBuf.length - dataOff);
  }
  const n = Math.floor(dataLen / 2);
  if (n <= 0) return { text: "", ms: 0 };
  const samples = new Float32Array(n);
  for (let i = 0; i < n; i++) samples[i] = wavBuf.readInt16LE(dataOff + i * 2) / 32768;
  const t0 = Date.now();
  const st = rec.createStream();
  st.acceptWaveform({ sampleRate, samples });
  rec.decode(st);
  const res = rec.getResult(st);
  return { text: String(res?.text ?? "").trim(), ms: Date.now() - t0 };
}

async function transcribeAudio(wavBuf, filename, { language, prompt }) {
  if (STT_ENGINE === "parakeet") {
    const p = transcribeWavWithParakeet(wavBuf);
    if (p) return { text: p.text, ms: p.ms, engine: "parakeet" };
  }

  let whisperText = "";
  let whisperMs = 0;
  let whisperErr = null;
  try {
    const tStart = Date.now();
    await ensureWhisper();
    scheduleWhisperIdleUnload();
    const fd = new FormData();
    fd.append("file", new Blob([wavBuf], { type: "audio/wav" }), filename || "audio.wav");
    fd.append("temperature", "0.0");
    fd.append("response_format", "json");
    if (language) fd.append("language", String(language));
    const combinedPrompt = [WHISPER_PROMPT, prompt].filter(Boolean).join(" ").slice(0, 220);
    if (combinedPrompt) fd.append("prompt", combinedPrompt);

    const r = await fetch(`http://127.0.0.1:${WHISPER_PORT}/inference`, {
      method: "POST",
      body: fd,
      signal: AbortSignal.timeout(8500),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(`whisper-server ${r.status}: ${JSON.stringify(j)}`);
    scheduleWhisperIdleUnload();
    whisperText = String(j.text ?? "").trim();
    whisperMs = Date.now() - tStart;
  } catch (err) {
    whisperErr = err;
    logLine("error", `[whisper] failed: ${err.message}`);
  }

  // Hybrid fallback: if Whisper failed or hit a repetition loop (e.g. "Pasen. Pasen. Pasen..."),
  // re-decode the exact WAV buffer with CPU Parakeet so a spoken request is never lost.
  if (STT_ENGINE === "hybrid" && (whisperErr || isRepetitionLoop(whisperText))) {
    if (whisperText) {
      logLine("info", `[stt] Whisper repetition loop detected (${JSON.stringify(whisperText.slice(0, 80))}); falling back to Parakeet`);
    }
    const p = transcribeWavWithParakeet(wavBuf);
    if (p) return { text: p.text, ms: whisperMs + p.ms, engine: "parakeet_fallback" };
  }

  if (whisperErr) throw whisperErr;
  return { text: whisperText, ms: whisperMs, engine: "whisper" };
}

async function callGateEndpoint(url, model, state, { apiKey = undefined, timeoutMs = 7000 } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
  const t0 = Date.now();
  const r = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify({ model, state, questions: { turn: GATE_QUESTION } }),
    signal: AbortSignal.timeout(timeoutMs),
  });
  const raw = await r.text();
  let j;
  try {
    j = JSON.parse(raw);
  } catch {
    j = { error: raw.slice(0, 400) };
  }
  if (!r.ok) throw new Error(`Gate ${r.status}: ${j.error || raw.slice(0, 300)}`);
  return { turn: j.answers?.turn, ms: Date.now() - t0 };
}

async function askJev(state) {
  const apiKey = process.env.PASEO_GATE_API_KEY || undefined;
  try {
    const res = await callGateEndpoint(GATE_URL, GATE_MODEL, state, { apiKey, timeoutMs: 8000 });
    return { ...res, backend: GATE_URL === LOCAL_GATE_URL ? "local_qwen3" : "custom_gate" };
  } catch (err) {
    ensureLocalGateStarted();
    throw err;
  }
}

let bufferedParts = [];
let bufferedUpdatedAt = 0;
const recentTalk = [];
let gateChain = Promise.resolve();
let voiceprint = loadVoiceprint(DEFAULT_VOICEPRINT_PATH);
let enrollRemaining = 0;

function addRecent(line) {
  recentTalk.push(line);
  if (recentTalk.length > 8) recentTalk.shift();
}

function logEvent(entry) {
  try {
    fs.appendFileSync(path.join(ROOT, "events.jsonl"), JSON.stringify({ at: new Date().toISOString(), ...entry }) + "\n");
  } catch {}
}

function saveAndAuditRejectedClip(wavBuf, speakerInfo) {
  setImmediate(() => {
    let clipFile = null;
    try {
      if (MAX_REJECTED_CLIPS > 0) {
        fs.mkdirSync(REJECTED_DIR, { recursive: true });
        const stamp = new Date().toISOString().replace(/[:.]/g, "-");
        const scoreStr = speakerInfo?.speakerScore !== undefined ? String(speakerInfo.speakerScore) : "na";
        clipFile = `${stamp}_score_${scoreStr}.wav`;
        fs.writeFileSync(path.join(REJECTED_DIR, clipFile), wavBuf);
        const files = fs
          .readdirSync(REJECTED_DIR)
          .filter((f) => f.endsWith(".wav"))
          .sort();
        while (files.length > MAX_REJECTED_CLIPS) {
          const oldest = files.shift();
          try { fs.unlinkSync(path.join(REJECTED_DIR, oldest)); } catch {}
        }
      }
    } catch (err) {
      logLine("error", `[speaker] failed saving rejected wav: ${err.message}`);
    }

    let rejectedText = "";
    try {
      const p = transcribeWavWithParakeet(wavBuf);
      if (p?.text) rejectedText = p.text;
    } catch (err) {
      logLine("error", `[speaker] rejected audit transcribe error: ${err.message}`);
    }

    logLine(
      "info",
      `[speaker] DROP (score=${speakerInfo?.speakerScore ?? "?"}, dur=${speakerInfo?.speakerDur ?? "?"}s, text=${JSON.stringify(rejectedText)}, file=${clipFile || "none"})`,
    );
    logEvent({
      action: "speaker_rejected",
      ...speakerInfo,
      text: rejectedText,
      ...(clipFile ? { clipFile } : {}),
      sttEngine: "parakeet_audit",
    });
  });
}

async function decideTranscript(text, { whisperMs = 0, sttEngine = "text", speakerInfo = null } = {}) {
  const clean = cleanTranscript(text);
  if (!clean) {
    console.log(`[gate] noise/empty ignored: ${JSON.stringify(text)}`);
    logEvent({ action: "noise_ignored", text: String(text || "").trim(), whisperMs, sttEngine, ...(speakerInfo || {}) });
    return { text: "", action: "noise_ignored" };
  }

  if (bufferedParts.length && Date.now() - bufferedUpdatedAt > BUFFER_TTL_MS) {
    console.log(`[gate] clearing stale buffer (${bufferedParts.length} part(s))`);
    bufferedParts = [];
  }

  const candidateParts = [...bufferedParts, clean];
  const saidSoFar = candidateParts.join(" ");
  const activeListener = inferActiveListener(recentTalk, ASSISTANT_NAME);
  const lastAssistantReply = getLastAssistantReply();
  const state = {
    assistant_name: ASSISTANT_NAME,
    active_listener: activeListener,
    ...(lastAssistantReply ? { last_assistant_reply: lastAssistantReply } : {}),
    recent_conversation: recentTalk.join("\n") || "(nothing yet)",
    said_so_far: saidSoFar,
    last_part: clean,
  };

  let jevRes;
  try {
    jevRes = await askJev(state);
  } catch (err) {
    console.error(`[gate] error (${err.message}); failOpen=${GATE_FAIL_OPEN}`);
    logEvent({ action: "gate_error", error: err.message, text: clean, whisperMs, sttEngine, ...(speakerInfo || {}) });
    if (!GATE_FAIL_OPEN) return { text: "", action: "gate_error", error: err.message };
    bufferedParts = [];
    addRecent(`user, to ${ASSISTANT_NAME}: "${saidSoFar}"`);
    return { text: saidSoFar, action: "fail_open_reply" };
  }

  // Local distilled Qwen3-1.7B is calibrated directly (71/73 raw, 0 false drops/triggers);
  // Jev cloud uses its empirically tuned heuristic decision rule.
  const choice =
    jevRes.backend === "local_qwen3"
      ? (jevRes.turn?.choice || "reply")
      : applyDecisionRule(jevRes.turn, { activeListener, hasBuffered: bufferedParts.length > 0 });
  const conf = Math.round((jevRes.turn?.confidence ?? 0) * 100);
  const probs = jevRes.turn?.probabilities;

  if (choice === "not_for_me") {
    // Clear any un-flushed keep_listening buffer when the user switches to someone else
    // so stale fragments do not leak into a later assistant request.
    bufferedParts = [];
    bufferedUpdatedAt = 0;
    addRecent(`user, to someone else: "${clean}"`);
    console.log(`[gate] DROP (not_for_me ${conf}%, ${jevRes.ms}ms, ${sttEngine} ${whisperMs}ms): "${clean}"`);
    logEvent({ action: "not_for_me", text: clean, conf, rawChoice: jevRes.turn?.choice, probs, activeListener, jevMs: jevRes.ms, whisperMs, sttEngine, ...(speakerInfo || {}) });
    return { text: "", action: "not_for_me", confidence: jevRes.turn?.confidence, jevMs: jevRes.ms };
  }

  if (choice === "keep_listening") {
    bufferedParts = candidateParts;
    bufferedUpdatedAt = Date.now();
    console.log(`[gate] HOLD (keep_listening ${conf}%, ${jevRes.ms}ms, ${sttEngine} ${whisperMs}ms): "${saidSoFar}"`);
    logEvent({ action: "keep_listening", text: clean, buffered: saidSoFar, conf, rawChoice: jevRes.turn?.choice, probs, activeListener, jevMs: jevRes.ms, whisperMs, sttEngine, ...(speakerInfo || {}) });
    return { text: "", action: "keep_listening", buffered: saidSoFar, confidence: jevRes.turn?.confidence, jevMs: jevRes.ms };
  }

  bufferedParts = [];
  bufferedUpdatedAt = 0;
  addRecent(`user, to ${ASSISTANT_NAME}: "${saidSoFar}"`);
  console.log(`[gate] SEND (reply ${conf}%, ${jevRes.ms}ms, ${sttEngine} ${whisperMs}ms): "${saidSoFar}"`);
  logEvent({ action: "reply", text: clean, sent: saidSoFar, conf, rawChoice: jevRes.turn?.choice, probs, activeListener, jevMs: jevRes.ms, whisperMs, sttEngine, ...(speakerInfo || {}) });
  return { text: saidSoFar, action: "reply", confidence: jevRes.turn?.confidence, jevMs: jevRes.ms };
}

function readRawBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

function sendJson(res, status, obj) {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(obj));
}

const server = http.createServer(async (req, res) => {
  try {
    const urlPath = (req.url || "/").split("?")[0];

    if (req.method === "GET" && urlPath === "/health") {
      return sendJson(res, 200, {
        ok: true,
        assistantName: ASSISTANT_NAME,
        sttEngine: STT_ENGINE,
        whisperModel: path.basename(WHISPER_MODEL),
        whisperPort: WHISPER_PORT,
        whisperRunning: await isWhisperUp(),
        gateUrl: GATE_URL,
        gateModel: GATE_MODEL,
        localGateUp: GATE_URL === LOCAL_GATE_URL ? await isLocalGateUp() : false,
        bufferedParts: bufferedParts.length,
        speakerGuardEnabled: SPEAKER_GUARD && Boolean(voiceprint?.embeddings?.length),
        speakerEnsembleActive: Boolean(voiceprint?.titanetEmbeddings?.length),
        enrolledClips: voiceprint?.embeddings?.length ?? 0,
        titanetEnrolledClips: voiceprint?.titanetEmbeddings?.length ?? 0,
        enrollRemaining,
      });
    }

    if (req.method === "GET" && urlPath === "/v1/speaker/status") {
      return sendJson(res, 200, {
        speakerGuardEnabled: SPEAKER_GUARD,
        enrolledClips: voiceprint?.embeddings?.length ?? 0,
        threshold: voiceprint?.threshold ?? 0.35,
        minDurationSec: voiceprint?.minDurationSec ?? 0.8,
        enrollRemaining,
        maxRejectedClips: MAX_REJECTED_CLIPS,
      });
    }

    if (req.method === "GET" && urlPath === "/v1/speaker/rejected") {
      let recent = [];
      try {
        const lines = fs.readFileSync(path.join(ROOT, "events.jsonl"), "utf8").split(/\r?\n/).filter(Boolean);
        recent = lines
          .map((l) => { try { return JSON.parse(l); } catch { return null; } })
          .filter((e) => e && e.action === "speaker_rejected")
          .slice(-20);
      } catch {}
      return sendJson(res, 200, { rejectedDir: REJECTED_DIR, recent });
    }

    if (req.method === "POST" && urlPath === "/v1/speaker/enroll-start") {
      const body = JSON.parse((await readRawBody(req)).toString("utf8") || "{}");
      const count = Math.max(1, Math.min(10, Number(body.count ?? 3)));
      if (body.replace) {
        voiceprint = null;
        try { fs.unlinkSync(DEFAULT_VOICEPRINT_PATH); } catch {}
      }
      enrollRemaining = count;
      logLine("info", `[speaker] enrollment started: waiting for ${enrollRemaining} clean clips`);
      return sendJson(res, 200, { ok: true, enrollRemaining });
    }

    if (req.method === "POST" && urlPath === "/v1/speaker/clear") {
      voiceprint = null;
      enrollRemaining = 0;
      try { fs.unlinkSync(DEFAULT_VOICEPRINT_PATH); } catch {}
      logLine("info", "[speaker] voiceprint cleared");
      return sendJson(res, 200, { ok: true });
    }

    if (req.method === "POST" && urlPath === "/v1/reset") {
      bufferedParts = [];
      bufferedUpdatedAt = 0;
      recentTalk.length = 0;
      return sendJson(res, 200, { ok: true });
    }

    if (req.method === "POST" && urlPath === "/v1/unload") {
      const unloaded = stopWhisper();
      let gateUnloaded = false;
      if (GATE_URL === LOCAL_GATE_URL) {
        try {
          const r = await fetch(LOCAL_GATE_UNLOAD_URL, { method: "POST", signal: AbortSignal.timeout(2000) });
          gateUnloaded = r.ok;
        } catch {}
      }
      return sendJson(res, 200, { ok: true, unloaded, gateUnloaded });
    }

    if (req.method === "POST" && urlPath === "/v1/decide-text") {
      const body = JSON.parse((await readRawBody(req)).toString("utf8") || "{}");
      const result = await (gateChain = gateChain.then(() => decideTranscript(String(body.text || ""))));
      return sendJson(res, 200, result);
    }

    // Ungated Whisper-only endpoint for Paseo Dictation (no speaker guard, no turn gate).
    // Point Paseo dictation STT baseUrl at http://127.0.0.1:8093/dictation/v1 to use fine-tuned Whisper without dropping non-command text.
    if (
      req.method === "POST" &&
      (urlPath === "/dictation/v1/audio/transcriptions" || urlPath === "/v1/dictation/audio/transcriptions")
    ) {
      const raw = await readRawBody(req);
      const parsedReq = new Request("http://localhost" + req.url, {
        method: "POST",
        headers: { "content-type": req.headers["content-type"] || "" },
        body: raw,
      });
      const form = await parsedReq.formData();
      const file = form.get("file");
      if (!file || typeof file === "string") {
        return sendJson(res, 400, { error: { message: "missing multipart audio file" } });
      }
      const language = form.get("language") ? String(form.get("language")) : undefined;
      const prompt = form.get("prompt") ? String(form.get("prompt")) : undefined;
      const wavBuf = Buffer.from(await file.arrayBuffer());
      const heard = await transcribeAudio(wavBuf, file.name || "audio.wav", { language, prompt });
      const text = cleanTranscript(heard.text);
      logEvent({ action: "dictation", text, whisperMs: heard.ms, sttEngine: heard.engine });
      return sendJson(res, 200, { text });
    }

    if (req.method === "POST" && (urlPath === "/v1/audio/transcriptions" || urlPath === "/audio/transcriptions")) {
      const raw = await readRawBody(req);
      const parsedReq = new Request("http://localhost" + req.url, {
        method: "POST",
        headers: { "content-type": req.headers["content-type"] || "" },
        body: raw,
      });
      const form = await parsedReq.formData();
      const file = form.get("file");
      if (!file || typeof file === "string") {
        return sendJson(res, 400, { error: { message: "missing multipart audio file" } });
      }
      const language = form.get("language") ? String(form.get("language")) : undefined;
      const prompt = form.get("prompt") ? String(form.get("prompt")) : undefined;

      const wavBuf = Buffer.from(await file.arrayBuffer());

      // CPU speaker voiceprint check (runs before Whisper/Jev to drop background voices fast).
      let spk = null;
      let speakerInfo = null;
      try {
        spk = extractSpeakerEmbedding(wavBuf);
      } catch (err) {
        logLine("error", `[speaker] embedding error: ${err.message}`);
      }

      if (spk) {
        const sc = voiceprint ? scoreAgainstVoiceprint(spk, voiceprint) : null;
        speakerInfo = {
          speakerDur: Number(spk.durationSec.toFixed(2)),
          speakerRms: Number(spk.rms.toFixed(4)),
          ...(sc ? { speakerScore: Number(sc.maxScore.toFixed(3)), speakerMode: sc.mode } : {}),
        };

        const threshold = voiceprint?.threshold ?? 0.38;
        const minDur = voiceprint?.minDurationSec ?? 0.8;
        if (SPEAKER_GUARD && voiceprint && enrollRemaining === 0 && sc) {
          const rejectNormal = spk.durationSec >= minDur && sc.maxScore < threshold;
          const rejectShortExtreme = spk.durationSec >= 0.4 && spk.durationSec < minDur && sc.maxScore < 0.15;
          if (rejectNormal || rejectShortExtreme) {
            saveAndAuditRejectedClip(wavBuf, speakerInfo);
            return sendJson(res, 200, { text: "" });
          }
          // Auto-bootstrap TitaNet-Large embeddings from high-confidence verified CAM++ clips
          // so the CAM++ + TitaNet-Large ensemble activates seamlessly with zero manual re-enrollment!
          const needTitaNet = (voiceprint.titanetEmbeddings?.length ?? 0) < 3;
          if (needTitaNet && spk.titanetEmbedding && sc.camScore >= 0.62 && spk.durationSec >= 1.2 && spk.rms >= 0.005) {
            voiceprint.titanetEmbeddings = voiceprint.titanetEmbeddings || [];
            voiceprint.titanetEmbeddings.push(spk.titanetEmbedding);
            voiceprint.updatedAt = new Date().toISOString();
            saveVoiceprint(voiceprint, DEFAULT_VOICEPRINT_PATH);
            logLine("info", `[speaker] auto-bootstrapped TitaNet-Large embedding (${voiceprint.titanetEmbeddings.length}/3, camScore=${sc.camScore.toFixed(3)})`);
          }
        }
      }

      const heard = await transcribeAudio(wavBuf, file.name || "audio.wav", { language, prompt });
      const gated = await (gateChain = gateChain.then(() =>
        decideTranscript(heard.text, { whisperMs: heard.ms, sttEngine: heard.engine, speakerInfo }),
      ));

      if (enrollRemaining > 0 && spk?.embedding && spk.durationSec >= 0.9 && spk.rms >= 0.003 && gated.action === "reply") {
        const next = voiceprint || {
          speakerName: "User",
          threshold: 0.38,
          minDurationSec: 0.8,
          embeddings: [],
          titanetEmbeddings: [],
          createdAt: new Date().toISOString(),
        };
        next.embeddings.push(spk.embedding);
        if (spk.titanetEmbedding) {
          next.titanetEmbeddings = next.titanetEmbeddings || [];
          next.titanetEmbeddings.push(spk.titanetEmbedding);
        }
        next.updatedAt = new Date().toISOString();
        saveVoiceprint(next, DEFAULT_VOICEPRINT_PATH);
        voiceprint = next;
        enrollRemaining--;
        logLine("info", `[speaker] enrolled clip (${next.embeddings.length} CAM++, ${next.titanetEmbeddings?.length ?? 0} TitaNet, ${enrollRemaining} remaining)`);
      }

      // Return standard OpenAI transcription JSON shape expected by OpenAI SDK / Paseo OpenAISTT.
      return sendJson(res, 200, { text: gated.text });
    }

    return sendJson(res, 404, { error: { message: `Not found: ${req.method} ${urlPath}` } });
  } catch (err) {
    console.error("[server] error:", err);
    return sendJson(res, 500, { error: { message: err instanceof Error ? err.message : String(err) } });
  }
});

for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => {
    stopWhisper();
    server.close(() => process.exit(0));
  });
}

server.on("error", (err) => {
  if (err && err.code === "EADDRINUSE") {
    logLine("info", `[paseo-jev-stt] port ${PORT} already in use; exiting cleanly`);
    process.exit(0);
  }
  logLine("error", `[paseo-jev-stt] server error: ${err?.message || err}`);
  process.exit(1);
});

server.listen(PORT, "127.0.0.1", () => {
  logLine("info", `[paseo-jev-stt] listening on http://127.0.0.1:${PORT}/v1 (assistant=${ASSISTANT_NAME}, idleUnload=${Math.round(WHISPER_IDLE_MS / 1000)}s, gate=${GATE_MODEL})`);
});
