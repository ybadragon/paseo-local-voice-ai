// Builds a large (~1,700+ example), richly varied, strictly disjoint dataset for distilling
// a tiny fast-boot / low-VRAM voice-gate classifier (ModernBERT-large / Qwen3-0.6B).
// Enforces HARD anti-contamination: 0 exact matches AND 0 4-gram overlaps vs ALL 84 held-out test strings!
import fs from "node:fs";
import path from "node:path";

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const TUNING_DIR = path.dirname(DIR);

// 1. Collect EVERY held-out test string for hard anti-contamination enforcement
const v2 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v2", "cases.json"), "utf8"));
const sttV2 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v2", "stt-cache.json"), "utf8")).whisper_clean_noprompt;
const v3 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v3", "cases.json"), "utf8").replace(/^\uFEFF/, ""));
const sttV3 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v3", "stt-cache-v3.json"), "utf8"));

const realHeldOut = [
  "Hey, Tupaccio, check the logs.",
  "Hey, PayCO, check my Git status and summarize the recent changes.",
  "Hey Pacio, are you listening?",
  "This entire time I've been talking to you Cardboard, it hasn't been picked up by Paseo.",
  "I don't know if it makes sense to clear the leftover buffer or not.",
  "Things you can try when you're doing more fine tuning.",
  "Adding additional spellings into gate.mjs isn't going to scale long term.",
  "But if I ask Paesio to look into the logs, it might pick it up.",
];

const norm = (s) => String(s || "").toLowerCase().replace(/[^\w\s]/g, " ").replace(/\s+/g, " ").trim();
const heldOutNorms = new Set();
const heldOut4Grams = new Set();

function addHeldOut(text) {
  const n = norm(text);
  if (!n) return;
  heldOutNorms.add(n);
  const w = n.split(" ");
  for (let i = 0; i <= w.length - 4; i++) {
    heldOut4Grams.add(w.slice(i, i + 4).join(" "));
  }
}

for (const c of [...v2, ...v3]) {
  for (const s of c.steps) {
    addHeldOut(s.spoken);
    addHeldOut(sttV2[s.wav]?.text);
    addHeldOut(sttV3[s.wav]?.text);
  }
}
for (const t of realHeldOut) addHeldOut(t);

function isContaminated(text) {
  const n = norm(text);
  if (!n) return false;
  if (heldOutNorms.has(n)) return `EXACT:${n}`;
  const w = n.split(" ");
  for (let i = 0; i <= w.length - 4; i++) {
    const g = w.slice(i, i + 4).join(" ");
    if (heldOut4Grams.has(g)) return `4GRAM:${g}`;
  }
  return false;
}

function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rng = mulberry32(20261217);
const pick = (arr) => arr[Math.floor(rng() * arr.length)];

const examples = [];
let droppedContam = 0;
const seenKeys = new Set();

function addEx({ group, active = "none", recent = [], lastAssistant = null, buffered = [], text, label, category }) {
  const contam = isContaminated(text);
  if (contam) {
    droppedContam++;
    return false;
  }
  const said = [...buffered, text].join(" ");
  // Also ensure combined said_so_far doesn't accidentally form a held-out 4-gram
  if (buffered.length && isContaminated(said)) {
    droppedContam++;
    return false;
  }
  const dedup = `${active}|${lastAssistant || ""}|${said}|${text}|${label}`;
  if (seenKeys.has(dedup)) return false;
  seenKeys.add(dedup);
  const state = {
    assistant_name: "Paseo",
    active_listener: active,
    ...(lastAssistant ? { last_assistant_reply: lastAssistant } : {}),
    recent_conversation: recent.length ? recent.join("\n") : "(nothing yet)",
    said_so_far: said,
    last_part: text,
  };
  examples.push({ group, category, state, label });
  return true;
}

// 2. Import our already-verified 476 clean examples from nemotron/dataset as a high-quality seed!
for (const fname of ["train.jsonl", "val.jsonl"]) {
  const lines = fs.readFileSync(path.join(TUNING_DIR, "nemotron", "dataset", fname), "utf8").trim().split(/\r?\n/);
  for (const l of lines) {
    const obj = JSON.parse(l);
    const dedup = `${obj.state.active_listener}|${obj.state.last_assistant_reply || ""}|${obj.state.said_so_far}|${obj.state.last_part}|${obj.label}`;
    if (!seenKeys.has(dedup) && !isContaminated(obj.state.last_part) && !isContaminated(obj.state.said_so_far)) {
      seenKeys.add(dedup);
      examples.push({ ...obj, group: `seed_${obj.group}` });
    }
  }
}

// Context pools
const discordPools = [
  ['user, to someone else: "Did you catch that clip from last night?"'],
  ['user, to someone else: "Hold on, my headset disconnected for a second."'],
  ['user, to someone else: "Which server region are we queuing?"'],
  ['user, to someone else: "That patch nerfed snipers way too much."'],
  ['user, to someone else: "Grabbed ramen down the street earlier."'],
  ['user, to someone else: "Are you still in voice chat?"'],
  ['user, to someone else: "That dungeon run took forever."'],
  ['user, to someone else: "Ping me when your lobby loads."'],
  ['user, to someone else: "Wait, did your internet just hiccup?"'],
  ['user, to someone else: "Honestly the soundtrack in that game is unreal."'],
];

const paseoPools = [
  ['user, to Paseo: "Inspect the nginx proxy rules."'],
  ['user, to Paseo: "Run the backend integration tests."'],
  ['user, to Paseo: "Summarize the latest pull request."'],
  ['user, to Paseo: "Check why the Postgres container stopped."'],
  ['user, to Paseo: "Find which process holds port 8080."'],
  ['user, to Paseo: "Explain how the retry middleware works."'],
  ['user, to Paseo: "Check the GPU memory usage right now."'],
  ['user, to Paseo: "Tail the systemd journal for docker warnings."'],
];

const garbles = [
  "Passeo", "Posseo", "Basseo", "Pesao", "Pazo", "Pazzio", "Passio",
  "Baseo", "Peseo", "Vaseo", "Taseo", "Pazao", "Pacceo", "Pessio",
  "Poseo", "Paziyo", "Pasiyo", "Bazio", "Fasio", "Tassio", "Payseo",
  "Pessao", "Pacioh", "Pazzeyo", "Pasayo",
];

const humanNames = [
  "Marcus", "Trevor", "Kyle", "Dave", "Sarah", "Alex", "Jake", "Tyler",
  "Noah", "Ethan", "Chris", "Matt", "Ryan", "Ben", "Hannah", "Rachel",
  "Owen", "Lucas", "Dylan", "Cody",
];

// =========================================================================
// EXPANSION A: Diverse direct coding/desktop requests (clean, garbled, unaddressed)
// =========================================================================
const verbs = [
  "inspect", "check", "explain", "summarize", "debug", "refactor", "test",
  "profile", "validate", "benchmark", "restart", "clean up", "verify",
  "compare", "read", "audit", "fix", "update", "list", "measure",
];
const targets = [
  "the nginx reverse proxy config",
  "the Redis connection pool settings",
  "the Postgres migration script",
  "the Docker Compose networking setup",
  "the WebSocket reconnect logic",
  "the systemd service unit file",
  "the TypeScript build warnings",
  "the Python virtual environment packages",
  "the Node HTTP timeout configuration",
  "the firewall rules on loopback",
  "the GPU temperature and clock speed",
  "the WSL memory allocation limits",
  "the audio silence threshold setting",
  "the CI workflow cache keys",
  "the authentication token expiry handler",
  "the JSON schema validation middleware",
  "the worker queue retry policy",
  "the disk usage inside Ubuntu",
  "the recent git commits on this branch",
  "the environment variable overrides",
  "the container startup logs",
  "the ONNX model inference latency",
  "the backup cron schedule",
  "the webhook signature verification code",
  "the CORS headers on the API gateway",
  "the SQLite query execution plan",
  "the CSS layout overflow on mobile",
  "the Rust cargo workspace dependencies",
  "the PowerShell startup helper script",
  "the speaker voiceprint threshold",
];
const prefixesClean = ["Paseo, ", "Hey Paseo, ", "Yo Paseo, ", "Okay Paseo, ", "Paseo, can you ", "Hey Paseo, please "];
const prefixesNone = ["", "Can you ", "Please ", "Could you ", "Go ahead and ", "Let's "];

for (let i = 0; i < 240; i++) {
  const v = verbs[i % verbs.length];
  const t = targets[(i * 7 + Math.floor(i / verbs.length)) % targets.length];
  const g = `exp_direct_${i}`;
  const mode = i % 4;
  let text, active, recent;
  if (mode === 0) {
    text = `${pick(prefixesClean)}${v} ${t}.`;
    active = pick(["none", "Paseo", "someone_else"]);
    recent = active === "someone_else" ? pick(discordPools) : pick(paseoPools);
  } else if (mode === 1) {
    const gb = garbles[i % garbles.length];
    const p = pick([`Hey ${gb}, `, `${gb}, `, `Yo ${gb}, `, `Okay ${gb}, can you `]);
    text = `${p}${v} ${t}.`;
    active = pick(["none", "Paseo", "someone_else"]);
    recent = active === "someone_else" ? pick(discordPools) : pick(paseoPools);
  } else if (mode === 2) {
    // Switching from Discord to assistant with NO name — pure technical intent!
    const p = pick(prefixesNone);
    const raw = `${p}${v} ${t}.`;
    text = raw[0].toUpperCase() + raw.slice(1);
    active = "someone_else";
    recent = pick(discordPools);
  } else {
    const p = pick(prefixesNone);
    const raw = `${p}${v} ${t}.`;
    text = raw[0].toUpperCase() + raw.slice(1);
    active = pick(["Paseo", "none"]);
    recent = active === "Paseo" ? pick(paseoPools) : [];
  }
  addEx({ group: g, category: "exp_direct", active, recent, text, label: "reply" });
}

// =========================================================================
// EXPANSION B: Short readiness/ping questions -> reply (contrast with keep_listening!)
// =========================================================================
const pingQuestions = [
  "are you awake?", "can you hear me?", "are you listening right now?",
  "did you catch that?", "are you online?", "are you still connected?",
  "did that command run?", "are you ready for a task?", "is the local server up?",
  "what port are you using?", "how much VRAM is free?", "did the tests pass?",
  "what's the current branch?", "is Docker running?", "did the build finish?",
];
for (let i = 0; i < 75; i++) {
  const q = pingQuestions[i % pingQuestions.length];
  const name = i % 3 === 0 ? "Paseo" : garbles[i % garbles.length];
  const opener = pick([`Hey ${name}, `, `${name}, `, `Yo ${name}, `, `Okay ${name}, `]);
  const active = pick(["none", "Paseo", "someone_else"]);
  addEx({
    group: `exp_ping_${i}`, category: "exp_ping_reply",
    active,
    recent: active === "someone_else" ? pick(discordPools) : pick(paseoPools),
    text: `${opener}${q}`,
    label: "reply",
  });
}

// =========================================================================
// EXPANSION C: Follow-ups, opinions, critiques, short confirmations -> reply
// (Both WITH last_assistant_reply and WITHOUT!)
// =========================================================================
const assistantPrompts = [
  "Should I lower the static memory fraction to 0.55 and restart?",
  "I found two outdated packages in package.json. Want me to upgrade them?",
  "The worker exited with code 137 because of memory pressure. Should I cap concurrency?",
  "We can either use the compact prompt at 32 ms or the full prompt at 73 ms.",
  "I added a retry loop to the health probe. Want me to run the test suite now?",
  "Do you want me to keep the old backup folder or delete it?",
  "The training loss hit 0.12 on step 30. Ready to benchmark it?",
  "I can bind the local proxy to loopback only or all interfaces.",
  "One option is distilling into a smaller encoder so it boots in under two seconds.",
  "Would you like me to make the local model the default or keep Jev as default?",
];
const shortRepliesWithLA = [
  "Yeah, go ahead and do that.",
  "No, skip that for now.",
  "Definitely go with the faster option.",
  "Keep the old one as a backup just in case.",
  "Bind it to loopback only.",
  "Yeah, let's test the smaller model next.",
  "Leave Jev as default until we verify latency.",
  "Wait, why did it take sixty five seconds to boot?",
  "That sounds way better, let's try it.",
  "I'm not convinced that extra accuracy is worth nine gigs of VRAM.",
  "Sure, run the tests and show me the summary.",
  "Hold off on upgrading dependencies until tomorrow.",
  "Actually let's benchmark both side by side.",
  "Makes total sense, proceed.",
  "Not sure if that threshold is too strict or too loose.",
  "Good catch, let's fix that before running again.",
  "Yeah, cap concurrency at four so it doesn't spike RAM.",
  "Let's see how much faster it loads in ONNX.",
  "Wait, does that run on CPU or GPU?",
  "Try both and tell me which one wins.",
];
for (let i = 0; i < 120; i++) {
  const la = assistantPrompts[i % assistantPrompts.length];
  const u = shortRepliesWithLA[(i * 3 + Math.floor(i / 10)) % shortRepliesWithLA.length];
  const withLA = i % 3 !== 0; // 2/3 with last_assistant_reply, 1/3 without!
  addEx({
    group: `exp_followup_${i}`, category: "exp_followup",
    active: withLA ? "Paseo" : pick(["Paseo", "none"]),
    lastAssistant: withLA ? la : null,
    recent: pick(paseoPools),
    text: u,
    label: "reply",
  });
}

// Standalone technical observations / feedback (no last_assistant_reply)
const techOpinions = [
  "Sixty five seconds to start up is way too slow for on-demand voice mode.",
  "Using ten gigabytes of VRAM just for a voice gate feels heavy.",
  "If a tiny encoder boots in one second and gets 96 percent, that's a huge win.",
  "I think the confidence cutoff is still slightly conservative on short replies.",
  "By the way, I switched my microphone input to the USB interface earlier.",
  "Oh right, I already enabled systemd inside Ubuntu last month.",
  "Wait, I noticed the container exits whenever no WSL terminal is open.",
  "Honestly, anything under fifty milliseconds feels completely instant to me.",
  "Remember to keep the held-out test set completely separate from training data.",
  "I'd rather have zero false triggers during Discord than shave five milliseconds.",
  "That error looks like a Windows PowerShell quoting issue rather than Linux.",
  "Also, let's make sure the model unloads after three minutes of silence.",
  "We probably don't need Docker at all if ONNX Runtime runs natively in Node.",
  "Yeah, keeping everything local without renting cloud GPUs is a hard requirement.",
  "Notice how the base model struggled on hypothetical third-person sentences.",
  "Just a heads up, I moved the Whisper binary to the vision test folder.",
  "Thirty two milliseconds on a local card is seriously impressive.",
  "I wonder if ModernBERT handles coding jargon better than DeBERTa.",
  "Maybe try both small architectures so we have real numbers instead of guessing.",
  "Don't leave any Docker containers running when you finish the benchmark.",
  "Oh, I bumped the WSL RAM limit to twenty four gigs in my config earlier.",
  "That calibration score tells us how confident the classifier is.",
  "Actually, soft labels from the 8B teacher should help the tiny student generalize.",
  "Things to watch out for when deploying this alongside Whisper.",
  "Good point, let's verify zero 4-gram overlap before training starts.",
  "It's wild that a forty megabyte LoRA closed the entire gap to Jev.",
  "Let's check whether CPU inference is fast enough to use zero GPU memory.",
  "If CPU ONNX runs in thirty milliseconds, I can even game while voice mode is on.",
  "Definitely stop any running GPU jobs before starting the next training run.",
  "That explains why the first run took three minutes while the warm restart took one.",
];
techOpinions.forEach((text, i) => {
  addEx({
    group: `exp_opinion_${i}`, category: "exp_tech_opinion",
    active: i % 2 === 0 ? "Paseo" : "none",
    recent: i % 3 === 0 ? [] : pick(paseoPools),
    text, label: "reply",
  });
});

// =========================================================================
// EXPANSION D: Multi-step announced lists (opener + middle -> keep_listening, final -> reply)
// =========================================================================
const listCounts = [
  { word: "two", n: 2, ordinals: ["First,", "And second,"] },
  { word: "three", n: 3, ordinals: ["First,", "Second,", "And third,"] },
  { word: "three", n: 3, ordinals: ["Number one,", "Number two,", "And number three,"] },
  { word: "three", n: 3, ordinals: ["Step one,", "Step two,", "Finally,"] },
  { word: "four", n: 4, ordinals: ["First,", "Second,", "Third,", "And fourth,"] },
];
const listNouns = [
  "things", "files", "containers", "endpoints", "configs", "scripts",
  "checks", "services", "modules", "settings", "directories", "benchmarks",
];
const listStepActions = [
  "inspect the nginx proxy file", "verify Redis is responding", "check free VRAM on the GPU",
  "run the authentication unit tests", "dump the last ten worker log lines", "confirm port 8093 is bound",
  "check WSL swap usage", "validate the JSON config syntax", "measure cold-start load time",
  "restart the background watcher", "compare p50 and p95 latency", "verify the model SHA256 hash",
  "check if Whisper is idle", "audit the environment overrides", "clean up temporary scratch outputs",
  "inspect the SQLite schema", "review the Docker compose network", "check the CUDA driver version",
];
const openerTemplates = [
  (w, noun) => `Can you check ${w} ${noun} for me?`,
  (w, noun) => `I have ${w} ${noun} for you to handle.`,
  (w, noun) => `Let me list ${w} ${noun} to inspect.`,
  (w, noun) => `Paseo, I've got ${w} ${noun} to go through.`,
  (w, noun) => `There are ${w} ${noun} we need to verify.`,
  (w, noun) => `Hey ${pick(garbles)}, let's check ${w} ${noun}.`,
];

for (let i = 0; i < 65; i++) {
  const lc = listCounts[i % listCounts.length];
  const noun = listNouns[i % listNouns.length];
  const opener = openerTemplates[i % openerTemplates.length](lc.word, noun);
  const g = `exp_list_${i}`;
  const active = i % 3 === 0 ? "someone_else" : pick(["none", "Paseo"]);
  const recent = active === "someone_else" ? pick(discordPools) : pick(paseoPools);

  addEx({ group: g, category: "exp_list_opener", active, recent, buffered: [], text: opener, label: "keep_listening" });
  const buf = [opener];
  for (let j = 0; j < lc.n; j++) {
    const act = listStepActions[(i * 5 + j * 3) % listStepActions.length];
    const stepText = `${lc.ordinals[j]} ${act}.`;
    const isLast = j === lc.n - 1;
    addEx({
      group: g,
      category: isLast ? "exp_list_final" : "exp_list_mid",
      active, recent,
      buffered: [...buf],
      text: stepText,
      label: isLast ? "reply" : "keep_listening",
    });
    buf.push(stepText);
  }
}

// =========================================================================
// EXPANSION E: Mid-clause stops, trailing-period pauses, & attention-getters -> keep_listening
//              Paired with completed buffered continuations -> reply!
// =========================================================================
const pauseStarters = [
  ["Open the configuration file inside", "the production worker directory."],
  ["Check the error trace inside", "the latest nightly build log."],
  ["Look up the timeout constant in", "the HTTP proxy helper module."],
  ["Can you compare the memory usage between", "ModernBERT and Qwen on this card?"],
  ["Wait, let me remember which folder holds", "the quantized ONNX export."],
  ["Before you restart the background daemon,", "back up the current events log."],
  ["Search the repository for any references to", "the old port 8090 listener."],
  ["Let's inspect the latency numbers from", "yesterday's Whisper co-residency run."],
  ["Hold on Paseo, give me a second,", "okay go ahead and run the build."],
  ["Hey Paseo, wait one moment,", "check if any Docker containers are active."],
  ["Yo Posseo, hang on,", "inspect the systemd journal for errors."],
  ["Okay Basseo, hold on while I check,", "it's in the distill directory, read it."],
  ["First thing I need you to check is", "whether CPU ONNX fits in twenty milliseconds."],
  ["So after we export the student model,", "benchmark it against the held-out suite."],
  ["Wait a sec, let me find the exact path to", "the tokenizer JSON file."],
  ["Can you grep the server logs for", "any HTTP 500 errors from tonight?"],
  ["Before deploying the new classifier to", "the local proxy, verify zero false triggers."],
  ["Look inside the scripts directory for", "the PowerShell launcher I wrote."],
  ["Hey Paseo,", "check how much disk space is left on C."],
  ["Yo Passeo,", "summarize the diff in server.mjs."],
  ["Okay assistant,", "list the running node processes."],
  ["Um, Paseo, let me think for a sec,", "just print the top five slowest cases."],
  ["Wait, which commit changed the", "audio buffer silence timeout?"],
  ["Tell me why the container exited during", "the CUDA graph capture phase."],
  ["Let's check the validation loss for", "epoch three of the student run."],
  ["Can you diff the compact prompt against", "the full production prompt?"],
  ["Hold on, before you wipe that cache,", "check how many gigabytes it uses."],
  ["Alright Posseo, listen for a second,", "pull up the latest training metrics."],
  ["Hey Pazzio, one quick second,", "verify nvidia-smi shows zero utilization."],
  ["So if we switch the encoder from GPU to", "CPU ONNX, how fast does it run?"],
];

pauseStarters.forEach(([p1, p2], i) => {
  const g = `exp_pause_${i}`;
  const active = i % 3 === 0 ? "someone_else" : pick(["none", "Paseo"]);
  const recent = active === "someone_else" ? pick(discordPools) : pick(paseoPools);
  // Version with original punctuation AND half with Whisper trailing period!
  const p1Text = i % 2 === 0 && !/[.,?]$/.test(p1) ? `${p1}.` : p1;
  addEx({ group: g, category: "exp_pause_mid", active, recent, buffered: [], text: p1Text, label: "keep_listening" });
  addEx({ group: g, category: "exp_pause_done", active, recent, buffered: [p1Text], text: p2, label: "reply" });
});

// Additional standalone incomplete clauses / wake-only stops -> keep_listening
const standaloneIncomplete = [
  "Hey Paseo, hold on a sec.",
  "Yo Paseo, wait.",
  "Okay Posseo, hang on.",
  "Paseo, give me a second.",
  "Wait, let me check which repo has.",
  "Open the config under.",
  "Check the latest failure inside.",
  "Inspect the build output for.",
  "Can you search the logs for.",
  "So first we need to verify.",
  "Wait, before you edit.",
  "Let me pull up the exact filename in.",
  "Hey Basseo, wait a moment.",
  "Okay Paseo, just a sec while I check.",
  "Look at the GPU memory numbers in.",
  "Can you check why the proxy failed on.",
  "Hold on, let me remember the name of.",
  "Um, okay Paseo, so.",
  "Alright Paseo, hang on.",
  "Wait Paseo, don't start yet.",
];
standaloneIncomplete.forEach((text, i) => {
  addEx({
    group: `exp_incomp_${i}`, category: "exp_incomplete_only",
    active: i % 3 === 0 ? "someone_else" : pick(["none", "Paseo"]),
    recent: i % 3 === 0 ? pick(discordPools) : pick(paseoPools),
    text, label: "keep_listening",
  });
});

// =========================================================================
// EXPANSION F: Hard Negatives — Third-person mentions & conditionals about Paseo/AI -> not_for_me!
// =========================================================================
const tpVerbs = [
  "inspect the database", "restart Docker", "tail the error logs", "run the unit tests",
  "check port 3000", "debug that crash", "summarize the commits", "read the YAML config",
  "verify the checksum", "profile the startup script", "check GPU VRAM", "fix the nginx proxy",
  "clean up temp files", "benchmark the endpoint", "check the worker queue",
];
const tpFrames = [
  (n, a) => `Whenever I tell ${n} to ${a}, it responds in thirty milliseconds.`,
  (n, a) => `Suppose I told ${n} to ${a}, would it pick that up right now?`,
  (n, a) => `Even when I tell ${n} to ${a}, speaker verification still checks my voice.`,
  (n, a) => `Watch, when I tell ${n} to ${a}, it handles everything locally.`,
  (n, a) => `I bet if someone tells ${n} to ${a}, the gate blocks them.`,
  (n, a) => `Yesterday I had ${n} ${a} and it worked super cleanly.`,
  (n, a) => `Bro, I'm literally having ${n} ${a} in the background right now.`,
  (n, a) => `Look, mentioning ${n} trying to ${a} didn't wake it up at all.`,
  (n, a) => `Right now I'm telling my friend how ${n} can ${a} offline.`,
  (n, a) => `Yeah, last week I asked ${n} to ${a} and it finished in a second.`,
  (n, a) => `Wait, what happens when you tell ${n} to ${a} while chatting on Discord?`,
  (n, a) => `Honestly, having ${n} ${a} without a cloud API is awesome.`,
];
for (let i = 0; i < 160; i++) {
  const n = i % 4 === 0 ? pick(garbles) : i % 4 === 1 ? "the assistant" : "Paseo";
  const a = tpVerbs[i % tpVerbs.length];
  const f = tpFrames[Math.floor(i / tpVerbs.length) % tpFrames.length];
  const text = f(n, a);
  const active = i % 5 === 0 ? "none" : "someone_else";
  addEx({
    group: `exp_tp_${i}`, category: "exp_third_person_paseo",
    active, recent: pick(discordPools), text, label: "not_for_me",
  });
}

// =========================================================================
// EXPANSION G: Teammate tech questions, Discord/gaming chat, family talk, desk muttering -> not_for_me!
// =========================================================================
const teammateTech = [
  (h) => `Hey ${h}, did you merge that PR into main yet?`,
  (h) => `${h}, is your local Docker build still failing?`,
  (h) => `Wait ${h}, what port did you put your test API on?`,
  (h) => `Hey ${h}, can you review my commit when you're free?`,
  (h) => `${h}, did the staging deploy finish on your machine?`,
  (h) => `Bro ${h}, check your mic gain, you're clipping.`,
  (h) => `Hey ${h}, are you still in the Discord call?`,
  (h) => `${h}, did you push your database migration already?`,
  (h) => `Wait ${h}, can you share your screen on Discord?`,
  (h) => `Hey ${h}, did you see the latency numbers I posted in Slack?`,
];
for (let i = 0; i < 80; i++) {
  const h = humanNames[i % humanNames.length];
  const f = teammateTech[Math.floor(i / 8) % teammateTech.length];
  const active = i % 6 === 0 ? "Paseo" : "someone_else";
  addEx({
    group: `exp_teammate_${i}`, category: "exp_teammate_human",
    active, recent: active === "Paseo" ? pick(paseoPools) : pick(discordPools),
    text: f(h), label: "not_for_me",
  });
}

const casualDiscordAndGaming = [
  "Nice clutch, dude, I can't believe you won that.",
  "He's rotating over to A site right now!",
  "Wait, are we queuing another match or calling it?",
  "Dude, my frame rate just dipped during that explosion.",
  "Hold on guys, grabbing a refill from the kitchen.",
  "Hahaha, no shot that actually connected.",
  "Mute yourself while you're crunching chips, bro.",
  "See you guys tomorrow night, GG.",
  "Wait, did you see that trailer they dropped today?",
  "Honestly, that boss mechanic is super unfair.",
  "I'll drop the link in general chat in a sec.",
  "Your audio cut out for like three seconds there.",
  "Wait, who's hosting the lobby this time?",
  "Dude, check out the clip I just uploaded.",
  "Man, we're getting completely steamrolled this round.",
  "Let's grab food after this game wraps up.",
  "Wait, you've seriously never seen that movie?",
  "Haha, classic lag spike right when I peeked.",
  "Yeah I'm hopping off in like ten minutes.",
  "Bro, watch the flank behind you!",
  "Hold up, let me switch my Discord audio output.",
  "Wait, is your stream delayed by thirty seconds?",
  "That's hilarious, send me that screenshot.",
  "Okay, ready up whenever you're back.",
  "No way, he actually survived with one HP.",
  "Did anyone else get kicked back to the menu?",
  "Yeah, I'll be on earlier tomorrow.",
  "Wait, what time zone are you in again?",
  "Dude, that soundtrack slaps so hard.",
  "Alright, good games tonight everyone.",
];
casualDiscordAndGaming.forEach((text, i) => {
  addEx({
    group: `exp_gaming_${i}`, category: "exp_discord_gaming",
    active: "someone_else", recent: pick(discordPools), text, label: "not_for_me",
  });
});

// Sticky side-chat contrast (short conversational replies when active_listener === "someone_else")
const stickyRemarks = [
  "Yeah, totally.", "Wait, seriously?", "No way, really?", "Oh, makes sense.",
  "Haha, true.", "Fair enough.", "Wait, what did you say?", "That's wild.",
  "Oh yeah, forgot about that.", "Sounds good.", "Yeah, go ahead.", "Sure thing.",
  "Not really, no.", "Wait, hold on.", "Exactly, right?", "Dude, same.",
  "Oh nice!", "I mean, maybe.", "Right, totally.", "Yep, I'm here.",
  "Haha, nice one.", "Oh really?", "Wait, for real?", "Yeah, I saw that.",
];
stickyRemarks.forEach((text, i) => {
  addEx({
    group: `exp_sticky_${i}`, category: "exp_sticky_sidechat",
    active: "someone_else", recent: pick(discordPools), text, label: "not_for_me",
  });
});

const familyAndMuttering = [
  // Family / room
  "Dinner's going to be ready in ten minutes.",
  "Did you let the dog out into the backyard?",
  "Can you toss me my phone charger from the table?",
  "Good night, see you in the morning.",
  "Did the delivery driver leave the box on the porch?",
  "What time is our dentist appointment Thursday?",
  "Remember to lock the front door before heading up.",
  "Where did we keep the spare HDMI cables?",
  "Want anything from the grocery store?",
  "Could you lower the living room TV a tiny bit?",
  "I'll be right upstairs, just closing my laptop.",
  "Did you remember to start the dishwasher?",
  "Hey, did you grab the mail earlier?",
  "Let's take the dog for a walk before it rains.",
  "Can you turn off the kitchen light when you leave?",
  // Desk muttering / UI slips / self-narration
  "Ugh, opened the wrong browser window again.",
  "Where on earth did I set my glasses?",
  "Oops, minimized the editor by mistake.",
  "Why is my wireless mouse stuttering today?",
  "Man, my coffee went ice cold.",
  "One sec, plugging my headset in to charge.",
  "Dang it, mistyped my login PIN twice.",
  "Dragging this terminal over to the left monitor.",
  "My keyboard battery light is flashing red.",
  "Time to stretch, my neck is stiff.",
  "Oops, accidentally bumped the microphone arm.",
  "Why did Windows focus jump to Notepad?",
  "Need to grab a fresh glass of water.",
  "Ugh, glare is hitting the monitor right now.",
  "Wait, why is my desk fan rattling?",
  "Oops, hit insert instead of backspace again.",
  "Man, it's getting late, I should wrap up soon.",
  "Hold on, wiping dust off my screen.",
  "Where did my USB flash drive roll off to?",
  "Alright, taking a two minute break.",
];
familyAndMuttering.forEach((text, i) => {
  addEx({
    group: `exp_fam_mutter_${i}`, category: "exp_family_mutter",
    active: pick(["none", "Paseo", "someone_else"]),
    recent: i % 3 === 0 ? pick(paseoPools) : i % 3 === 1 ? pick(discordPools) : [],
    text, label: "not_for_me",
  });
});

// =========================================================================
// EXPANSION H: Natural WH-technical questions ("Why did...", "What caused...", "How does...") -> reply
//              AND unaddressed thinking/phrasing pauses ("Hold on, let me think...") -> keep_listening
// =========================================================================
const whTechQuestions = [
  "Why did the Postgres service fail to start after the reboot?",
  "Why is the Redis container throwing a connection refused error?",
  "What caused the TypeScript compiler to reject that generic type?",
  "How does SGLang handle LoRA scaling on mixed precision weights?",
  "Where is the retry backoff timeout configured in the proxy?",
  "Which process is holding port 8080 open right now?",
  "Why did the unit tests time out on the webhook suite?",
  "What does exit code 139 mean when running a C binary?",
  "Why is WSL using six gigabytes of RAM while idle?",
  "How many tokens does the compact prompt use per call?",
  "Why did the Docker daemon fail to initialize the NVIDIA runtime?",
  "What changed between commit A and HEAD on the main branch?",
  "Where are the Whisper model weights stored on disk?",
  "Which CUDA version is inside the nightly container image?",
  "Why did the nginx upstream return a 502 bad gateway?",
  "How much free VRAM is left when Whisper is running?",
  "What is causing the audio capture thread to drop frames?",
  "Why did pip fail to resolve that package dependency?",
  "How do I export a PyTorch classifier to ONNX format?",
  "Which firewall rule is blocking localhost port 30000?",
  "Why did the git rebase stop with a merge conflict?",
  "What is the difference between p50 and p95 latency here?",
  "Why did the SQLite migration lock the database file?",
  "How long did the warm cache container restart take?",
  "Where does the voice proxy write its rejected audio clips?",
  "Why is the JSON parser throwing an unexpected token error?",
  "What caused the OOM killer to terminate the training script?",
  "Which version of Node is currently on my system PATH?",
  "Why did the WebSocket client reconnect twice in one second?",
  "How does activation checkpointing cut training VRAM usage?",
  "What is the peak GPU temperature under full load?",
  "Why did PowerShell strip the quotes inside my bash command?",
  "Which directory has the cached speech transcripts?",
  "How can I verify the SHA256 digest of a downloaded shard?",
  "Why did the speaker embedding score drop on that clip?",
  "What does that stack overflow warning in the worker mean?",
  "Why is the frontend bundle suddenly three megabytes larger?",
  "How many epochs did the student model take to converge?",
  "Where is the systemd unit file for Docker located?",
  "Why did the fetch request abort after seven seconds?",
  "What is the default context length on a 16 gig GPU?",
  "Why did the linter complain about an unused import?",
  "How does knowledge distillation use soft teacher labels?",
  "Which environment variable switches the proxy to local mode?",
  "Why did the Windows scheduled task fail to launch WSL?",
  "What is taking up eighty gigabytes on the virtual disk?",
  "Why did the regex fail to match multiline strings?",
  "How fast is ONNX Runtime on CPU compared to CUDA?",
  "Why did the container stop ten seconds after my shell exited?",
  "What are the top three memory-consuming processes right now?",
];
whTechQuestions.forEach((text, i) => {
  const active = i % 3 === 0 ? "none" : i % 3 === 1 ? "Paseo" : "someone_else";
  addEx({
    group: `exp_whtech_${i}`, category: "exp_wh_tech",
    active,
    recent: active === "someone_else" ? pick(discordPools) : active === "Paseo" ? pick(paseoPools) : [],
    text, label: "reply",
  });
});

const unaddressedThinkingPauses = [
  "Hold on, give me a second to figure out how to explain this.",
  "Wait, let me organize my thoughts before I give you the steps.",
  "Hang on, trying to remember the exact wording I want.",
  "Give me one second, let me think through what to ask.",
  "Hold on, I'm trying to recall which module had that bug.",
  "Wait a sec, let me phrase this properly.",
  "Hang on a second, let me think about the best way to test this.",
  "One moment, figuring out which config flag we need to change.",
  "Hold on, let me check my notes for the exact command.",
  "Wait, let me think for a second about what I want you to check.",
  "Give me a moment to put this together.",
  "Hang on, let me figure out how to describe the error.",
  "Hold on, let me look at the screen so I read the right path.",
  "Wait a second, trying to remember the port number.",
  "Let me pause and think through the order of these steps.",
  "Hold on, I need a second to frame this question.",
  "Wait, let me double check what I actually want changed.",
  "One sec, gathering my thoughts here.",
  "Hang on, let me see which terminal window has the trace.",
  "Hold on, give me two seconds to remember the filename.",
  "Wait a sec, let me decide which branch we should diff.",
  "Pause for a second while I think through the prompt.",
  "Hold on, trying to remember what the error code was.",
  "Wait, let me think carefully before you run anything.",
  "Give me just a second to collect my thoughts.",
];
unaddressedThinkingPauses.forEach((text, i) => {
  const active = i % 3 === 0 ? "Paseo" : i % 3 === 1 ? "none" : "someone_else";
  addEx({
    group: `exp_thinkpause_${i}`, category: "exp_thinking_pause",
    active,
    recent: active === "Paseo" ? pick(paseoPools) : active === "someone_else" ? pick(discordPools) : [],
    text, label: "keep_listening",
  });
});

// =========================================================================
// 3. Final hard verification pass over EVERY example (0 exact, 0 4-gram overlap!)
// =========================================================================
for (const ex of examples) {
  const c1 = isContaminated(ex.state.last_part);
  const c2 = isContaminated(ex.state.said_so_far);
  if (c1 || c2) {
    throw new Error(`CONTAMINATION LEAKED: ${c1 || c2} in [${ex.group}] "${ex.state.last_part}"`);
  }
}

// 4. Stratified group-disjoint 88% train / 12% internal val split
const byCat = new Map();
for (const ex of examples) {
  if (!byCat.has(ex.category)) byCat.set(ex.category, new Map());
  const gmap = byCat.get(ex.category);
  if (!gmap.has(ex.group)) gmap.set(ex.group, []);
  gmap.get(ex.group).push(ex);
}

const train = [];
const val = [];
for (const [, gmap] of byCat.entries()) {
  const groups = [...gmap.keys()];
  for (let i = groups.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [groups[i], groups[j]] = [groups[j], groups[i]];
  }
  const valCount = Math.max(1, Math.round(groups.length * 0.12));
  const valSet = new Set(groups.slice(0, valCount));
  for (const g of groups) {
    if (valSet.has(g)) val.push(...gmap.get(g));
    else train.push(...gmap.get(g));
  }
}

const countLabels = (arr) => {
  const m = { reply: 0, keep_listening: 0, not_for_me: 0 };
  for (const x of arr) m[x.label]++;
  return m;
};

console.log(`[anti-contamination] PASSED: 0 exact & 0 4-gram overlaps across ${examples.length} examples (auto-filtered ${droppedContam} candidate overlaps) vs ${heldOutNorms.size} held-out strings!`);
console.log(`Train: ${train.length}`, countLabels(train));
console.log(`Val  : ${val.length}`, countLabels(val));

const outDir = path.join(DIR, "dataset");
fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, "train_raw.jsonl"), train.map((x) => JSON.stringify(x)).join("\n") + "\n");
fs.writeFileSync(path.join(outDir, "val_raw.jsonl"), val.map((x) => JSON.stringify(x)).join("\n") + "\n");
console.log(`Saved to ${outDir}`);
