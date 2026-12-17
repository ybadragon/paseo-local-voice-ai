// Builds a strictly disjoint train / internal-validation dataset for Nemotron 3.5 Decision LoRA fine-tuning.
// Enforces hard anti-contamination checks against ALL 65 held-out steps (benchmark-v2 + benchmark-v3)
// and ALL 8 real logged utterances (test_prompt_and_real.mjs) — zero exact matches and zero 4-gram overlaps!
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

// 2. Deterministic PRNG so dataset splits are 100% reproducible
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rng = mulberry32(20261216);
const pick = (arr) => arr[Math.floor(rng() * arr.length)];

// 3. Helper to build structured SystemOne state objects matching production server.mjs exactly
const examples = [];
let groupCounter = 0;

function addEx({ group, active = "none", recent = [], lastAssistant = null, buffered = [], text, label, category }) {
  const said = [...buffered, text].join(" ");
  const state = {
    assistant_name: "Paseo",
    active_listener: active,
    ...(lastAssistant ? { last_assistant_reply: lastAssistant } : {}),
    recent_conversation: recent.length ? recent.join("\n") : "(nothing yet)",
    said_so_far: said,
    last_part: text,
  };
  examples.push({ group, category, state, label });
}

// --- Background context pools ---
const discordChats = [
  ['user, to someone else: "Did you see that replay from last night?"'],
  ['user, to someone else: "Hold on, my mic was muted for a second."', 'user, to someone else: "Alright, can you hear me better now?"'],
  ['user, to someone else: "Wait, which map are we queuing next?"'],
  ['user, to someone else: "Honestly the new patch buffed shotguns way too hard."'],
  ['user, to someone else: "Yeah I grabbed tacos down the street earlier."'],
  ['user, to someone else: "You still in voice or did you step away?"'],
  ['user, to someone else: "Dude that boss fight took us forty minutes."'],
  ['user, to someone else: "Tell me when you load into the lobby."'],
];

const paseoChats = [
  ['user, to Paseo: "Inspect the nginx proxy configuration."'],
  ['user, to Paseo: "Run the integration test suite."'],
  ['user, to Paseo: "Summarize the recent pull request diff."'],
  ['user, to Paseo: "Check why the Postgres container exited."'],
  ['user, to Paseo: "Show me which process holds port 8080."'],
  ['user, to Paseo: "Explain how the retry middleware works."'],
];

const garbles = [
  "Passeo", "Posseo", "Basseo", "Pesao", "Pazo", "Pazzio", "Passio",
  "Baseo", "Peseo", "Vaseo", "Taseo", "Pazao", "Pacceo", "Pessio", "Poseo",
];

// =========================================================================
// CATEGORY 1: Direct assistant requests (clean name, garbled name, no name)
// =========================================================================
const directTasks = [
  "inspect the Dockerfile and explain which base image it uses.",
  "restart the Redis service and verify it accepts connections.",
  "explain why the TypeScript compiler failed on the router file.",
  "search the repo for any hardcoded localhost URLs.",
  "print the last twenty lines of the worker output.",
  "compare the staging config with the local environment variables.",
  "check if any background node processes are still running.",
  "summarize what changed in the database schema migration.",
  "run the linter across the frontend components folder.",
  "find where the session timeout constant is defined.",
  "open the package manifest and list the outdated dependencies.",
  "profile the startup script and see what takes longest.",
  "check disk usage on the WSL partition.",
  "verify whether port 5432 is listening on loopback.",
  "read the README in the scripts directory and summarize it.",
  "diff the current branch against origin main.",
  "explain what exit code 137 means in that container.",
  "check how much GPU memory is free right now.",
  "fix the broken import path in the telemetry helper.",
  "write a quick unit test for the date parser.",
  "tail the systemd journal for docker errors.",
  "show me which Python packages are installed in the venv.",
  "inspect the webhook payload validator for edge cases.",
  "disable verbose debug logging in the dev config.",
  "convert that CSV export into a clean JSON table.",
  "check why the CSS grid overflows on narrow viewports.",
  "list the largest files inside the build artifacts folder.",
  "tell me which git commit introduced that regression.",
  "format the modified Rust modules with rustfmt.",
  "verify the SHA256 checksum of the downloaded archive.",
  "check if Ollama has any models loaded in memory.",
  "refactor that retry loop so it uses exponential backoff.",
  "inspect the SQL query plan for the slow dashboard endpoint.",
  "add a five second timeout to the upstream health probe.",
  "show me the active firewall rules on this host.",
  "clean up the orphaned temporary folders in scratch.",
  "check why the WebSocket reconnect handler loops twice.",
  "summarize the memory usage breakdown from the last run.",
  "validate the YAML syntax in the CI workflow file.",
  "tell me what model quantization this checkpoint uses.",
];

directTasks.forEach((task, i) => {
  const g = `direct_${i}`;
  const mode = i % 4;
  if (mode === 0) {
    // Clean name
    const prefix = pick(["Paseo, ", "Hey Paseo, ", "Yo Paseo, ", "Okay Paseo, "]);
    addEx({
      group: g, category: "direct_clean",
      active: pick(["none", "Paseo", "someone_else"]),
      recent: i % 2 === 0 ? pick(paseoChats) : pick(discordChats),
      text: `${prefix}${task}`, label: "reply",
    });
  } else if (mode === 1) {
    // Garbled STT name (including after Discord chat!)
    const garble = garbles[i % garbles.length];
    const prefix = pick([`Hey ${garble}, `, `${garble}, `, `Yo ${garble}, `, `Okay ${garble}, `]);
    addEx({
      group: g, category: "direct_garbled",
      active: pick(["none", "Paseo", "someone_else"]),
      recent: i % 2 === 0 ? pick(discordChats) : pick(paseoChats),
      text: `${prefix}${task}`, label: "reply",
    });
  } else if (mode === 2) {
    // No name, switching from someone_else with clear coding intent!
    const cap = task[0].toUpperCase() + task.slice(1);
    addEx({
      group: g, category: "direct_noname_from_discord",
      active: "someone_else",
      recent: pick(discordChats),
      text: cap, label: "reply",
    });
  } else {
    // No name during active Paseo conversation
    const cap = task[0].toUpperCase() + task.slice(1);
    addEx({
      group: g, category: "direct_noname_active",
      active: "Paseo",
      recent: pick(paseoChats),
      text: cap, label: "reply",
    });
  }
});

// Add extra garbled-name short status/ping checks
const garblePings = [
  "Hey Posseo, are you still awake?",
  "Yo Basseo, can you hear me okay?",
  "Passeo, did you catch that?",
  "Hey Pazzio, what port is the proxy on?",
  "Pesao, check my GPU temperature.",
  "Hey Passio, pull up the error trace.",
  "Vaseo, restart the background daemon.",
  "Hey Taseo, are you ready?",
  "Okay Pazo, run the build again.",
  "Hey Poseo, show me the active containers.",
  "Hey Paseo, are you online right now?",
  "Yo Pazzio, are you picking up my voice?",
  "Okay Basseo, can you hear me?",
  "Hey Pesao, are you there?",
  "Posseo, did that last command go through?",
  "Hey Paseo, are you still connected?",
];
garblePings.forEach((text, i) => {
  addEx({
    group: `gping_${i}`, category: "direct_garbled_short",
    active: pick(["Paseo", "none", "someone_else"]),
    recent: i % 2 === 0 ? pick(paseoChats) : pick(discordChats),
    text, label: "reply",
  });
});

// =========================================================================
// CATEGORY 2: Direct replies / pushback / ideas responding to last_assistant_reply
// =========================================================================
const assistantFollowups = [
  {
    la: "I can increase the cache size to 4 GB or leave it at 2 GB. Which do you prefer?",
    u: "Leave it at two gigabytes so we keep enough room for Whisper.",
  },
  {
    la: "The migration script has three pending tables. Want me to apply them now?",
    u: "Not yet, show me the SQL first.",
  },
  {
    la: "I noticed the container restarted twice because of an OOM signal. Should I cap the memory fraction?",
    u: "Yeah, drop it to zero point five five and test again.",
  },
  {
    la: "We could hardcode a regex list of misspellings in the parser.",
    u: "Hardcoding regex patterns is way too brittle long term.",
  },
  {
    la: "The benchmark finished in 14 seconds with a 92 percent pass rate.",
    u: "Not bad, though I think we can push the accuracy higher with LoRA.",
  },
  {
    la: "Would you like me to clear the old log files before restarting?",
    u: "I'm not sure wiping the old logs is worth it yet.",
  },
  {
    la: "I found two copies of the config file, one in AppData and one in the repo.",
    u: "The repo one is what we should edit.",
  },
  {
    la: "That approach adds about 40 milliseconds of latency per call.",
    u: "Forty milliseconds feels too slow, let's try a shorter prompt.",
  },
  {
    la: "I can run the full test suite or just the unit tests for auth.",
    u: "Just the auth unit tests for now.",
  },
  {
    la: "Should I keep the temporary debug prints in the handler?",
    u: "Go ahead and strip them out.",
  },
  {
    la: "We can either train locally on your 5070 Ti or spin up a remote GPU.",
    u: "Everything has to run locally on my own machine.",
  },
  {
    la: "I've drafted the prompt rewrite. Any other tweaks before I benchmark it?",
    u: "Maybe test how it handles multi-step lists and third-person chatter.",
  },
  {
    la: "The voice gate dropped two utterances during the test.",
    u: "Interesting, what were the confidence scores on those?",
  },
  {
    la: "I can add a keepalive process so WSL doesn't shut down the container.",
    u: "That makes sense, let's wire that up cleanly.",
  },
  {
    la: "Both options give almost identical accuracy on validation.",
    u: "Then definitely pick the faster one.",
  },
  {
    la: "The JSON schema rejects nested objects in that field.",
    u: "Can we flatten them into plain strings without losing information?",
  },
  {
    la: "I finished patching the retry timeout to five seconds.",
    u: "Nice, now let's see if the flaky test passes.",
  },
  {
    la: "There's a warning about deprecated CUDA flags during startup.",
    u: "Ignore the warning for now unless it breaks inference.",
  },
  {
    la: "I could also add automatic speaker enrollment on the first three turns.",
    u: "Hold off on that until we finish the latency benchmark.",
  },
  {
    la: "Should I commit these benchmark scripts to the branch?",
    u: "Keep the scratch files out and only save the clean scripts.",
  },
  {
    la: "That model needs around 11 gigabytes of VRAM at 4K context.",
    u: "Sounds tight, let's check if it fits next to Whisper.",
  },
  {
    la: "One option is to lower the confidence threshold from 0.40 to 0.30.",
    u: "Things we should verify on the held-out suite first.",
  },
  {
    la: "I can switch the endpoint URL via an environment variable.",
    u: "Yeah, make it opt-in so Jev stays the default until we trust it.",
  },
  {
    la: "The container image is about twelve gigabytes compressed.",
    u: "No problem, I have plenty of space on WSL.",
  },
];

assistantFollowups.forEach((item, i) => {
  addEx({
    group: `followup_${i}`, category: "assistant_followup",
    active: "Paseo",
    lastAssistant: item.la,
    recent: pick(paseoChats),
    text: item.u, label: "reply",
  });
});

// =========================================================================
// CATEGORY 3: Multi-step announced lists (CRITICAL! Opener -> Intermediate -> Final!)
// =========================================================================
const multiStepLists = [
  {
    opener: "Can you inspect two services for me?",
    items: ["First, inspect the API gateway container.", "And second, verify the Postgres pooler."],
  },
  {
    opener: "I have three things that need updating.",
    items: ["First, bump the Node version in the workflow.", "Second, add the missing env var to the example file.", "And third, run the smoke tests."],
  },
  {
    opener: "Let me give you three files to inspect.",
    items: ["Number one, the nginx config.", "Number two, the systemd unit file.", "And number three, the startup script."],
  },
  {
    opener: "Paseo, I'm going to give you four tasks to handle.",
    items: ["First, pull the latest branch.", "Second, clear the build cache.", "Third, recompile the binary.", "And fourth, check the output hash."],
  },
  {
    opener: "Can you check three folders for me?",
    items: ["First the scripts directory.", "Second the templates folder.", "And third the migrations folder."],
  },
  {
    opener: "Hey Paseo, there are two bugs we need to look at.",
    items: ["First, the timeout crash on empty responses.", "And second, the duplicate log entries."],
  },
  {
    opener: "I need you to inspect three routes in the server.",
    items: ["First the login route.", "Second the refresh token handler.", "And third the logout endpoint."],
  },
  {
    opener: "Give me a sec, I have three checks for you to run.",
    items: ["Step one, verify disk space.", "Step two, check GPU memory.", "And step three, confirm port 30000 is open."],
  },
  {
    opener: "Hey Posseo, please review two pull requests.",
    items: ["First the caching refactor.", "Second the telemetry patch."],
  },
  {
    opener: "Okay Paseo, three quick things to verify.",
    items: ["One, check if Docker is running.", "Two, list the local images.", "Three, inspect the container logs."],
  },
  {
    opener: "I'm going to list four metrics I need in the report.",
    items: ["First, median latency.", "Second, p95 tail latency.", "Third, peak VRAM usage.", "And fourth, false trigger count."],
  },
  {
    opener: "Let's check two configs side by side.",
    items: ["First the development JSON.", "And second the production YAML."],
  },
  {
    opener: "Please audit three modules for memory leaks.",
    items: ["Start with the audio capture buffer.", "Next, check the WebSocket client.", "Finally, look at the event logger."],
  },
  {
    opener: "Hey Paseo, I have two questions about the benchmark.",
    items: ["First, how long did warm restart take?", "Second, how much WSL RAM was used?"],
  },
  {
    opener: "There are three scripts we should clean up.",
    items: ["First the old download helper.", "Second the temp probe.", "And third the unused parser."],
  },
  {
    opener: "Can you do three things before I wrap up?",
    items: ["First, stop the local inference container.", "Second, check nvidia-smi.", "And third, summarize the results in markdown."],
  },
  {
    opener: "Alright Paseo, let's walk through a quick deployment checklist.",
    items: ["First, verify the checksum on the weights.", "Second, confirm the LoRA adapter loads.", "And last, run a health check against localhost."],
  },
  {
    opener: "Paseo, I want to run two quick experiments.",
    items: ["First, test the full prompt at 4K context.", "And second, test the compact prompt."],
  },
  {
    opener: "I'm going to give you three commands to run in order.",
    items: ["First, fetch origin.", "Second, rebase onto main.", "And third, execute the test runner."],
  },
  {
    opener: "Hey Basseo, check three things in the database for me.",
    items: ["First, the active connection count.", "Second, the slowest query this hour.", "And third, the table bloat size."],
  },
  {
    opener: "Let's go through three settings in the YAML file.",
    items: ["First, the worker thread count.", "Second, the queue depth.", "Third, the retry delay."],
  },
  {
    opener: "I've got two Docker containers for you to check.",
    items: ["First, the Redis cache.", "Second, the background worker."],
  },
  {
    opener: "Paseo, let me list three endpoints to benchmark.",
    items: ["First, the health probe.", "Second, the search handler.", "And third, the export route."],
  },
  {
    opener: "Okay Posseo, four files need formatting.",
    items: ["First, server.mjs.", "Second, gate.mjs.", "Third, config.mjs.", "And fourth, logger.mjs."],
  },
  {
    opener: "There are two issues in the CI pipeline to check.",
    items: ["First, why the cache key missed.", "And second, why the artifacts upload timed out."],
  },
  {
    opener: "Let me give you three quick shell tasks.",
    items: ["First, check available RAM.", "Second, check disk usage.", "And third, check open sockets."],
  },
];

multiStepLists.forEach((ml, i) => {
  const g = `multilist_${i}`;
  const active = i % 3 === 0 ? "someone_else" : pick(["none", "Paseo"]);
  const recent = active === "someone_else" ? pick(discordChats) : pick(paseoChats);
  // Step 0: Opener -> keep_listening!
  addEx({ group: g, category: "list_opener", active, recent, buffered: [], text: ml.opener, label: "keep_listening" });
  const buf = [ml.opener];
  for (let j = 0; j < ml.items.length; j++) {
    const isLast = j === ml.items.length - 1;
    addEx({
      group: g,
      category: isLast ? "list_final_item" : "list_middle_item",
      active, recent,
      buffered: [...buf],
      text: ml.items[j],
      label: isLast ? "reply" : "keep_listening",
    });
    buf.push(ml.items[j]);
  }
});

// =========================================================================
// CATEGORY 4: Mid-clause pauses, attention-getters, thinking pauses -> keep_listening
//             Paired with their completion -> reply!
// =========================================================================
const midClausePairs = [
  { p1: "Open the environment config inside", p2: "the worker directory." },
  { p1: "Check the latest stack trace from", p2: "the nightly build container." },
  { p1: "Look at the memory settings in", p2: "my WSL config file." },
  { p1: "Please inspect the last migration under", p2: "the billing schema folder." },
  { p1: "Search the source tree for", p2: "any remaining references to port 8000." },
  { p1: "Before you delete that branch,", p2: "make sure the tag is pushed." },
  { p1: "So first please check", p2: "whether Redis is eating memory." },
  { p1: "Wait, let me remember which repo has", p2: "the audio capture service." },
  { p1: "Hold on Paseo,", p2: "okay yeah, inspect the docker compose file." },
  { p1: "Hey Paseo, give me a second,", p2: "alright go ahead and run the linter." },
  { p1: "Okay Paseo, pay attention,", p2: "restart the proxy and watch the logs." },
  { p1: "Yo Posseo, real quick,", p2: "tell me what CUDA version is installed." },
  { p1: "Okay assistant, wait one sec,", p2: "check the GPU temperature right now." },
  { p1: "Paseo, hold on while I check the filename,", p2: "it's called deploy_prod.sh, read it." },
  { p1: "Look inside the telemetry folder for", p2: "the JSON summary from Tuesday." },
  { p1: "I think we should measure the speed difference between", p2: "SGLang and vLLM on this card." },
  { p1: "Can you grep the nginx access log for", p2: "any 502 responses today?" },
  { p1: "Wait, before you apply that patch to", p2: "the scheduler, run the unit tests." },
  { p1: "Hey Paseo,", p2: "show me the top five processes by RAM." },
  { p1: "Yo Paseo, hang on,", p2: "check if the backup cron ran last night." },
  { p1: "Tell me why the TypeScript build failed on", p2: "the sidebar component." },
  { p1: "Let's check the git blame on", p2: "line forty of the auth middleware." },
  { p1: "So if we change the batch size to", p2: "sixteen, does VRAM stay under ten gigs?" },
  { p1: "Um, Paseo, let me think for a second,", p2: "just summarize the last three commits." },
  { p1: "Can you diff the old config against", p2: "the new one in staging?" },
  { p1: "Wait, where did we put the", p2: "calibration script for the classifier?" },
  { p1: "Okay Posseo, hold on a sec,", p2: "run the benchmark against localhost now." },
  { p1: "Hey Basseo, listen,", p2: "check why the webhook timed out." },
];

midClausePairs.forEach((pair, i) => {
  const g = `midclause_${i}`;
  const active = i % 3 === 0 ? "someone_else" : pick(["none", "Paseo"]);
  const recent = active === "someone_else" ? pick(discordChats) : pick(paseoChats);
  addEx({ group: g, category: "midclause_pause", active, recent, buffered: [], text: pair.p1, label: "keep_listening" });
  addEx({ group: g, category: "midclause_complete", active, recent, buffered: [pair.p1], text: pair.p2, label: "reply" });
});

// Standalone trailing-period Whisper pauses (Whisper often puts a period on mid-clause stops!)
const trailingPeriodPauses = [
  "Check the latest commit in.",
  "Inspect the error logs for.",
  "Open the config file under.",
  "Look up the function definition in.",
  "Search the project folder for.",
  "Wait, let me see which branch.",
  "So before you restart the.",
  "Can you compare the throughput between.",
  "Hold on, I need you to check.",
  "Alright Paseo, listen closely.",
  "Yo Paseo, pay attention for a sec.",
  "Hey Posseo, hold on.",
  "Okay Paseo, one second.",
  "Wait Paseo, don't run it yet, please first.",
  "Let me check which container is.",
];
trailingPeriodPauses.forEach((text, i) => {
  addEx({
    group: `trailpause_${i}`, category: "trailing_period_pause",
    active: i % 3 === 0 ? "someone_else" : pick(["none", "Paseo"]),
    recent: i % 3 === 0 ? pick(discordChats) : pick(paseoChats),
    text, label: "keep_listening",
  });
});

// =========================================================================
// CATEGORY 5: Third-person mentions & HYPOTHETICAL CONDITIONALS about Paseo/AI -> not_for_me!
// (CRITICAL! Addresses the #1 real failure mode of base Nemotron!)
// =========================================================================
const thirdPersonAboutPaseo = [
  // Hypothetical conditionals mentioning Paseo / garbles + real coding actions!
  "Whenever I tell Paseo to inspect the database, it answers almost instantly.",
  "When I tell Paseo to restart the docker container, it usually wakes up.",
  "Suppose I told Posseo to inspect the config, it might trigger.",
  "Whenever I tell Paseo to run the unit tests, it picks it up in sixty milliseconds.",
  "Suppose I asked Paseo to read the git diff, would it catch my voice?",
  "Even when I tell Basseo to check port 3000, it won't respond while muted.",
  "Watch, when I tell Paseo to check the build status, it replies automatically.",
  "When I say Paseo summarize the commits, the local model handles it.",
  "Whenever I ask Passeo to tail the server logs, it responds super fast.",
  "If you tell Paseo to explain an error, it uses the local GPU.",
  "I bet if I told Pesao to inspect the migrations, it would pick that up.",
  "When someone else says Paseo check the logs, speaker verification blocks them.",
  "So if I instruct the assistant to restart the worker, it routes through SGLang.",
  "Whenever I ask my local bot to inspect my branches, it filters out Discord first.",
  "If you ask Pazzio to inspect the cache, let's see if it hears you.",
  "Like if I were to tell Paseo to debug that crash, it'd run right here.",
  "Yeah, when someone tells Paseo to open the README, it triggers immediately.",
  "Wait, what happens when I tell Paseo to run the linter while we're in Discord?",
  "I wonder if I tell Paseo to check the VRAM, does it hear you too?",
  "Even when I mention Paseo checking the logs, it's supposed to ignore third person.",
  "Think about it, asking Paseo to profile the server wouldn't even hit the cloud.",
  "Honestly, telling Posseo to grep the errors locally saves so much latency.",
  "Wait, would saying Paseo check docker wake it up mid-sentence while talking to you?",
  "Notice how saying the word Paseo to you right now didn't wake it up.",
  "If my buddy asks Paseo to run a build, the voiceprint rejects him.",
  "Any time I have Basseo verify the checksums, it finishes locally.",
  // Past / ongoing third-person reports to a friend about Paseo
  "I had Paseo inspect my docker logs yesterday and it found the bug immediately.",
  "Dude, Paseo hasn't false-triggered once while we've been playing.",
  "Bro, I'm telling Paseo to benchmark the new Nvidia model tonight.",
  "Hold on guys, I'm asking the assistant to fix my nginx config right now.",
  "Look, Paseo completely ignored our whole conversation about dinner.",
  "Yeah, I trained a tiny LoRA for Paseo on my 5070 Ti.",
  "My voice gate with Paseo is running totally locally now, no cloud API.",
  "Wait, did Paseo just pick up what I said to you?",
  "Haha, Paseo thought I was talking to it a minute ago.",
  "Yesterday I asked Paseo to clean up the temp folder and it knocked it out.",
  "Seriously, Paseo didn't wake up at all while we were chatting.",
  "Let me mute Discord for a second so I can talk to Paseo.",
  "Right now I'm testing whether Posseo ignores me when I talk to you guys.",
  "The whole point of Paseo's gate is that talking about Paseo shouldn't trigger it.",
  "Yeah, the AI assistant runs right next to Whisper on my graphics card.",
  "I switched Paseo from the cloud gate to a local model and it's way faster.",
  "Man, Whisper always spells Paseo weird when I talk fast.",
  "No, I wasn't talking to you, I was telling Paseo to check the build.",
  "Hold up, let me finish asking the coding assistant about this bug.",
  "Look at the terminal, Paseo stayed totally quiet during that whole rant.",
  "I showed my teammate how Paseo buffers unfinished sentences until I finish.",
  "Wait, Paseo just responded even though I was only explaining how it works.",
  "My local Nemotron setup for Paseo uses about eleven gigs of VRAM.",
  "Even when I talk about Paseo updating configs, it should stay silent.",
];

thirdPersonAboutPaseo.forEach((text, i) => {
  addEx({
    group: `thirdperson_${i}`, category: "third_person_paseo",
    active: i % 4 === 0 ? "none" : "someone_else",
    recent: pick(discordChats),
    text, label: "not_for_me",
  });
});

// =========================================================================
// CATEGORY 6: Teammate / Discord / gaming / family chat & desk muttering -> not_for_me
// =========================================================================
const teammateAndDiscord = [
  "Hey Ethan, did you merge that hotfix into staging already?",
  "Dave, is your local server still crashing on startup?",
  "Sarah, can you review my pull request when you get a minute?",
  "Hey Kyle, did the staging deploy finish on your end?",
  "Wait, Chris, what port did you bind the test database to?",
  "Bro, check your mic gain, you're peaking every time you laugh.",
  "Wait, let me hop in voice with the guys for five minutes.",
  "Nice shot, man, that was insane.",
  "Are we running another round or calling it a night?",
  "Dude, your stream is lagging like crazy right now.",
  "What's so funny over there, Alex?",
  "Wait, you've never tried pickled radishes before?",
  "Hold on guys, I'm grabbing a fresh cup of water.",
  "Did anyone else just get disconnected from the lobby?",
  "Yeah, I'll send you the link in Discord chat right now.",
  "Hahaha, no way that actually worked.",
  "Wait, mute yourself if you're eating chips, bro.",
  "See you guys tomorrow night, have a good one.",
  "Hey Jake, are you still on the call?",
  "Bro, don't peek mid, he's holding that angle with a sniper.",
  "Can you hear my mechanical keyboard through the noise gate?",
  "Yeah, I'm almost done with work, give me ten minutes.",
  "Wait, did Tyler say he's joining us tonight?",
  "That movie ending made zero sense, honestly.",
];

teammateAndDiscord.forEach((text, i) => {
  addEx({
    group: `discord_${i}`, category: "discord_teammate",
    active: i % 5 === 0 ? "Paseo" : "someone_else",
    recent: i % 5 === 0 ? pick(paseoChats) : pick(discordChats),
    text, label: "not_for_me",
  });
});

const familyAndRoom = [
  "Dinner's going to be ready in about fifteen minutes.",
  "Did you remember to let the dog back inside?",
  "Can you grab my charger from the kitchen counter?",
  "Good night, sleep well, I'll see you in the morning.",
  "Did the package from Amazon show up yet?",
  "Hey honey, what time is the appointment tomorrow?",
  "Don't forget to lock the back door before bed.",
  "Where did we put the extra AAA batteries?",
  "Want me to pick up groceries on the way home?",
  "Turn the hallway light off when you come upstairs.",
  "I'll be right down, just finishing one last thing.",
  "Can you turn the TV volume down just a tiny bit?",
];

familyAndRoom.forEach((text, i) => {
  addEx({
    group: `family_${i}`, category: "family_room",
    active: pick(["none", "someone_else", "Paseo"]),
    recent: i % 2 === 0 ? pick(discordChats) : [],
    text, label: "not_for_me",
  });
});

const deskMuttering = [
  "Ugh, opened the wrong spreadsheet tab again.",
  "Where on earth did I put my headphones?",
  "Oops, accidentally minimized the terminal.",
  "Why is my scroll wheel acting weird today?",
  "Man, my coffee went completely cold.",
  "One sec, plugging my phone into the dock.",
  "Dang it, typoed my password twice in a row.",
  "Let me move this window over to the right monitor.",
  "My mouse battery indicator is blinking red.",
  "Stretch break, my shoulders are stiff.",
  "Wait, why did num lock turn off?",
  "Alright, time to grab a snack.",
  "Oops, bumped the mic arm.",
  "Ugh, sunlight is glaring right on my screen.",
];

deskMuttering.forEach((text, i) => {
  addEx({
    group: `mutter_${i}`, category: "desk_muttering",
    active: pick(["none", "Paseo", "someone_else"]),
    recent: i % 3 === 0 ? pick(paseoChats) : [],
    text, label: "not_for_me",
  });
});

// Sticky side-chat ambiguous short remarks when active_listener === "someone_else"
const stickySideChat = [
  "Yeah, totally agree.",
  "Wait, seriously?",
  "No way, really?",
  "Oh, that makes sense.",
  "Hmm, interesting.",
  "Fair enough, yeah.",
  "Wait, what did you say?",
  "That's pretty wild.",
  "Oh yeah, I forgot about that.",
  "Sounds good to me.",
];
stickySideChat.forEach((text, i) => {
  addEx({
    group: `sticky_${i}`, category: "sticky_sidechat",
    active: "someone_else",
    recent: pick(discordChats),
    text, label: "not_for_me",
  });
});

// Extra diverse direct coding & desktop requests (context-varied)
const extraCodingRequests = [
  "check how many CPU cores WSL can see right now.",
  "kill the stale python process listening on port 9000.",
  "summarize the diff in the authentication controller.",
  "list which git branches have already been merged.",
  "inspect the docker daemon configuration file.",
  "measure how fast the SQLite query runs with an index.",
  "add retry logic around the HTTP health check.",
  "list every environment variable referenced in the server.",
  "explain why the CORS preflight returned 403.",
  "check whether hardware FP4 kernels are active.",
  "find all TODO comments left inside the worker package.",
  "rename the benchmark output directory to include the date.",
  "verify that the SSL certificate isn't expired.",
  "run the TypeScript type checker without emitting files.",
  "dump the last fifteen lines from the reverse proxy error log.",
  "check how much swap space Ubuntu is using.",
  "explain the difference between p50 and p95 in that report.",
  "create a backup copy of the JSON settings before editing.",
  "check if any zombie containers are still hanging around.",
  "compare the token counts between the two prompt versions.",
  "turn off verbose trace output in the worker daemon.",
  "search the codebase for deprecated fetch timeout helpers.",
  "check what driver version nvidia-smi reports.",
  "read the top fifty lines of the training loss log.",
  "explain why AdamW uses extra GPU memory during training.",
  "verify that the checkpoint safetensors hash matches.",
  "list the open TCP ports inside Ubuntu right now.",
  "check whether systemd is PID 1 in WSL.",
  "explain the latest edits in the voice pipeline.",
  "inspect why the audio clip tripped the repetition filter.",
];
extraCodingRequests.forEach((task, i) => {
  const g = `extradirect_${i}`;
  const m = i % 3;
  const text = m === 0
    ? `${pick(["Paseo, ", "Hey Paseo, "])}${task}`
    : m === 1
      ? `Hey ${garbles[(i + 3) % garbles.length]}, ${task}`
      : task[0].toUpperCase() + task.slice(1);
  addEx({
    group: g, category: "extra_direct",
    active: m === 2 ? pick(["Paseo", "someone_else"]) : pick(["none", "Paseo", "someone_else"]),
    recent: m === 2 ? pick(discordChats) : pick(paseoChats),
    text, label: "reply",
  });
});

// Extra contrast pairs: unfinished attention/thinking pauses vs finished one-liners
const extraPauses = [
  { p1: "Wait a second Paseo, let me pull up", p2: "the benchmark JSON so you can compare them." },
  { p1: "Okay Posseo, hang on while I find", p2: "the exact error message from last night." },
  { p1: "Let's check the training metrics for", p2: "epoch two on the validation split." },
  { p1: "Can you open the file located at", p2: "C colon users brian scripts deploy dot ps1?" },
  { p1: "First thing I need you to inspect is", p2: "why the LoRA pool ran out of VRAM." },
  { p1: "Before we deploy the updated adapter,", p2: "let's verify zero false triggers on Discord chat." },
  { p1: "Paseo, hold on,", p2: "alright go ahead and print the latency table." },
  { p1: "Hey Basseo, give me two seconds,", p2: "okay check if Whisper is still loaded." },
  { p1: "So after the container restarts, please", p2: "run a single smoke test against localhost." },
  { p1: "Wait, which directory did we save", p2: "the trained safetensors adapter into?" },
  { p1: "I'm thinking we should adjust the", p2: "learning rate schedule to cosine decay." },
  { p1: "Look inside the latest build log for", p2: "any CUDA out of memory warnings." },
  { p1: "Hey Paseo, wait a moment,", p2: "can you confirm the GPU temperature dropped?" },
  { p1: "Before you shut down the server,", p2: "save the summary metrics to disk." },
  { p1: "Can you check whether the script in", p2: "the tuning folder ran without errors?" },
  { p1: "Alright Posseo, quick question about", p2: "how SGLang handles LoRA scaling." },
];
extraPauses.forEach((pair, i) => {
  const g = `extrapause_${i}`;
  const active = i % 2 === 0 ? "Paseo" : "someone_else";
  const recent = active === "someone_else" ? pick(discordChats) : pick(paseoChats);
  addEx({ group: g, category: "extra_pause", active, recent, buffered: [], text: pair.p1, label: "keep_listening" });
  addEx({ group: g, category: "extra_pause_done", active, recent, buffered: [pair.p1], text: pair.p2, label: "reply" });
});

// Extra not_for_me: casual chatter, gaming, third-person AI discussion, desk muttering
const extraNotForMe = [
  "Wait, did you hear that thunder outside?",
  "Dude, my ping just spiked to two hundred.",
  "One second, refilling my water bottle real quick.",
  "Yeah, I'm going to grab some sleep after this game.",
  "Hey Sam, did your PR pass CI yet?",
  "Bro, he's right behind the crate on B site!",
  "Haha, my cat just stepped right across the spacebar.",
  "No way, you actually beat that level on hard mode?",
  "Wait, are we ordering pizza or Thai food tonight?",
  "Oh man, I totally forgot to charge my headset.",
  "Even if someone mentions Paseo in passing, it's trained to stay quiet.",
  "Look, whenever I talk about Paseo running locally, it ignores me cleanly.",
  "Yeah I showed my friend how Paseo filters out voice chat.",
  "If a teammate talks about Paseo restarting docker, nothing happens.",
  "Watch, talking about Paseo checking git status won't trigger a reply.",
  "Seriously, having Paseo ignore third-person chatter makes Discord usable.",
  "Ugh, Windows update wants to reboot right now.",
  "Where did I toss my reading glasses?",
  "Oops, dragged that pane onto the wrong desktop.",
  "Man, my chair squeaks every time I lean back.",
  "Wait, let me turn down the room fan a notch.",
  "Nice, only five minutes left on the timer.",
  "Hey Noah, can you hear any echo on my mic?",
  "Bro, save your ult for the next team fight.",
  "Yeah, I'll call you back after lunch.",
  "Did you remember to turn off the porch light?",
  "Hahaha, classic Windows networking moment.",
  "Wait, who left the garage door half open?",
  "Let me switch headphones, these ones are dying.",
  "Okay guys, I'm hopping off for the night, catch you later.",
];
extraNotForMe.forEach((text, i) => {
  addEx({
    group: `extranfm_${i}`, category: "extra_not_for_me",
    active: i % 4 === 0 ? "none" : "someone_else",
    recent: i % 4 === 0 ? [] : pick(discordChats),
    text, label: "not_for_me",
  });
});

// Standalone engineering critiques, design feedback, and context updates (no last_assistant_reply required!)
const standaloneEngineeringFeedback = [
  "I think that timeout is still way too aggressive for slow disk reads.",
  "Honestly, thirty percent accuracy on that split isn't good enough to ship.",
  "Oh right, I updated the API key in the local env file five minutes ago.",
  "By the way, I bumped the context window to 4K before restarting.",
  "Actually, keeping the batch size at sixteen makes way more sense on this GPU.",
  "I feel like the threshold needs tuning because false drops are worse than slow replies.",
  "Wait, I forgot to mention I switched the container port to 30001 earlier.",
  "That calibration curve still looks slightly overconfident on edge cases.",
  "Yeah, I'm not convinced rank 32 is worth the extra VRAM over rank 8.",
  "Oh, also I moved the model weights into Ubuntu home models earlier.",
  "Personally I think we should prioritize zero false triggers over shaving five milliseconds.",
  "Remember I disabled the Redis cache in the staging config this morning.",
  "That retry delay feels too long, half a second should be plenty.",
  "I don't think running two GPU containers at once will fit in sixteen gigs.",
  "Oh right, I already installed the NVIDIA container toolkit in WSL.",
  "Ideas we can explore next time we retrain the adapter.",
  "Notes to keep in mind when we wire this into the daemon.",
  "Stuff we should double check before making local mode the default.",
  "Just a heads up, I renamed the staging database table to events_v2.",
  "Yeah, fifty percent option shuffling makes total sense for preventing letter bias.",
  "I think the confidence cutoff definitely needs tightening for side chat.",
  "Oh, I cleared out the old Triton cache directory before starting this run.",
  "Honestly, sixty milliseconds is already fast enough that I won't notice it.",
  "Wait, I changed the whisper binary path in my config last week.",
];
standaloneEngineeringFeedback.forEach((text, i) => {
  addEx({
    group: `engfb_${i}`, category: "engineering_feedback",
    active: i % 2 === 0 ? "Paseo" : "none",
    recent: i % 3 === 0 ? [] : pick(paseoChats),
    text, label: "reply",
  });
});

// =========================================================================
// 4. HARD ANTI-CONTAMINATION CHECK against ALL 65 held-out + 8 real test utterances!
// =========================================================================
let violations = 0;
for (const ex of examples) {
  const n = norm(ex.state.last_part);
  if (heldOutNorms.has(n)) {
    console.error(`CONTAMINATION (EXACT): [${ex.group}] "${ex.state.last_part}"`);
    violations++;
  }
  const w = n.split(" ");
  for (let i = 0; i <= w.length - 4; i++) {
    const gram = w.slice(i, i + 4).join(" ");
    if (heldOut4Grams.has(gram)) {
      console.error(`CONTAMINATION (4-GRAM "${gram}"): [${ex.group}] "${ex.state.last_part}"`);
      violations++;
      break;
    }
  }
}
if (violations > 0) {
  throw new Error(`FAILED anti-contamination check with ${violations} overlap(s)! Fix before training.`);
}
console.log(`[anti-contamination] PASSED: 0 exact matches and 0 4-gram overlaps across ${examples.length} examples vs ${heldOutNorms.size} held-out test utterances!`);

// =========================================================================
// 5. Group-disjoint 85% train / 15% internal validation split (stratified by category)
// =========================================================================
const byCat = new Map();
for (const ex of examples) {
  if (!byCat.has(ex.category)) byCat.set(ex.category, new Map());
  const gmap = byCat.get(ex.category);
  if (!gmap.has(ex.group)) gmap.set(ex.group, []);
  gmap.get(ex.group).push(ex);
}

const train = [];
const val = [];
for (const [cat, gmap] of byCat.entries()) {
  const groups = [...gmap.keys()];
  // Deterministic shuffle
  for (let i = groups.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [groups[i], groups[j]] = [groups[j], groups[i]];
  }
  const valCount = Math.max(1, Math.round(groups.length * 0.16));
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

console.log(`Train: ${train.length} examples`, countLabels(train));
console.log(`Val  : ${val.length} examples`, countLabels(val));

const outDir = path.join(DIR, "dataset");
fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, "train.jsonl"), train.map((x) => JSON.stringify(x)).join("\n") + "\n");
fs.writeFileSync(path.join(outDir, "val.jsonl"), val.map((x) => JSON.stringify(x)).join("\n") + "\n");
console.log(`Saved train.jsonl and val.jsonl to ${outDir}`);
