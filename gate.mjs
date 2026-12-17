// Shared transcript cleanup, conversation-state helper, Jev TURN_Q definition,
// and empirically tuned decision policy used by server.mjs and tuning evaluators.
// Zero hardcoded name-misspelling regexes: relies on intent + conversation context.

export const ASSISTANT_NAME = process.env.ASSISTANT_NAME || "Paseo";
// Minimal 1-word prompt helps Whisper spell "Paseo" accurately without causing silence echoes
// when paired with -mc 0 -sns --no-speech-thold 0.6.
export const WHISPER_PROMPT = process.env.PASEO_WHISPER_PROMPT ?? `${ASSISTANT_NAME}.`;

// Whisper often hallucinates short polite/filler lines on silence or clicks.
export const NOISE_RE = /^\W*(thank you( for watching)?|thanks|you|bye|okay|\[.*\]|\(.*\))\W*$/i;

export function isRepetitionLoop(raw) {
  const words = String(raw || "")
    .toLowerCase()
    .replace(/[^\w\s]/g, " ")
    .split(/\s+/)
    .filter(Boolean);
  if (words.length < 4) return false;
  let streak = 1;
  for (let i = 1; i < words.length; i++) {
    if (words[i] === words[i - 1]) {
      streak++;
      if (streak >= 4) return true;
    } else {
      streak = 1;
    }
  }
  return false;
}

export function cleanTranscript(raw) {
  if (isRepetitionLoop(raw)) return "";
  const lines = String(raw || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  while (lines.length && NOISE_RE.test(lines[0])) lines.shift();
  while (lines.length && NOISE_RE.test(lines[lines.length - 1])) lines.pop();
  return lines.join(" ").trim();
}

export function inferActiveListener(recentTalk, assistantName = ASSISTANT_NAME) {
  if (!recentTalk || !recentTalk.length) return "none";
  for (let i = recentTalk.length - 1; i >= 0; i--) {
    if (recentTalk[i].startsWith(`user, to ${assistantName}:`)) return assistantName;
    if (recentTalk[i].startsWith("user, to someone else:")) return "someone_else";
  }
  return "none";
}

export const TURN_Q = {
  type: "choice",
  instructions:
    `Decide if the user's latest speech (\`last_part\`, appended to \`said_so_far\`) is meant for the coding/desktop assistant ${ASSISTANT_NAME} (\`reply\` or \`keep_listening\`), or is \`not_for_me\` (talking to someone else, or muttering out loud). ` +
    `STT often misspells '${ASSISTANT_NAME}' as an odd/unfamiliar word (or omits it). Never reject a technical or assistant request because an opening word looks strange. ` +
    `Always judge by INTENT + CONTEXT (\`active_listener\`, \`last_assistant_reply\`, \`recent_conversation\`): ` +
    `- Asking to check, show, explain, restart, test, debug, or edit code/logs/ports/configs/models, or replying/pushing back/giving follow-up ideas directly to \`last_assistant_reply\`, is \`reply\`—even without naming ${ASSISTANT_NAME} or even if \`active_listener\` was \`someone_else\`. ` +
    `- Chatting with friends/family, asking a teammate what *they* did, describing ${ASSISTANT_NAME} in third person to someone else, or muttering about physical/UI slips is \`not_for_me\`. ` +
    `- Mid-sentence stops or unfinished lists are \`keep_listening\`.`,
  criteria: {
    reply: {
      what:
        `A finished coding/desktop/assistant request, question, feedback, or follow-up comment/reply to \`last_assistant_reply\`—regardless of whether ${ASSISTANT_NAME} is named cleanly, garbled by STT, or omitted`,
      not_for:
        `Mid-sentence pauses, unfinished announced lists, human conversation, asking a friend what they did, third-person reports about ${ASSISTANT_NAME} to a friend, or desk muttering`,
      examples: [
        `${ASSISTANT_NAME}, can you hear me?`,
        "Hey Pazz, inspect the config and tell me what port it uses.",
        "Check my git status and summarize what changed.",
        "Can you turn off notification sounds in Paseo?",
        "Hold on. Okay, go ahead and run the tests.",
        "What does that error mean?",
        "That response felt too slow, let's tighten the timeout.",
        "I'm not sure changing the prompt that way is worth it.",
        "Search my documents folder for. The tax PDF from last year.",
        "Check two files for me. First the readme. And second the license.",
      ],
    },
    keep_listening: {
      what:
        "The user stopped mid-clause, said hold on while thinking, or is partway through an announced multi-step list",
      not_for:
        "A complete request, follow-up idea, or list whose final item was just spoken (reply), or side-talk/muttering (not_for_me)",
      examples: [
        "Take a look at my recent Claude sessions in",
        "Wait, let me check which folder it's in",
        "So first I want you to",
        `Hey ${ASSISTANT_NAME},`,
        "Okay assistant, hold on,",
        "I'm going to give you three things to change.",
        "I'm going to give you three things to change. First the header.",
        "I'm going to give you three things to change. First the header. Second the footer.",
      ],
    },
    not_for_me: {
      what:
        `Spoken to a friend/teammate/family (including asking a teammate what they did), third-person commentary to a friend about what ${ASSISTANT_NAME} did/missed or what the user is telling the AI, or standalone self-narration/desk muttering`,
      not_for:
        `Requests/questions asking the assistant to inspect/explain/run/check something, or direct replies/feedback to \`last_assistant_reply\``,
      examples: [
        "Ha, it got that one wrong.",
        "Jordan, you still there?",
        "Hey Trevor, did you already merge your PR?",
        "Wait, let me talk to my friend on Discord for a sec.",
        "Check your headset, you're cutting out.",
        "Nice shot, man.",
        "Ugh, where did I put my coffee.",
        "Stepping away for a minute, brb.",
        "I accidentally hit caps lock again.",
        "My keyboard battery is getting low.",
        "Wait, I moved that window to the other monitor.",
        `I mentioned to ${ASSISTANT_NAME} yesterday to clean that folder, and it did a decent job.`,
        `Sam, it hasn't triggered ${ASSISTANT_NAME} once while we've been chatting.`,
        "Yeah, I'm telling the assistant to check the server right now.",
      ],
    },
  },
};

export const COMPACT_TURN_Q = {
  type: "choice",
  instructions:
    `Classify whether the user's latest speech (\`last_part\`, appended to \`said_so_far\`) is a finished turn for coding/desktop assistant ${ASSISTANT_NAME} (\`reply\`), an unfinished turn/pause/list for ${ASSISTANT_NAME} (\`keep_listening\`), or speech not directed at ${ASSISTANT_NAME} (\`not_for_me\`, including chatting with others, third-person mentions/hypotheticals about ${ASSISTANT_NAME}, or desk muttering). Judge by intent and context (\`active_listener\`, \`last_assistant_reply\`, \`recent_conversation\`); STT often garbles or omits '${ASSISTANT_NAME}'.`,
  criteria: {
    reply:
      `Finished request, question, feedback, follow-up to \`last_assistant_reply\`, or final item of a list meant for ${ASSISTANT_NAME}`,
    keep_listening:
      `Unfinished clause, attention-getter, thinking pause, or non-final step of an announced multi-step list for ${ASSISTANT_NAME}`,
    not_for_me:
      `Spoken to a person, third-person comment or hypothetical about ${ASSISTANT_NAME}/AI, or standalone desk muttering`,
  },
};

export function applyDecisionRule(turn, { activeListener, hasBuffered = false } = {}) {
  if (!turn) return "reply";
  const choice = turn.choice || "reply";
  const p = turn.probabilities || {};
  // Asymmetric hysteresis when already talking to someone else (for fresh segments, not
  // continuations of an already-accepted keep_listening buffer).
  if (
    !hasBuffered &&
    activeListener === "someone_else" &&
    choice === "reply" &&
    typeof turn.confidence === "number" &&
    turn.confidence < 0.40 &&
    (p.not_for_me ?? 0) >= 0.40
  ) {
    return "not_for_me";
  }
  // Even during an active Paseo chat, if reply vs not_for_me is nearly tied, err on not_for_me.
  if (
    !hasBuffered &&
    choice === "reply" &&
    typeof turn.confidence === "number" &&
    turn.confidence < 0.30 &&
    (p.not_for_me ?? 0) >= 0.40
  ) {
    return "not_for_me";
  }
  // When Jev picks reply with low confidence and substantial keep_listening probability,
  // hold for the next segment rather than cutting the user off prematurely.
  if (
    choice === "reply" &&
    typeof turn.confidence === "number" &&
    turn.confidence < 0.35 &&
    (p.keep_listening ?? 0) >= 0.25
  ) {
    return "keep_listening";
  }
  return choice;
}
