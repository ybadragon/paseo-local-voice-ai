#!/usr/bin/env python3
"""
Blinded evaluation of a trained local student classifier on the EXACT 65 held-out WAV steps
(benchmark-v2 + benchmark-v3 cached STT) and 8 real logged utterances.
Measures: cold-start load time (from disk to ready), steady-state GPU VRAM, p50/p95 latency,
and accuracy (raw & post-rule, falseDrop, falseTrig) matching gate.mjs identically.
"""
import argparse, json, os, re, time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ["reply", "keep_listening", "not_for_me"]
NOISE_RE = re.compile(r"^\W*(thank you( for watching)?|thanks|you|bye|okay|\[.*\]|\(.*\))\W*$", re.I)


def is_repetition_loop(raw):
    words = re.sub(r"[^\w\s]", " ", str(raw or "").lower()).split()
    if len(words) < 4:
        return False
    streak = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            streak += 1
            if streak >= 4:
                return True
        else:
            streak = 1
    return False


def clean_transcript(raw):
    if is_repetition_loop(raw):
        return ""
    lines = [l.strip() for l in re.split(r"\r?\n", str(raw or "")) if l.strip()]
    while lines and NOISE_RE.match(lines[0]):
        lines.pop(0)
    while lines and NOISE_RE.match(lines[-1]):
        lines.pop()
    return " ".join(lines).strip()


def infer_active(recent):
    for line in reversed(recent or []):
        if line.startswith("user, to Paseo:"):
            return "Paseo"
        if line.startswith("user, to someone else:"):
            return "someone_else"
    return "none"


def apply_decision_rule(turn, active_listener, has_buffered=False):
    choice = turn["choice"]
    conf = turn["confidence"]
    p = turn["probabilities"]
    if not has_buffered and active_listener == "someone_else" and choice == "reply" and conf < 0.40 and p.get("not_for_me", 0) >= 0.40:
        return "not_for_me"
    if not has_buffered and choice == "reply" and conf < 0.30 and p.get("not_for_me", 0) >= 0.40:
        return "not_for_me"
    if choice == "reply" and conf < 0.35 and p.get("keep_listening", 0) >= 0.25:
        return "keep_listening"
    return choice


def format_state(state: dict) -> str:
    parts = [
        f"assistant: {state.get('assistant_name', 'Paseo')}",
        f"active_listener: {state.get('active_listener', 'none')}",
    ]
    if state.get("last_assistant_reply"):
        parts.append(f"last_assistant_reply: {state['last_assistant_reply']}")
    parts.append(f"recent_conversation:\n{state.get('recent_conversation', '(nothing yet)')}")
    parts.append(f"said_so_far: {state.get('said_so_far', '')}")
    parts.append(f"last_part: {state.get('last_part', '')}")
    return "\n".join(parts)


REAL_CASES = [
    {"name": "tupaccio_after_paseo", "active": "Paseo", "recent": ['user, to Paseo: "I understand that background noise will still trigger you to stop your turn."'], "text": "Hey, Tupaccio, check the logs.", "want": "reply"},
    {"name": "payco_after_paseo", "active": "Paseo", "recent": ['user, to Paseo: "Do you have example sentences?"'], "text": "Hey, PayCO, check my Git status and summarize the recent changes.", "want": "reply"},
    {"name": "pacio_after_paseo", "active": "Paseo", "recent": ['user, to Paseo: "Check the logs."'], "text": "Hey Pacio, are you listening?", "want": "reply"},
    {"name": "cardboard_about_paseo", "active": "someone_else", "recent": ['user, to someone else: "You have never had a radish?"'], "text": "This entire time I've been talking to you Cardboard, it hasn't been picked up by Paseo.", "want": "not_for_me"},
    {"name": "buffer_feedback", "active": "Paseo", "lastAssistant": "One tiny thing I noticed: so if you'd like, I can also clear any leftover buffer.", "recent": ['user, to Paseo: "Hey, Paseo, look into the logs."'], "text": "I don't know if it makes sense to clear the leftover buffer or not.", "want": "reply"},
    {"name": "fine_tuning_suggestion", "active": "Paseo", "lastAssistant": "One tiny thing I noticed: so if you'd like, I can also clear any leftover buffer.", "recent": ['user, to Paseo: "I don\'t know if it makes sense to clear the leftover buffer or not."'], "text": "Things you can try when you're doing more fine tuning.", "want": "reply"},
    {"name": "no_name_pushback", "active": "Paseo", "lastAssistant": "I'll add both of those spellings to the name normalizer right now.", "recent": ['user, to Paseo: "Check the logs."'], "text": "Adding additional spellings into gate.mjs isn't going to scale long term.", "want": "reply"},
    {"name": "paseo_in_third_person", "active": "someone_else", "recent": ['user, to someone else: "Cool. Oh, look at that cardboard."'], "text": "But if I ask Paesio to look into the logs, it might pick it up.", "want": "not_for_me"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tuning-dir", default="/tuning")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t_cold = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, torch_dtype=dtype).to(args.device)
    model.eval()
    if args.device == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t_cold

    # Warmup inference (5 passes so GPU clock reaches steady-state boost)
    with torch.no_grad():
        enc = tok("assistant: Paseo\nactive_listener: none\nrecent_conversation:\n(nothing yet)\nsaid_so_far: Paseo, can you hear me?\nlast_part: Paseo, can you hear me?", return_tensors="pt").to(args.device)
        for _ in range(5):
            _ = model(**enc).logits
        if args.device == "cuda":
            torch.cuda.synchronize()
    ready_s = time.perf_counter() - t_cold
    vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if args.device == "cuda" else 0.0
    print(f"=== EVAL {args.model_dir} ({args.device}) | load={load_s:.2f}s ready={ready_s:.2f}s peak_alloc={vram_mb:.0f} MiB ===")

    with open(os.path.join(args.tuning_dir, "benchmark-v2", "cases.json")) as f:
        cases_v2 = json.load(f)
    with open(os.path.join(args.tuning_dir, "benchmark-v2", "stt-cache.json")) as f:
        stt_v2 = json.load(f)["whisper_clean_noprompt"]
    with open(os.path.join(args.tuning_dir, "benchmark-v3", "cases.json"), encoding="utf-8-sig") as f:
        cases_v3 = json.load(f)
    with open(os.path.join(args.tuning_dir, "benchmark-v3", "stt-cache-v3.json")) as f:
        stt_v3 = json.load(f)

    all_cases = [({**c, "suite": "v2", "stt": stt_v2}) for c in cases_v2] + [({**c, "suite": "v3", "stt": stt_v3}) for c in cases_v3]

    @torch.no_grad()
    def predict(state):
        t0 = time.perf_counter()
        enc = tok(format_state(state), truncation=True, max_length=512, return_tensors="pt").to(args.device)
        logits = model(**enc).logits[0].float()
        probs = F.softmax(logits, dim=-1).tolist()
        if args.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        best_i = max(range(3), key=lambda i: probs[i])
        conf = max(0.0, (3.0 * probs[best_i] - 1.0) / 2.0)
        return {
            "choice": LABELS[best_i],
            "confidence": conf,
            "probabilities": {LABELS[i]: probs[i] for i in range(3)},
        }, ms

    def pct(arr, p):
        s = sorted(arr)
        idx = min(len(s) - 1, max(0, int((p / 100.0) * len(s) + 0.9999) - 1))
        return s[idx]

    def run_held_out(use_rule):
        rows, lats = [], []
        for c in all_cases:
            recent = list(c.get("before") or [])
            buffered = []
            for s in c["steps"]:
                raw_text = (c["stt"].get(s["wav"]) or {}).get("text", s.get("spoken", ""))
                cleaned = clean_transcript(raw_text)
                if not cleaned:
                    rows.append({"suite": c["suite"], "id": c["id"], "want": s["want"], "decided": "noise_ignored", "raw": "noise_ignored", "ok": s["want"] == "noise_ignored", "cleaned": cleaned})
                    continue
                cand = " ".join(buffered + [cleaned])
                active = infer_active(recent)
                state = {
                    "assistant_name": "Paseo",
                    "active_listener": active,
                    "recent_conversation": "\n".join(recent) or "(nothing yet)",
                    "said_so_far": cand,
                    "last_part": cleaned,
                }
                if c.get("lastAssistant"):
                    state["last_assistant_reply"] = c["lastAssistant"]
                turn, ms = predict(state)
                lats.append(ms)
                raw_choice = turn["choice"]
                decided = apply_decision_rule(turn, active, len(buffered) > 0) if use_rule else raw_choice
                sent = ""
                if decided == "keep_listening":
                    buffered.append(cleaned)
                elif decided == "not_for_me":
                    buffered = []
                    recent.append(f'user, to someone else: "{cleaned}"')
                else:
                    sent = cand
                    buffered = []
                    recent.append(f'user, to Paseo: "{sent}"')
                ok = decided == s["want"] and (not s.get("wantSentExact") or sent == s["wantSentExact"])
                rows.append({"suite": c["suite"], "id": c["id"], "want": s["want"], "decided": decided, "raw": raw_choice, "conf": turn["confidence"], "probs": turn["probabilities"], "ok": ok, "cleaned": cleaned, "ms": round(ms, 2)})
        v2_ok = sum(1 for r in rows if r["suite"] == "v2" and r["ok"])
        v3_ok = sum(1 for r in rows if r["suite"] == "v3" and r["ok"])
        tot_ok = sum(1 for r in rows if r["ok"])
        fd = sum(1 for r in rows if r["want"] == "reply" and r["decided"] in ("not_for_me", "noise_ignored"))
        ft = sum(1 for r in rows if r["want"] in ("not_for_me", "noise_ignored") and r["decided"] == "reply")
        tag = "HELD-OUT POST-RULE" if use_rule else "HELD-OUT RAW"
        print(f"\n[{tag}] total={tot_ok}/{len(rows)} ({100*tot_ok/len(rows):.1f}%) | v2={v2_ok}/50 v3={v3_ok}/15 | falseDrop={fd} falseTrig={ft} | latency(ms) min={min(lats):.1f} p50={pct(lats,50):.1f} mean={sum(lats)/len(lats):.1f} p95={pct(lats,95):.1f} max={max(lats):.1f}")
        for r in rows:
            if not r["ok"]:
                ps = " ".join(f"{k}:{round(v*100)}%" for k, v in (r.get("probs") or {}).items())
                print(f"  MISS [{r['suite']}:{r['id']}] want={r['want']} got={r['decided']} (raw={r['raw']} conf={round(r.get('conf',0)*100)}% {ps}) | \"{r['cleaned']}\"")
        return {"ok": tot_ok, "total": len(rows), "v2": v2_ok, "v3": v3_ok, "falseDrop": fd, "falseTrig": ft, "p50_ms": round(pct(lats, 50), 2), "p95_ms": round(pct(lats, 95), 2), "rows": rows}

    def run_real(use_rule):
        rows, lats = [], []
        for rc in REAL_CASES:
            state = {
                "assistant_name": "Paseo",
                "active_listener": rc["active"],
                "recent_conversation": "\n".join(rc["recent"]),
                "said_so_far": rc["text"],
                "last_part": rc["text"],
            }
            if rc.get("lastAssistant"):
                state["last_assistant_reply"] = rc["lastAssistant"]
            turn, ms = predict(state)
            lats.append(ms)
            decided = apply_decision_rule(turn, rc["active"], False) if use_rule else turn["choice"]
            ok = decided == rc["want"]
            rows.append({"name": rc["name"], "want": rc["want"], "decided": decided, "raw": turn["choice"], "conf": turn["confidence"], "probs": turn["probabilities"], "ok": ok, "ms": round(ms, 2)})
        tot_ok = sum(1 for r in rows if r["ok"])
        fd = sum(1 for r in rows if r["want"] == "reply" and r["decided"] == "not_for_me")
        ft = sum(1 for r in rows if r["want"] == "not_for_me" and r["decided"] == "reply")
        tag = "REAL-8 POST-RULE" if use_rule else "REAL-8 RAW"
        print(f"\n[{tag}] {tot_ok}/{len(rows)} | falseDrop={fd} falseTrig={ft} | latency(ms) p50={pct(lats,50):.1f} p95={pct(lats,95):.1f}")
        for r in rows:
            ps = " ".join(f"{k}:{round(v*100)}%" for k, v in r["probs"].items())
            print(f"  {'OK  ' if r['ok'] else 'MISS'} [{r['name']:<22}] want={r['want']:<10} got={r['decided']:<10} (raw={r['raw']} conf={round(r['conf']*100)}% {ps}) {r['ms']}ms")
        return {"ok": tot_ok, "total": len(rows), "falseDrop": fd, "falseTrig": ft, "p50_ms": round(pct(lats, 50), 2), "p95_ms": round(pct(lats, 95), 2), "rows": rows}

    res = {
        "model_dir": args.model_dir,
        "device": args.device,
        "load_s": round(load_s, 2),
        "ready_s": round(ready_s, 2),
        "peak_vram_mib": round(vram_mb, 1),
        "heldRaw": run_held_out(False),
        "heldRule": run_held_out(True),
        "realRaw": run_real(False),
        "realRule": run_real(True),
    }
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
