#!/usr/bin/env python3
"""
Blinded WER & domain-keyword evaluation comparing:
1. Stock openai/whisper-large-v3-turbo (no prompt & prompt="Paseo.")
2. Stock openai/whisper-large-v3 (full 32-layer decoder)
3. Fine-tuned whisper-turbo-paseo-hf (our local multi-voice + real-speech LoRA)
Tested on:
- test_domain.jsonl: 80 strictly unseen sentences spoken by 8 strictly unseen Kokoro voices
- test_real.jsonl: 100 strictly separate real human LibriSpeech test-clean recordings
"""
import argparse, json, os, re, time
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

KEYWORDS = [
    "paseo", "sglang", "nemotron", "nvfp4", "vram", "lora", "wsl", "wsl2",
    "qwen", "qwen3", "bonsai", "parakeet", "opencode", "jev", "typesafe",
    "cardboard", "ggml", "onnx", "jargon", "bed", "worktree", "p50", "p95",
    "gate.mjs", "server.mjs", "daemon.log", "events.jsonl", "nvidia-smi",
]


def norm_words(s: str):
    s = s.lower()
    s = re.sub(r"[^a-z0-9.\-\s]", " ", s)
    # Strip trailing punctuation on words
    words = [w.strip(".-") for w in s.split()]
    return [w for w in words if w]


def edit_dist(a, b):
    dp = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, wb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if wa == wb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def eval_model(model_path, label, test_domain, test_real, prompt_text=None):
    t0 = time.time()
    proc = WhisperProcessor.from_pretrained(model_path)
    model = WhisperForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda")
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"\n=== {label} ({model_path}) | load={time.time()-t0:.1f}s VRAM={vram_gb:.2f}GB prompt={prompt_text!r} ===", flush=True)

    prompt_ids = proc.get_prompt_ids(prompt_text, return_tensors="pt").to("cuda") if prompt_text else None

    @torch.no_grad()
    def run_suite(name, rows):
        edits, total_w = 0, 0
        kw_hits, kw_total = 0, 0
        paseo_hits, paseo_total = 0, 0
        lats = []
        misses = []
        for r in rows:
            audio, _ = sf.read(r["audio"], dtype="float32")
            feats = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype=torch.bfloat16)
            t1 = time.perf_counter()
            gen_kwargs = {"language": "en", "task": "transcribe", "do_sample": False}
            if prompt_ids is not None:
                gen_kwargs["prompt_ids"] = prompt_ids
            ids = model.generate(feats, **gen_kwargs)
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t1) * 1000.0)
            hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

            ref_w = norm_words(r["text"])
            hyp_w = norm_words(hyp)
            e = edit_dist(ref_w, hyp_w)
            edits += e
            total_w += len(ref_w)

            hyp_set = set(hyp_w)
            for kw in KEYWORDS:
                if kw in ref_w:
                    kw_total += 1
                    if kw in hyp_set:
                        kw_hits += 1
                    if kw == "paseo":
                        paseo_total += 1
                        if "paseo" in hyp_set:
                            paseo_hits += 1
            if e > 0 and len(misses) < 10:
                misses.append((r["text"], hyp, e))

        lats.sort()
        p50 = lats[len(lats) // 2]
        wer = 100.0 * edits / max(1, total_w)
        kw_acc = 100.0 * kw_hits / max(1, kw_total) if kw_total else 0.0
        print(f"  [{name}] WER={wer:.2f}% ({edits}/{total_w}) | domain_kw={kw_hits}/{kw_total} ({kw_acc:.1f}%) | Paseo={paseo_hits}/{paseo_total} | p50={p50:.0f}ms", flush=True)
        for ref, hyp, e in misses[:6]:
            print(f"    MISS (err={e}): REF={ref!r} | HYP={hyp!r}", flush=True)
        return {"wer": round(wer, 2), "edits": edits, "words": total_w, "kw_hits": kw_hits, "kw_total": kw_total, "paseo_hits": paseo_hits, "paseo_total": paseo_total, "p50_ms": round(p50, 1)}

    res = {
        "label": label,
        "vram_gb": round(vram_gb, 2),
        "domain_unseen_voices": run_suite("DOMAIN (80 unseen sentences × 8 unseen voices)", test_domain),
        "real_librispeech": run_suite("REAL HUMAN (100 LibriSpeech test-clean)", test_real),
    }
    del model
    torch.cuda.empty_cache()
    return res


def main():
    with open("/data/whisper-ft/test_domain.jsonl") as f:
        test_domain = [json.loads(l) for l in f if l.strip()]
    with open("/data/whisper-ft/test_real.jsonl") as f:
        test_real = [json.loads(l) for l in f if l.strip()]

    results = []
    results.append(eval_model("openai/whisper-large-v3-turbo", "Stock whisper-large-v3-turbo (no prompt)", test_domain, test_real, None))
    results.append(eval_model("openai/whisper-large-v3-turbo", "Stock whisper-large-v3-turbo (prompt='Paseo.')", test_domain, test_real, "Paseo."))
    results.append(eval_model("openai/whisper-large-v3", "Stock whisper-large-v3 FULL (32-layer decoder)", test_domain, test_real, "Paseo."))
    results.append(eval_model("/out/whisper-ft/whisper-turbo-paseo-hf", "Fine-tuned whisper-large-v3-turbo LoRA (no prompt)", test_domain, test_real, None))
    results.append(eval_model("/out/whisper-ft/whisper-turbo-paseo-hf", "Fine-tuned whisper-large-v3-turbo LoRA (prompt='Paseo.')", test_domain, test_real, "Paseo."))

    with open("/work/whisper-eval-results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved /work/whisper-eval-results.json", flush=True)


if __name__ == "__main__":
    main()
