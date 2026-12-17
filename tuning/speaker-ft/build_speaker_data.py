#!/usr/bin/env python3
"""
Builds a strictly speaker-disjoint multi-speaker dataset (real human LibriSpeech speakers
+ 26 Kokoro voices) for benchmarking & training noise/overlap-robust target-speaker verification.
- Train speakers: 18 Kokoro train voices + 40 real human LibriSpeech train-clean-100 speakers (10+ clips each)
- STRICTLY UNSEEN Test speakers: 8 unseen Kokoro voices + 20 unseen real human LibriSpeech test-clean speakers
  Each test speaker gets 3 enrollment clips (matching Paseo's 3-clip enrollment!) and held-out trials across:
  1) clean target, 2) short 1.2s target, 3) noisy target (SNR 5-10dB), 4) target + overlapping impostor (SNR 3-8dB),
  5) clean impostors, 6) noisy/overlapping impostors, 7) pure non-speech background noise!
"""
import json, os, random, time
from collections import defaultdict
import numpy as np
import soundfile as sf
from scipy import signal
from datasets import load_dataset

SEED = 20261217
SR = 16000
OUT_DIR = "/data/speaker-ft"
WHISPER_DIR = "/data/whisper-ft"


def resample_16k(arr, sr):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != SR:
        arr = signal.resample_poly(arr, SR, sr).astype(np.float32)
    return arr


def make_bg_noise(length, rng):
    """Generate realistic desk/room/babble/click background noise."""
    kind = rng.choice(["pink", "hum_pink", "clicks_pink"])
    white = np.random.normal(0.0, 1.0, size=length).astype(np.float32)
    # Pink-ish low-pass room noise
    b, a = signal.butter(2, rng.uniform(800, 2800), btype="low", fs=SR)
    n = signal.lfilter(b, a, white).astype(np.float32)
    if kind == "hum_pink":
        t = np.arange(length, dtype=np.float32) / SR
        n = n + 0.3 * np.sin(2 * np.pi * rng.choice([60.0, 120.0, 180.0]) * t)
    elif kind == "clicks_pink":
        # Keyboard / mouse click impulses
        for _ in range(rng.randint(3, 12)):
            pos = rng.randint(0, max(1, length - 400))
            burst = np.random.normal(0.0, 2.5, size=min(240, length - pos)).astype(np.float32)
            burst *= np.exp(-np.linspace(0, 6, len(burst)))
            n[pos : pos + len(burst)] += burst
    n = n / (np.sqrt(np.mean(n ** 2)) + 1e-6)
    return n.astype(np.float32)


def mix_at_snr(sig, interferer, snr_db):
    if len(interferer) < len(sig):
        reps = int(np.ceil(len(sig) / max(1, len(interferer))))
        interferer = np.tile(interferer, reps)[: len(sig)]
    else:
        start = random.randint(0, len(interferer) - len(sig))
        interferer = interferer[start : start + len(sig)]
    s_rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-6)
    i_rms = float(np.sqrt(np.mean(interferer ** 2)) + 1e-6)
    scale = (s_rms / i_rms) / (10.0 ** (snr_db / 20.0))
    out = sig + interferer * scale
    peak = float(np.max(np.abs(out)) + 1e-6)
    if peak > 0.98:
        out = out * (0.95 / peak)
    return out.astype(np.float32)


def crop_speech_segment(audio, dur_sec, rng):
    n = int(SR * dur_sec)
    if len(audio) <= n:
        return audio
    # Pick a high-energy window so the 1.2s clip actually contains speech (not silence!)
    win = n
    step = int(SR * 0.2)
    best_starts = []
    for s in range(0, len(audio) - win + 1, step):
        e = float(np.mean(audio[s : s + win] ** 2))
        best_starts.append((e, s))
    best_starts.sort(reverse=True)
    top_k = best_starts[: max(1, len(best_starts) // 3)]
    _, chosen = rng.choice(top_k)
    return audio[chosen : chosen + win]


def main():
    rng = random.Random(SEED)
    np.random.seed(SEED)
    for sub in ["train_wavs", "test_enroll", "test_trials"]:
        os.makedirs(f"{OUT_DIR}/{sub}", exist_ok=True)

    # 1. Gather existing Kokoro multi-voice clips (18 train voices, 8 strictly separate test voices)
    train_by_spk = defaultdict(list)
    test_by_spk = defaultdict(list)

    for fname in ["train.jsonl", "val.jsonl"]:
        with open(f"{WHISPER_DIR}/{fname}") as f:
            for l in f:
                r = json.loads(l)
                if r["source"] == "kokoro":
                    train_by_spk[f"kokoro_{r['voice']}"].append(r["audio"])

    with open(f"{WHISPER_DIR}/test_domain.jsonl") as f:
        for l in f:
            r = json.loads(l)
            test_by_spk[f"kokoro_{r['voice']}"].append(r["audio"])

    print(f"[kokoro] train speakers={len(train_by_spk)} ({sum(len(v) for v in train_by_spk.values())} clips) | test speakers={len(test_by_spk)} ({sum(len(v) for v in test_by_spk.values())} clips)", flush=True)

    # 2. Stream real human speakers from LibriSpeech (train-clean-100 for train, test-clean for test -> 100% speaker-disjoint!)
    def collect_libri_speakers(split, target_spks, clips_per_spk, out_sub):
        ds = load_dataset("openslr/librispeech_asr", "clean", split=split, streaming=True)
        spk_clips = defaultdict(list)
        done_spks = set()
        for ex in ds:
            sid = f"libri_{split}_{ex['speaker_id']}"
            if sid in done_spks:
                continue
            if len(spk_clips) >= target_spks and sid not in spk_clips:
                continue
            arr = resample_16k(ex["audio"]["array"], ex["audio"]["sampling_rate"])
            dur = len(arr) / SR
            if dur < 2.0 or dur > 14.0:
                continue
            fpath = f"{OUT_DIR}/{out_sub}/{sid}_{len(spk_clips[sid]):02d}.wav"
            sf.write(fpath, arr, SR, subtype="PCM_16")
            spk_clips[sid].append(fpath)
            if len(spk_clips[sid]) >= clips_per_spk:
                done_spks.add(sid)
                if len(done_spks) >= target_spks:
                    break
        return {k: v for k, v in spk_clips.items() if len(v) >= min(6, clips_per_spk)}

    print("[libri] Collecting 40 real human training speakers (12 clips each)...", flush=True)
    libri_train = collect_libri_speakers("train.100", 40, 12, "train_wavs")
    for k, v in libri_train.items():
        train_by_spk[k] = v

    print("[libri] Collecting 20 strictly unseen real human test speakers (10 clips each)...", flush=True)
    libri_test = collect_libri_speakers("test", 20, 10, "test_enroll")
    for k, v in libri_test.items():
        test_by_spk[k] = v

    # Save train speaker manifest
    train_manifest = []
    for spk, paths in sorted(train_by_spk.items()):
        # Cap Kokoro speakers to 24 clips each so LibriSpeech real humans & Kokoro stay balanced
        chosen = rng.sample(paths, min(24, len(paths)))
        for p in chosen:
            train_manifest.append({"speaker": spk, "audio": p})
    with open(f"{OUT_DIR}/train_speakers.jsonl", "w") as f:
        for r in train_manifest:
            f.write(json.dumps(r) + "\n")

    # 3. Build STRICTLY UNSEEN 3-clip enrollment + realistic stress test trials!
    # Every test speaker has >= 8 clips -> 3 enrollment clips, remaining clips used for test trials!
    test_speakers = [s for s, paths in sorted(test_by_spk.items()) if len(paths) >= 7]
    enroll_map = {}
    eval_pool = {}
    for s in test_speakers:
        paths = list(test_by_spk[s])
        rng.shuffle(paths)
        enroll_map[s] = paths[:3]   # Exact 3-clip enrollment like Brian's Paseo setup!
        eval_pool[s] = paths[3:]

    trials = []
    t_idx = 0

    def save_trial(target_spk, cond, is_target, audio_arr, meta_extra=None):
        nonlocal t_idx
        fpath = f"{OUT_DIR}/test_trials/trial_{t_idx:04d}_{cond}.wav"
        sf.write(fpath, audio_arr, SR, subtype="PCM_16")
        t_idx += 1
        trials.append({
            "target_speaker": target_spk,
            "condition": cond,
            "is_target": bool(is_target),
            "audio": fpath,
            **(meta_extra or {}),
        })

    for target_spk in test_speakers:
        other_spks = [s for s in test_speakers if s != target_spk]
        t_clips = eval_pool[target_spk]

        # A. Clean target (2 clips)
        for p in t_clips[:2]:
            arr, sr = sf.read(p, dtype="float32")
            save_trial(target_spk, "clean_target", True, resample_16k(arr, sr))

        # B. Short target 1.2s (2 clips)
        for p in t_clips[2:4]:
            arr, sr = sf.read(p, dtype="float32")
            save_trial(target_spk, "short_1.2s_target", True, crop_speech_segment(resample_16k(arr, sr), 1.2, rng))

        # C. Noisy target: heavy desk/room/keyboard noise at SNR 5-10 dB (2 clips)
        for p in t_clips[:2]:
            arr, sr = sf.read(p, dtype="float32")
            sig = resample_16k(arr, sr)
            snr = rng.uniform(5.0, 10.0)
            save_trial(target_spk, "noisy_target_5_10db", True, mix_at_snr(sig, make_bg_noise(len(sig), rng), snr), {"snr": round(snr, 1)})

        # D. Target + ANOTHER PERSON talking in background at SNR 3-8 dB (2 clips — hardest real-world case!)
        for p in t_clips[2:4]:
            arr, sr = sf.read(p, dtype="float32")
            sig = resample_16k(arr, sr)
            imp_spk = rng.choice(other_spks)
            imp_arr, imp_sr = sf.read(rng.choice(eval_pool[imp_spk]), dtype="float32")
            snr = rng.uniform(3.0, 8.0)
            save_trial(target_spk, "overlap_target_3_8db", True, mix_at_snr(sig, resample_16k(imp_arr, imp_sr), snr), {"snr": round(snr, 1), "impostor": imp_spk})

        # E. Clean impostor (4 different speakers)
        for imp_spk in rng.sample(other_spks, 4):
            arr, sr = sf.read(rng.choice(eval_pool[imp_spk]), dtype="float32")
            save_trial(target_spk, "clean_impostor", False, resample_16k(arr, sr), {"impostor": imp_spk})

        # F. Short 1.2s impostor (2 different speakers)
        for imp_spk in rng.sample(other_spks, 2):
            arr, sr = sf.read(rng.choice(eval_pool[imp_spk]), dtype="float32")
            save_trial(target_spk, "short_impostor", False, crop_speech_segment(resample_16k(arr, sr), 1.2, rng), {"impostor": imp_spk})

        # G. Noisy impostor / TV voice + room noise (2 different speakers)
        for imp_spk in rng.sample(other_spks, 2):
            arr, sr = sf.read(rng.choice(eval_pool[imp_spk]), dtype="float32")
            sig = resample_16k(arr, sr)
            save_trial(target_spk, "noisy_impostor", False, mix_at_snr(sig, make_bg_noise(len(sig), rng), rng.uniform(5.0, 12.0)), {"impostor": imp_spk})

        # H. Pure non-speech background noise (keyboard clicks, hum, room noise — 1 per speaker)
        noise_clip = make_bg_noise(int(SR * rng.uniform(2.0, 4.0)), rng) * rng.uniform(0.08, 0.25)
        save_trial(target_spk, "pure_bg_noise", False, np.clip(noise_clip, -0.95, 0.95))

    with open(f"{OUT_DIR}/test_enroll.json", "w") as f:
        json.dump(enroll_map, f, indent=2)
    with open(f"{OUT_DIR}/test_trials.jsonl", "w") as f:
        for t in trials:
            f.write(json.dumps(t) + "\n")

    print(f"[DONE] train_speakers={len(train_by_spk)} ({len(train_manifest)} clips) | unseen_test_speakers={len(test_speakers)} | test_trials={len(trials)}", flush=True)


if __name__ == "__main__":
    main()
