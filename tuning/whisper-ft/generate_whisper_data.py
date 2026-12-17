#!/usr/bin/env python3
"""
Generates a strictly speaker-disjoint & sentence-disjoint multi-voice + real-speech dataset
for benchmarking and fine-tuning Whisper large-v3-turbo locally on the RTX 5070 Ti.
- 18 Kokoro training voices (US + UK, male + female) + 200 real LibriSpeech train-clean clips
- 8 COMPLETELY UNSEEN Kokoro test voices (80 completely unseen domain sentences)
- 100 COMPLETELY SEPARATE real LibriSpeech test-clean clips (to verify zero real-speech regression)
- Spoken-form phonetics fed to Kokoro -> exact written domain spelling as Whisper target!
"""
import json, os, random, re, time
import numpy as np
import soundfile as sf
from scipy import signal
from kokoro import KPipeline

SEED = 20261217
OUT_DIR = "/data/whisper-ft"
SR = 16000

TRAIN_VOICES_US = [
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
]
TRAIN_VOICES_UK = ["bf_alice", "bf_emma", "bm_daniel", "bm_george"]

TEST_VOICES_US = ["af_river", "af_sarah", "af_sky", "am_onyx", "am_puck"]
TEST_VOICES_UK = ["bf_isabella", "bf_lily", "bm_lewis"]

# Map written domain terms -> how humans actually pronounce them aloud for Kokoro synthesis
SPOKEN_MAP = [
    (r"\bSGLang\b", "S G Lang"),
    (r"\bNVFP4\b", "N V F P 4"),
    (r"\bVRAM\b", "V ram"),
    (r"\bWSL2\b", "W S L 2"),
    (r"\bWSL\b", "W S L"),
    (r"\bLoRA\b", "lora"),
    (r"\bQwen3-1\.7B\b", "kwen three one point seven B"),
    (r"\bQwen3-0\.6B\b", "kwen three zero point six B"),
    (r"\bQwen3\b", "kwen three"),
    (r"\bQwen\b", "kwen"),
    (r"\bONNX\b", "onyx"),
    (r"\bGGML\b", "G G M L"),
    (r"\bggml\b", "G G M L"),
    (r"\bBF16\b", "B F sixteen"),
    (r"\bFP8\b", "F P eight"),
    (r"\bFP4\b", "F P four"),
    (r"\bCUDA\b", "kooda"),
    (r"\bJSONL\b", "jason L"),
    (r"\bJSON\b", "jason"),
    (r"\bYAML\b", "yammel"),
    (r"\bWER\b", "word error rate"),
    (r"\bSTT\b", "S T T"),
    (r"\bTTS\b", "T T S"),
    (r"\bAPI\b", "A P I"),
    (r"\bGPU\b", "G P U"),
    (r"\bCPU\b", "C P U"),
    (r"\bPR\b", "P R"),
    (r"\bCI\b", "C I"),
    (r"\bOOM\b", "O O M"),
    (r"\bHTTP\b", "H T T P"),
    (r"\bTCP\b", "T C P"),
    (r"\bSSL\b", "S S L"),
    (r"\bp50\b", "P fifty"),
    (r"\bp95\b", "P ninety five"),
    (r"\bgate\.mjs\b", "gate dot M J S"),
    (r"\bserver\.mjs\b", "server dot M J S"),
    (r"\bdaemon\.log\b", "daemon dot log"),
    (r"\bevents\.jsonl\b", "events dot jason L"),
    (r"\bnvidia-smi\b", "nvidia S M I"),
    (r"\bwhisper-server\.exe\b", "whisper server dot E X E"),
    (r"\bOpenCode\b", "open code"),
    (r"\bTypeSafe\b", "type safe"),
    (r"\bNemotron\b", "nemo tron"),
    (r"\bPaseo\b", "pah-say-oh"),
    (r"\bJev\b", "jev"),
    (r"\bBonsai\b", "bon-sigh"),
    (r"\bParakeet\b", "parakeet"),
    (r"\bModernBERT\b", "modern bert"),
    (r"\b5070 Ti\b", "fifty seventy T I"),
]


def to_spoken(text: str) -> str:
    s = text
    for pat, rep in SPOKEN_MAP:
        s = re.sub(pat, rep, s)
    return s


def resample_to_16k(audio: np.ndarray, orig_sr: int = 24000) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if orig_sr != SR:
        audio = signal.resample_poly(audio, SR, orig_sr).astype(np.float32)
    return audio


def augment_mic(audio: np.ndarray, rng: random.Random, mild: bool = False) -> np.ndarray:
    """Apply realistic consumer-mic / room perturbations so Whisper generalizes to real mics."""
    # Speed perturbation (only on training)
    if not mild and rng.random() < 0.7:
        rate = rng.uniform(0.92, 1.08)
        new_len = max(1600, int(len(audio) / rate))
        audio = signal.resample(audio, new_len).astype(np.float32)

    # Subtle consumer mic bandpass (80Hz - 7400Hz)
    if rng.random() < (0.5 if mild else 0.7):
        sos = signal.butter(2, [rng.uniform(70, 140), rng.uniform(6200, 7600)], btype="bandpass", fs=SR, output="sos")
        audio = signal.sosfilt(sos, audio).astype(np.float32)

    # Normalize peak then apply realistic gain
    peak = float(np.max(np.abs(audio)) + 1e-6)
    gain = rng.uniform(0.35, 0.90) if not mild else rng.uniform(0.50, 0.85)
    audio = (audio / peak) * gain

    # Add faint ambient room noise (SNR 18-36 dB)
    snr_db = rng.uniform(22, 36) if mild else rng.uniform(16, 36)
    sig_rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-6)
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noise = np.random.normal(0.0, noise_rms, size=len(audio)).astype(np.float32)
    # Slightly pink-ish low-pass on room noise
    b, a = signal.butter(1, 2200, btype="low", fs=SR)
    noise = signal.lfilter(b, a, noise).astype(np.float32)
    audio = np.clip(audio + noise, -0.99, 0.99)

    # Leading/trailing silence padding (0.15s - 0.5s)
    pad_l = int(SR * rng.uniform(0.12, 0.45))
    pad_r = int(SR * rng.uniform(0.15, 0.55))
    audio = np.concatenate([np.zeros(pad_l, dtype=np.float32), audio, np.zeros(pad_r, dtype=np.float32)])
    return audio


def build_sentences(rng: random.Random):
    """Build 460 richly varied domain + natural conversational sentences, split strictly 380 train / 80 test."""
    # Domain vocabulary + everyday words that stock Whisper trips on (Paseo, jargon, bed, SGLang, VRAM, LoRA, etc.)
    handcrafted = [
        # Paseo wake & direct commands
        "Hey Paseo, can you check my git status and summarize what changed?",
        "Paseo, inspect the daemon.log file for any recent errors.",
        "Yo Paseo, restart the local server and verify port 8093 is open.",
        "Paseo, explain what all that jargon in the report means in plain English.",
        "Hey Paseo, how much VRAM is left on my 5070 Ti right now?",
        "Okay Paseo, stop the SGLang container so my GPU goes back to idle.",
        "Paseo, check whether WSL2 is still holding memory after stopping Docker.",
        "Hey Paseo, compare the p50 and p95 latency between Jev and Nemotron.",
        "Paseo, look inside gate.mjs and show me the confidence thresholds.",
        "Hey Paseo, check server.mjs to see if Whisper is using the right prompt.",
        "Paseo, pull the latest branch and create a new git worktree for testing.",
        "Okay Paseo, run the unit tests and let me know if anything fails.",
        "Paseo, why did the Docker container exit with OOM after startup?",
        "Hey Paseo, check nvidia-smi and tell me the current GPU temperature.",
        "Paseo, did events.jsonl log that last voice turn as not for me?",
        "Hey Paseo, switch the local voice gate to Qwen3-1.7B as the default.",
        "Paseo, how fast does Qwen3-0.6B wake up after three minutes of silence?",
        "Hey Paseo, convert the merged Whisper LoRA into a ggml model.",
        "Paseo, benchmark Parakeet against Whisper on the held-out audio clips.",
        "Hey Paseo, make sure the training set has zero overlap with our test set.",
        # Everyday conversational phrases (including words Whisper misheard: bed, jargon, Cardboard, etc.)
        "Good, I'm going to bed now, I look forward to seeing what you found in the morning.",
        "I'm heading to bed soon, just keep working locally until you finish.",
        "Don't use too much technical jargon, explain it simply.",
        "I know very little about the jargon you just said, break it down for me.",
        "Hey Cardboard, did you see how cleanly Paseo ignored us on Discord?",
        "Wait Cardboard, can you hear my keyboard through the noise gate?",
        "I'm going to bed in ten minutes, leave the GPU completely idle when done.",
        "Honestly, sixty five seconds to boot is way too slow for voice mode.",
        "Everything has to run locally on my machine, I'm not renting cloud GPUs.",
        "Can we make it use less VRAM and load faster on demand?",
        "Check if Bonsai or OpenCode left any background models loaded in VRAM.",
        "Does Nemotron 3.5 Decision support NVFP4 quantization on Blackwell GPUs?",
        "Compare ModernBERT against Qwen3-0.6B and Qwen3-1.7B on the same benchmark.",
        "I noticed Whisper turned bed into need and jargon into bathroom.",
        "Make sure whisper-server.exe unloads cleanly after three minutes of silence.",
        "Show me the word error rate before and after fine-tuning the LoRA.",
        "Verify that the quantized ggml file doesn't hallucinate on silent audio clips.",
        "Let's test whether ONNX Runtime runs fast enough on CPU with zero VRAM.",
        "Check TypeSafe API latency versus our local SGLang endpoint.",
        "What is the exact difference between BF16, FP8, and NVFP4 precision?",
    ]

    # Combinatorial diverse natural sentences (with controlled variety so test sentences are structurally unseen!)
    openers = [
        "Hey Paseo,", "Paseo,", "Okay Paseo,", "Yo Paseo,", "Can you", "Please",
        "Could you", "Let's", "Go ahead and", "I need you to", "Wait,", "Quick question,",
    ]
    actions = [
        ("inspect", "the SGLang startup logs"),
        ("check", "the VRAM usage in nvidia-smi"),
        ("explain", "that technical jargon in plain English"),
        ("summarize", "the latest entries in events.jsonl"),
        ("compare", "Jev against Nemotron on p95 latency"),
        ("benchmark", "Qwen3-1.7B and Qwen3-0.6B on the held-out suite"),
        ("verify", "that WSL2 doesn't kill the background container"),
        ("check", "why gate.mjs rejected that short utterance"),
        ("update", "server.mjs to auto-unload after three minutes"),
        ("test", "Parakeet versus Whisper on domain vocabulary"),
        ("quantize", "the fine-tuned Whisper checkpoint to ggml"),
        ("check", "whether Bonsai or OpenCode is using GPU memory"),
        ("measure", "the cold-start load time for Qwen3-0.6B"),
        ("audit", "the LoRA training script for test-set leakage"),
        ("explain", "why NVFP4 runs natively on the 5070 Ti"),
        ("check", "if daemon.log shows any timeout errors"),
        ("create", "a fresh git worktree for the audio experiment"),
        ("validate", "the JSONL dataset format before training"),
        ("check", "how much RAM Ubuntu WSL is allocating"),
        ("debug", "why whisper-server.exe returned an empty string"),
        ("profile", "the ONNX inference speed on CPU"),
        ("compare", "FP8 and BF16 memory footprints"),
        ("verify", "the SHA256 checksum of the downloaded weights"),
        ("restart", "the local TypeSafe proxy on port 8093"),
        ("check", "whether ModernBERT fits under one gigabyte of VRAM"),
        ("explain", "how knowledge distillation transfers soft labels"),
        ("test", "whether the voice gate triggers while chatting with Cardboard"),
        ("check", "if any stale Docker containers are still running"),
        ("measure", "p50 and p95 latency from Windows to WSL"),
        ("clean up", "the temporary scratch files after the run"),
        ("check", "why the HTTP health probe timed out"),
        ("inspect", "the YAML config for the CI pipeline"),
        ("review", "the pull request diff on the auth branch"),
        ("check", "which process is listening on TCP port 30000"),
        ("verify", "that the SSL certificate is valid"),
        ("explain", "what CUDA graph capture does during startup"),
    ]
    tails = [
        "", " right now.", " before I go to bed.", " on my 5070 Ti.", " locally.",
        " without touching the cloud.", " and print a short table.", " when you get a chance.",
        " so we have real numbers.", " and stop the container afterward.",
    ]

    pool = list(handcrafted)
    seen = set(s.lower() for s in pool)

    # Extra natural everyday + Discord + multi-step sentences (prevents overfitting to only dev commands!)
    everyday = [
        "I'm heading to bed, let me know how the benchmark turned out.",
        "Going to bed early tonight, see you tomorrow morning.",
        "Wait, did you hear what I said about the jargon in that summary?",
        "Can you drop the jargon and just tell me if it's faster?",
        "Hold on Cardboard, let me grab my headset before we queue.",
        "Hey Cardboard, are we running another match on Discord tonight?",
        "First, check the logs. Second, restart the proxy. And third, verify health.",
        "I'm going to give you two things to check before I head to bed.",
        "If I ask Paseo to check my git status, it shouldn't trigger while I talk to friends.",
        "Whenever I mention Paseo in third person, the voice gate stays silent.",
        "Wait, let me remember which directory has the Whisper binaries.",
        "Okay, hold on a second while I think through the next step.",
        "My microphone arm squeaked when I moved the monitor.",
        "Did the package from Amazon arrive on the front porch yet?",
        "Dinner will be ready in about fifteen minutes.",
        "Good night everyone, I'm hopping off Discord and going to bed.",
        "That response felt way snappier than the cloud API.",
        "Thirty milliseconds per turn feels completely instant in voice mode.",
        "Three minutes of silence should unload both Whisper and the local gate.",
        "Zero false drops and zero false triggers is what matters most.",
        "Keep Jev as a fallback option just in case the local container is stopped.",
        "How many gigabytes of disk space are free inside Ubuntu WSL?",
        "Is the new LoRA adapter small enough to load in under one second?",
        "Wait, why did Whisper mishear jargon as bathroom earlier?",
        "Whisper also heard bed as need right before I signed off.",
        "Test whether full Whisper large-v3 is more accurate than turbo.",
        "If turbo with a small LoRA beats full large-v3, we keep the 60 millisecond speed.",
        "Make sure silence clips still transcribe as empty strings with zero hallucinations.",
        "Can we run a clean word error rate comparison on real human speech too?",
        "Save the final quantized ggml file right next to the existing Whisper model.",
    ]
    for s in everyday:
        if s.lower() not in seen:
            seen.add(s.lower())
            pool.append(s)

    while len(pool) < 460:
        op = rng.choice(openers)
        verb, obj = rng.choice(actions)
        tail = rng.choice(tails)
        sent = f"{op} {verb} {obj}{tail}".strip()
        if not sent.endswith((".", "?", "!")):
            sent += "?" if op in ("Can you", "Could you", "Quick question,") else "."
        if sent.lower() not in seen:
            seen.add(sent.lower())
            pool.append(sent)

    rng.shuffle(pool)
    # 380 train sentences, 80 strictly disjoint test sentences
    return pool[:380], pool[380:460]


def main():
    rng = random.Random(SEED)
    np.random.seed(SEED)
    os.makedirs(f"{OUT_DIR}/wavs/train", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/wavs/test", exist_ok=True)

    train_sents, test_sents = build_sentences(rng)
    print(f"[sents] train={len(train_sents)} test={len(test_sents)} (strictly disjoint)", flush=True)

    pipe_us = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    pipe_uk = KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M")

    def synth_one(text, voice):
        pipe = pipe_uk if voice.startswith("b") else pipe_us
        spoken = to_spoken(text)
        chunks = [audio for _, _, audio in pipe(spoken, voice=voice, speed=rng.uniform(0.95, 1.08))]
        if not chunks:
            return None
        full = np.concatenate(chunks)
        return resample_to_16k(full, 24000)

    # 1. Synthesize training clips: each of 380 sentences × 2 distinct training voices = 760 clips
    train_meta = []
    t0 = time.time()
    all_train_voices = TRAIN_VOICES_US + TRAIN_VOICES_UK
    for i, text in enumerate(train_sents):
        voices = rng.sample(all_train_voices, 2)
        for v_idx, voice in enumerate(voices):
            audio = synth_one(text, voice)
            if audio is None or len(audio) < 4000:
                continue
            audio = augment_mic(audio, rng, mild=False)
            fname = f"train_{i:04d}_{v_idx}_{voice}.wav"
            fpath = f"{OUT_DIR}/wavs/train/{fname}"
            sf.write(fpath, audio, SR, subtype="PCM_16")
            train_meta.append({"audio": fpath, "text": text, "voice": voice, "source": "kokoro"})
        if (i + 1) % 100 == 0:
            print(f"[train synth] {i+1}/{len(train_sents)} sentences ({len(train_meta)} clips) in {time.time()-t0:.1f}s", flush=True)

    # 2. Synthesize held-out test clips: 80 unseen sentences × 1 unseen held-out voice = 80 clips
    test_meta = []
    all_test_voices = TEST_VOICES_US + TEST_VOICES_UK
    for i, text in enumerate(test_sents):
        voice = all_test_voices[i % len(all_test_voices)]
        audio = synth_one(text, voice)
        if audio is None or len(audio) < 4000:
            continue
        audio = augment_mic(audio, rng, mild=True)
        fname = f"test_{i:04d}_{voice}.wav"
        fpath = f"{OUT_DIR}/wavs/test/{fname}"
        sf.write(fpath, audio, SR, subtype="PCM_16")
        test_meta.append({"audio": fpath, "text": text, "voice": voice, "source": "kokoro_heldout"})
    print(f"[test synth] {len(test_meta)} held-out unseen-voice clips done in {time.time()-t0:.1f}s", flush=True)

    # 3. Real human speech from LibriSpeech (200 train-clean + 100 test-clean, strictly separate splits!)
    print("[real] Streaming real human speech from LibriSpeech (openslr/librispeech_asr)...", flush=True)
    from datasets import load_dataset
    os.makedirs(f"{OUT_DIR}/wavs/real_train", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/wavs/real_test", exist_ok=True)

    def grab_libri(split, out_sub, limit):
        ds = load_dataset("openslr/librispeech_asr", "clean", split=split, streaming=True)
        rows = []
        for idx, ex in enumerate(ds):
            if len(rows) >= limit:
                break
            arr = np.asarray(ex["audio"]["array"], dtype=np.float32)
            sr = ex["audio"]["sampling_rate"]
            if sr != SR:
                arr = resample_to_16k(arr, sr)
            if len(arr) / SR > 18.0 or len(arr) / SR < 1.0:
                continue
            # LibriSpeech text is ALL CAPS; convert to natural sentence case so Whisper keeps proper casing
            raw = ex["text"].strip().lower()
            raw = raw[0].upper() + raw[1:] if raw else raw
            raw = re.sub(r"\bi\b", "I", raw)
            raw = re.sub(r"\bi'([a-z]+)\b", r"I'\1", raw)
            fpath = f"{OUT_DIR}/wavs/{out_sub}/libri_{len(rows):04d}.wav"
            sf.write(fpath, arr, SR, subtype="PCM_16")
            rows.append({"audio": fpath, "text": raw, "voice": f"libri_{ex['speaker_id']}", "source": f"librispeech_{split}"})
        return rows

    real_train = grab_libri("validation", "real_train", 200)
    real_test = grab_libri("test", "real_test", 100)
    print(f"[real] Saved {len(real_train)} real train clips + {len(real_test)} real test clips", flush=True)

    # Combine train (760 synthetic multi-voice + 200 real human) and split 90% train / 10% internal val
    combined_train = train_meta + real_train
    rng.shuffle(combined_train)
    val_n = int(len(combined_train) * 0.10)
    val_rows = combined_train[:val_n]
    tr_rows = combined_train[val_n:]

    with open(f"{OUT_DIR}/train.jsonl", "w") as f:
        for r in tr_rows: f.write(json.dumps(r) + "\n")
    with open(f"{OUT_DIR}/val.jsonl", "w") as f:
        for r in val_rows: f.write(json.dumps(r) + "\n")
    with open(f"{OUT_DIR}/test_domain.jsonl", "w") as f:
        for r in test_meta: f.write(json.dumps(r) + "\n")
    with open(f"{OUT_DIR}/test_real.jsonl", "w") as f:
        for r in real_test: f.write(json.dumps(r) + "\n")

    print(f"[DONE] train={len(tr_rows)} val={len(val_rows)} test_domain={len(test_meta)} test_real={len(real_test)}", flush=True)


if __name__ == "__main__":
    main()
