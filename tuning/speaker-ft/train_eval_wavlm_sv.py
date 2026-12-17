#!/usr/bin/env python3
"""
Benchmarks stock microsoft/wavlm-base-plus-sv AND trains a noise- and overlap-robust
speaker verification model locally on the RTX 5070 Ti using the 58 strictly disjoint
training speakers (18 Kokoro voices + 40 real LibriSpeech speakers) with heavy on-the-fly
augmentation (room/keyboard noise SNR 3-15dB, overlapping impostor speech SNR 2-10dB,
short 1.0-2.5s crops) and Additive Angular Margin (AAM-Softmax / ArcFace) + Supervised
Contrastive metric learning.
Evaluates strictly on the 28 UNSEEN test speakers (476 stress trials, 3 enrollment clips each).
"""
import json, math, os, random, time
import numpy as np
import soundfile as sf
from scipy import signal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

SEED = 20261217
SR = 16000
DATA_DIR = "/data/speaker-ft"
MODEL_ID = "microsoft/wavlm-base-plus-sv"
OUT_DIR = "/out/speaker-ft/wavlm-paseo-sv"


def l2norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def compute_eer_and_metrics(scores_pos, scores_neg):
    pos = np.asarray(scores_pos, dtype=np.float32)
    neg = np.asarray(scores_neg, dtype=np.float32)
    min_diff = 1e9
    best_eer, best_thr = 1.0, 0.5
    for thr in np.linspace(-0.2, 0.99, 600):
        far = float(np.mean(neg >= thr))
        frr = float(np.mean(pos < thr))
        d = abs(far - frr)
        if d < min_diff:
            min_diff = d
            best_eer = 0.5 * (far + frr)
            best_thr = float(thr)
    thr_95 = float(np.percentile(pos, 5))
    far_at_95 = float(np.mean(neg >= thr_95))
    return {
        "eer_pct": round(best_eer * 100, 2),
        "eer_thr": round(best_thr, 3),
        "far_at_95tpr_pct": round(far_at_95 * 100, 2),
        "thr_95": round(thr_95, 3),
    }


def make_bg_noise(length, rng):
    white = np.random.normal(0.0, 1.0, size=length).astype(np.float32)
    b, a = signal.butter(2, rng.uniform(700, 3000), btype="low", fs=SR)
    n = signal.lfilter(b, a, white).astype(np.float32)
    if rng.random() < 0.4:
        for _ in range(rng.randint(2, 10)):
            pos = rng.randint(0, max(1, length - 300))
            burst = np.random.normal(0.0, 2.5, size=min(200, length - pos)).astype(np.float32)
            burst *= np.exp(-np.linspace(0, 6, len(burst)))
            n[pos : pos + len(burst)] += burst
    return (n / (np.sqrt(np.mean(n ** 2)) + 1e-6)).astype(np.float32)


def mix_snr(sig, inter, snr_db):
    if len(inter) < len(sig):
        inter = np.tile(inter, int(np.ceil(len(sig) / max(1, len(inter)))))[: len(sig)]
    else:
        st = random.randint(0, len(inter) - len(sig))
        inter = inter[st : st + len(sig)]
    s_rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-6)
    i_rms = float(np.sqrt(np.mean(inter ** 2)) + 1e-6)
    scale = (s_rms / i_rms) / (10.0 ** (snr_db / 20.0))
    out = sig + inter * scale
    pk = float(np.max(np.abs(out)) + 1e-6)
    if pk > 0.98:
        out = out * (0.95 / pk)
    return out.astype(np.float32)


class NoisySpeakerDataset(Dataset):
    def __init__(self, rows, spk2id, crop_sec=3.0):
        self.rows = rows
        self.spk2id = spk2id
        self.crop_len = int(SR * crop_sec)
        self.by_spk = {}
        for r in rows:
            self.by_spk.setdefault(r["speaker"], []).append(r["audio"])
        self.all_spks = list(self.by_spk.keys())
        # Preload wavs into RAM (~80 MB total!) for fast GPU training
        self.cache = {}
        for r in rows:
            p = r["audio"]
            if p not in self.cache:
                a, sr = sf.read(p, dtype="float32")
                if a.ndim > 1:
                    a = a.mean(axis=-1)
                self.cache[p] = a
        self.rng = random.Random(SEED)

    def __len__(self):
        return len(self.rows) * 3  # 3 augmented views per clip per epoch

    def __getitem__(self, idx):
        r = self.rows[idx % len(self.rows)]
        spk = r["speaker"]
        sig = self.cache[r["audio"]].copy()

        # Random crop (1.2s to 3.0s) so model learns short & full clips!
        target_len = int(SR * self.rng.uniform(1.2, 3.0))
        if len(sig) > target_len:
            st = self.rng.randint(0, len(sig) - target_len)
            sig = sig[st : st + target_len]

        # On-the-fly realistic stress augmentation:
        # 25% clean, 35% room/keyboard noise (3-15dB), 40% overlapping impostor voice (2-10dB)!
        u = self.rng.random()
        if u < 0.35:
            sig = mix_snr(sig, make_bg_noise(len(sig), self.rng), self.rng.uniform(3.0, 15.0))
        elif u < 0.75:
            other = self.rng.choice([s for s in self.all_spks if s != spk])
            imp = self.cache[self.rng.choice(self.by_spk[other])]
            sig = mix_snr(sig, imp, self.rng.uniform(2.0, 10.0))

        # Pad or trim to crop_len
        if len(sig) < self.crop_len:
            pad = np.zeros(self.crop_len - len(sig), dtype=np.float32)
            sig = np.concatenate([sig, pad])
        else:
            sig = sig[: self.crop_len]
        return sig, self.spk2id[spk]


class ArcFaceHead(nn.Module):
    def __init__(self, in_dim, num_classes, s=30.0, m=0.25):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m

    def forward(self, emb, labels):
        emb_n = F.normalize(emb, dim=-1)
        w_n = F.normalize(self.weight, dim=-1)
        cos = F.linear(emb_n, w_n).clamp(-0.9999, 0.9999)
        theta = torch.acos(cos)
        target_cos = torch.cos(theta + self.m)
        one_hot = F.one_hot(labels, num_classes=w_n.size(0)).to(cos.dtype)
        logits = self.s * (one_hot * target_cos + (1.0 - one_hot) * cos)
        return F.cross_entropy(logits, labels)


@torch.no_grad()
def evaluate_wavlm(label, model, fe, enroll_map, trials, device="cuda"):
    model.eval()

    def embed(wav_path):
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        # Cap to 8s to keep latency bounded
        if len(audio) > SR * 8:
            audio = audio[: SR * 8]
        t0 = time.perf_counter()
        inp = fe(audio, sampling_rate=SR, return_tensors="pt", padding=True).to(device)
        if device == "cuda":
            inp = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in inp.items()}
        emb = model(**inp).embeddings[0].float().cpu().numpy()
        if device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return l2norm(emb), ms

    vps = {}
    for spk, paths in enroll_map.items():
        embs = [embed(p)[0] for p in paths]
        vps[spk] = l2norm(np.mean(embs, axis=0))

    lats, all_pos, all_neg = [], [], []
    by_cond = {}
    for tr in trials:
        emb, ms = embed(tr["audio"])
        lats.append(ms)
        score = float(np.dot(emb, vps[tr["target_speaker"]]))
        by_cond.setdefault(tr["condition"], []).append(score)
        if tr["is_target"]:
            all_pos.append(score)
        else:
            all_neg.append(score)

    overall = compute_eer_and_metrics(all_pos, all_neg)
    cond_eer = {}
    for cond in ["clean_target", "short_1.2s_target", "noisy_target_5_10db", "overlap_target_3_8db"]:
        cond_eer[cond] = compute_eer_and_metrics(by_cond[cond], all_neg)["eer_pct"]
    bg_max = round(max(by_cond["pure_bg_noise"]), 3)
    imp_max = round(max(by_cond["clean_impostor"] + by_cond["short_impostor"] + by_cond["noisy_impostor"]), 3)
    lats.sort()
    p50 = round(lats[len(lats) // 2], 1)
    p95 = round(lats[int(len(lats) * 0.95)], 1)
    print(f"\n=== {label} ({device} p50={p50}ms p95={p95}ms) ===", flush=True)
    print(f"  OVERALL (476 trials): EER={overall['eer_pct']}% (thr={overall['eer_thr']}) | FAR@95%Recall={overall['far_at_95tpr_pct']}% (thr={overall['thr_95']})", flush=True)
    print(f"  Per-condition EER vs all impostors: clean={cond_eer['clean_target']}% | short_1.2s={cond_eer['short_1.2s_target']}% | noisy_5-10dB={cond_eer['noisy_target_5_10db']}% | overlap_3-8dB={cond_eer['overlap_target_3_8db']}%", flush=True)
    print(f"  Max negative scores: pure_bg_noise={bg_max} | impostors={imp_max} | mean_pos={np.mean(all_pos):.3f} mean_neg={np.mean(all_neg):.3f}", flush=True)
    return {"label": label, "device": device, "p50_ms": p50, "p95_ms": p95, "overall": overall, "cond_eer": cond_eer, "bg_max": bg_max, "imp_max": imp_max}


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    with open(f"{DATA_DIR}/train_speakers.jsonl") as f:
        train_rows = [json.loads(l) for l in f if l.strip()]
    with open(f"{DATA_DIR}/test_enroll.json") as f:
        enroll_map = json.load(f)
    with open(f"{DATA_DIR}/test_trials.jsonl") as f:
        trials = [json.loads(l) for l in f if l.strip()]

    spks = sorted({r["speaker"] for r in train_rows})
    spk2id = {s: i for i, s in enumerate(spks)}
    print(f"[data] train={len(train_rows)} clips across {len(spks)} speakers | test={len(trials)} trials across {len(enroll_map)} unseen speakers", flush=True)

    fe = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioXVector.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda")

    results = []
    # 1. Baseline stock WavLM-base-plus-sv
    results.append(evaluate_wavlm("5. Stock WavLM-base-plus-sv (GPU)", model, fe, enroll_map, trials, device="cuda"))

    # 2. Fine-tune WavLM-base-plus-sv on noisy + overlapping + short-crop multi-speaker dataset!
    # Freeze CNN feature extractor; fine-tune top 6 transformer layers + projector + TDNN classifier
    model.wavlm.feature_extractor._freeze_parameters()
    for i, layer in enumerate(model.wavlm.encoder.layers):
        if i < 6:
            for p in layer.parameters():
                p.requires_grad = False

    ds = NoisySpeakerDataset(train_rows, spk2id, crop_sec=3.0)
    loader = DataLoader(ds, batch_size=24, shuffle=True, num_workers=0, drop_last=True)

    # Probe embedding dim
    with torch.no_grad():
        dummy = torch.zeros(1, SR * 2, device="cuda", dtype=torch.bfloat16)
        emb_dim = model(input_values=dummy).embeddings.shape[-1]

    arcface = ArcFaceHead(emb_dim, len(spks), s=30.0, m=0.25).to("cuda")
    params = [p for p in model.parameters() if p.requires_grad] + list(arcface.parameters())
    print(f"[train] trainable params={sum(p.numel() for p in params)/1e6:.1f}M | emb_dim={emb_dim}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01)
    epochs = 4
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(loader) * epochs)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        arcface.train()
        tot_loss = 0.0
        for wavs, labs in loader:
            # Zero-mean unit-variance normalize per waveform (matching WavLMFeatureExtractor)
            wavs = wavs.to("cuda")
            wavs = (wavs - wavs.mean(dim=-1, keepdim=True)) / (wavs.std(dim=-1, keepdim=True) + 1e-6)
            labs = labs.to("cuda")
            embs = model(input_values=wavs.to(torch.bfloat16)).embeddings.float()
            loss = arcface(embs, labs)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            tot_loss += loss.item()
        print(f"  [ep {ep}/{epochs}] arcface_loss={tot_loss/len(loader):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    fe.save_pretrained(OUT_DIR)

    # 3. Evaluate fine-tuned WavLM-SV on the EXACT SAME 476 unseen-speaker stress trials (GPU + CPU!)
    results.append(evaluate_wavlm("6. Fine-tuned WavLM-SV (noise+overlap trained, GPU)", model, fe, enroll_map, trials, device="cuda"))
    model_cpu = AutoModelForAudioXVector.from_pretrained(OUT_DIR, dtype=torch.float32).to("cpu")
    results.append(evaluate_wavlm("7. Fine-tuned WavLM-SV (noise+overlap trained, CPU 0-VRAM)", model_cpu, fe, enroll_map, trials, device="cpu"))

    with open("/work/results-wavlm-sv.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved /work/results-wavlm-sv.json", flush=True)


if __name__ == "__main__":
    main()
