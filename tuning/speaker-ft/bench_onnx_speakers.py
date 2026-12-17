#!/usr/bin/env python3
"""
Head-to-head benchmark of ONNX speaker verification models (CPU, 0 VRAM) via sherpa-onnx:
1. Current wespeaker_en_voxceleb_CAM++_LM.onnx (raw maxScore vs centroid + energy-trim)
2. NVIDIA nemo_en_titanet_large.onnx (centroid + energy-trim)
3. WeSpeaker wespeaker_en_voxceleb_resnet293_LM.onnx (centroid + energy-trim)
Evaluated on ALL 476 strictly unseen-speaker stress trials (28 unseen speakers, 3 enrollment clips each).
"""
import json, os, time
import numpy as np
import soundfile as sf
import sherpa_onnx

DATA_DIR = "/data/speaker-ft"
SR = 16000


def trim_silence(samples: np.ndarray, top_db: float = 25.0) -> np.ndarray:
    """Simple fast energy-based speech frame selector (0 deps, trivial to port to JS!)."""
    frame = int(SR * 0.025)  # 25ms
    hop = int(SR * 0.010)    # 10ms
    if len(samples) < frame * 4:
        return samples
    n_frames = 1 + (len(samples) - frame) // hop
    energies = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = samples[i * hop : i * hop + frame]
        energies[i] = np.mean(seg * seg)
    max_e = float(np.max(energies)) + 1e-10
    thresh = max_e * (10.0 ** (-top_db / 10.0))
    # Keep frames above threshold (with small hangover)
    keep = np.zeros(len(samples), dtype=bool)
    for i in range(n_frames):
        if energies[i] >= thresh:
            s = max(0, i * hop - hop * 3)
            e = min(len(samples), i * hop + frame + hop * 3)
            keep[s:e] = True
    kept = samples[keep]
    return kept if len(kept) >= int(SR * 0.4) else samples


def l2norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def compute_eer_and_metrics(scores_pos, scores_neg):
    all_s = sorted(set(list(scores_pos) + list(scores_neg)))
    pos = np.asarray(scores_pos, dtype=np.float32)
    neg = np.asarray(scores_neg, dtype=np.float32)
    best_eer = 1.0
    best_thr = 0.5
    for thr in all_s:
        far = float(np.mean(neg >= thr))
        frr = float(np.mean(pos < thr))
        eer = 0.5 * (far + frr)
        if abs(far - frr) < abs(best_eer - 0.5) or eer < best_eer:
            pass
    # Exact EER where FAR ~= FRR
    min_diff = 1e9
    for thr in np.linspace(-0.2, 0.95, 461):
        far = float(np.mean(neg >= thr))
        frr = float(np.mean(pos < thr))
        d = abs(far - frr)
        if d < min_diff:
            min_diff = d
            best_eer = 0.5 * (far + frr)
            best_thr = float(thr)
    # Also compute FAR @ 95% Target Recall (TPR >= 0.95)
    thr_95 = float(np.percentile(pos, 5))
    far_at_95 = float(np.mean(neg >= thr_95))
    return {
        "eer_pct": round(best_eer * 100, 2),
        "eer_thr": round(best_thr, 3),
        "far_at_95tpr_pct": round(far_at_95 * 100, 2),
        "thr_95": round(thr_95, 3),
    }


def eval_sherpa_model(label, model_path, enroll_map, trials, use_centroid=True, use_trim=True):
    t_load = time.perf_counter()
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=model_path, num_threads=4, debug=False, provider="cpu"
    )
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    load_ms = (time.perf_counter() - t_load) * 1000.0

    def embed(wav_path):
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        if use_trim:
            audio = trim_silence(audio)
        t0 = time.perf_counter()
        s = ext.create_stream()
        s.accept_waveform(sr, audio)
        s.input_finished()
        emb = np.array(ext.compute(s), dtype=np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
        return l2norm(emb), ms

    # Enroll all 28 unseen speakers (3 clips each)
    vps = {}
    for spk, paths in enroll_map.items():
        embs = [embed(p)[0] for p in paths]
        if use_centroid:
            vps[spk] = [l2norm(np.mean(embs, axis=0))]
        else:
            vps[spk] = embs

    # Score all 476 trials
    lats = []
    by_cond = {}
    all_pos, all_neg = [], []
    for tr in trials:
        emb, ms = embed(tr["audio"])
        lats.append(ms)
        refs = vps[tr["target_speaker"]]
        score = max(float(np.dot(emb, r)) for r in refs)
        cond = tr["condition"]
        by_cond.setdefault(cond, []).append(score)
        if tr["is_target"]:
            all_pos.append(score)
        else:
            all_neg.append(score)

    overall = compute_eer_and_metrics(all_pos, all_neg)
    # Also compute per-condition EER against ALL negative impostors/noise
    cond_eer = {}
    for cond in ["clean_target", "short_1.2s_target", "noisy_target_5_10db", "overlap_target_3_8db"]:
        cond_eer[cond] = compute_eer_and_metrics(by_cond[cond], all_neg)["eer_pct"]
    # Pure bg noise max score
    bg_max = round(max(by_cond["pure_bg_noise"]), 3)
    imp_max = round(max(by_cond["clean_impostor"] + by_cond["short_impostor"] + by_cond["noisy_impostor"]), 3)
    lats.sort()
    p50 = round(lats[len(lats) // 2], 1)
    p95 = round(lats[int(len(lats) * 0.95)], 1)
    size_mb = round(os.path.getsize(model_path) / (1024 * 1024), 1)
    print(f"\n=== {label} ({size_mb} MB, load={load_ms:.0f}ms, CPU p50={p50}ms p95={p95}ms) ===")
    print(f"  OVERALL (476 trials): EER={overall['eer_pct']}% (thr={overall['eer_thr']}) | FAR@95%Recall={overall['far_at_95tpr_pct']}% (thr={overall['thr_95']})")
    print(f"  Per-condition EER vs all impostors: clean={cond_eer['clean_target']}% | short_1.2s={cond_eer['short_1.2s_target']}% | noisy_5-10dB={cond_eer['noisy_target_5_10db']}% | overlap_3-8dB={cond_eer['overlap_target_3_8db']}%")
    print(f"  Max negative scores: pure_bg_noise={bg_max} | impostors={imp_max} | mean_pos={np.mean(all_pos):.3f} mean_neg={np.mean(all_neg):.3f}")
    return {
        "label": label, "size_mb": size_mb, "load_ms": round(load_ms, 1), "p50_ms": p50, "p95_ms": p95,
        "overall": overall, "cond_eer": cond_eer, "bg_max": bg_max, "imp_max": imp_max,
    }


def main():
    with open(f"{DATA_DIR}/test_enroll.json") as f:
        enroll_map = json.load(f)
    with open(f"{DATA_DIR}/test_trials.jsonl") as f:
        trials = [json.loads(l) for l in f if l.strip()]

    res = []
    res.append(eval_sherpa_model("1. Current CAM++_LM (raw maxScore, no trim)", "/cam_model/wespeaker_en_voxceleb_CAM++_LM.onnx", enroll_map, trials, use_centroid=False, use_trim=False))
    res.append(eval_sherpa_model("2. Current CAM++_LM (centroid + energy-trim)", "/cam_model/wespeaker_en_voxceleb_CAM++_LM.onnx", enroll_map, trials, use_centroid=True, use_trim=True))
    res.append(eval_sherpa_model("3. NVIDIA TitaNet-Large ONNX (centroid + trim)", "/work/models/nemo_en_titanet_large.onnx", enroll_map, trials, use_centroid=True, use_trim=True))
    res.append(eval_sherpa_model("4. WeSpeaker ResNet293_LM ONNX (centroid + trim)", "/work/models/wespeaker_en_voxceleb_resnet293_LM.onnx", enroll_map, trials, use_centroid=True, use_trim=True))
    with open("/work/results-onnx-speakers.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
