#!/usr/bin/env python3
"""
Local PEFT LoRA fine-tuning of openai/whisper-large-v3-turbo on the RTX 5070 Ti.
- Trains on mixed multi-voice domain audio + real human LibriSpeech audio (train.jsonl).
- Selects best epoch solely on internal val.jsonl (LOWEST_VAL).
- Merges LoRA into base weights and saves a full Hugging Face checkpoint ready for convert-h5-to-ggml.py.
"""
import argparse, copy, json, math, os, random, time
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

MODEL_ID = "openai/whisper-large-v3-turbo"
DATA_DIR = "/data/whisper-ft"
OUT_DIR = "/out/whisper-ft/whisper-turbo-paseo-hf"


class WhisperAudioDataset(Dataset):
    def __init__(self, rows, processor):
        self.rows = rows
        self.processor = processor
        self.tok = processor.tokenizer
        self.fe = processor.feature_extractor
        # Exact English transcribe prefix without timestamps (matches whisper.cpp -l en -nt)
        self.prefix_ids = self.tok.get_decoder_prompt_ids(language="en", task="transcribe", no_timestamps=True)
        self.sot_id = self.tok.convert_tokens_to_ids("<|startoftranscript|>")
        self.prefix_tokens = [self.sot_id] + [tid for _, tid in self.prefix_ids]
        self.eos_id = self.tok.eos_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        audio, sr = sf.read(r["audio"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        feats = self.fe(audio, sampling_rate=16000, return_tensors="pt").input_features[0]
        text_ids = self.tok(r["text"], add_special_tokens=False).input_ids
        # decoder_input_ids: prefix + text; labels: -100 on prefix (except first text token), then text + eos
        full_labels = self.prefix_tokens[1:] + text_ids + [self.eos_id]
        decoder_input_ids = [self.sot_id] + self.prefix_tokens[1:] + text_ids
        # Mask prefix tokens in loss so we only train on actual transcript + EOS
        prefix_len = len(self.prefix_tokens) - 1
        labels = [-100] * prefix_len + text_ids + [self.eos_id]
        return feats, decoder_input_ids, labels


def make_collate(pad_id):
    def collate(batch):
        feats, dec_in, labs = zip(*batch)
        input_features = torch.stack(feats, dim=0)
        max_len = max(len(x) for x in dec_in)
        dec_t = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        lab_t = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, (d, l) in enumerate(zip(dec_in, labs)):
            dec_t[i, : len(d)] = torch.tensor(d, dtype=torch.long)
            lab_t[i, : len(l)] = torch.tensor(l, dtype=torch.long)
        return input_features, dec_t, lab_t
    return collate


@torch.no_grad()
def eval_loss(model, loader, device):
    model.eval()
    total_loss = 0.0
    n = 0
    for feats, dec_in, labels in loader:
        feats = feats.to(device, dtype=torch.bfloat16)
        dec_in = dec_in.to(device)
        labels = labels.to(device)
        out = model(input_features=feats, decoder_input_ids=dec_in, labels=labels)
        total_loss += out.loss.item() * feats.size(0)
        n += feats.size(0)
    return total_loss / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    with open(f"{DATA_DIR}/train.jsonl") as f:
        train_rows = [json.loads(l) for l in f if l.strip()]
    with open(f"{DATA_DIR}/val.jsonl") as f:
        val_rows = [json.loads(l) for l in f if l.strip()]
    print(f"[data] train={len(train_rows)} val={len(val_rows)}", flush=True)

    t0 = time.time()
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    base_model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lcfg).to("cuda")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[load] {MODEL_ID} loaded in {time.time()-t0:.1f}s | trainable={trainable/1e6:.2f}M / {total/1e6:.1f}M ({100*trainable/total:.2f}%) | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    collate = make_collate(processor.tokenizer.pad_token_id)
    train_loader = DataLoader(WhisperAudioDataset(train_rows, processor), batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(WhisperAudioDataset(val_rows, processor), batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)

    val0 = eval_loss(model, val_loader, "cuda")
    print(f"[eval ep=0 BASE] val_loss={val0:.4f}", flush=True)

    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = max(4, int(total_steps * 0.1))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val = val0
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        steps_ep = 0
        for step_i, (feats, dec_in, labels) in enumerate(train_loader, 1):
            feats = feats.to("cuda", dtype=torch.bfloat16)
            dec_in = dec_in.to("cuda")
            labels = labels.to("cuda")
            loss = model(input_features=feats, decoder_input_ids=dec_in, labels=labels).loss / args.grad_accum
            loss.backward()
            running += loss.item() * args.grad_accum
            if step_i % args.grad_accum == 0 or step_i == len(train_loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                steps_ep += 1
                if steps_ep == 1 or steps_ep % 20 == 0:
                    print(f"  [ep {ep} step {steps_ep}] loss={running/step_i:.4f} vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

        vl = eval_loss(model, val_loader, "cuda")
        tag = ""
        if vl < best_val:
            best_val = vl
            merged = copy.deepcopy(model).merge_and_unload()
            merged.to(dtype=torch.float16)
            merged.save_pretrained(OUT_DIR, safe_serialization=False)  # pytorch_model.bin + config/vocab for ggml converter
            processor.save_pretrained(OUT_DIR)
            del merged
            with open(os.path.join(OUT_DIR, "train_meta.json"), "w") as f:
                json.dump({"epoch": ep, "val_loss": round(vl, 4), "base_val_loss": round(val0, 4), "peak_vram_gb": round(torch.cuda.max_memory_allocated()/1e9, 2)}, f, indent=2)
            tag = " <-- NEW LOWEST_VAL (merged & saved)"
        print(f"[ep {ep}/{args.epochs}] train_loss={running/len(train_loader):.4f} val_loss={vl:.4f} peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB{tag}", flush=True)

    print(f"[DONE] Whisper LoRA trained in {time.time()-t_train:.1f}s | best_val_loss={best_val:.4f} (base={val0:.4f})", flush=True)


if __name__ == "__main__":
    main()
