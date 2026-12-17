#!/usr/bin/env python3
"""
Local knowledge-distillation trainer for fast-boot / low-VRAM voice-gate classifiers
(ModernBERT-large 395M, Qwen3-0.6B 600M, DeBERTa-v3-large 435M).
- Trains on strictly disjoint train_distill.jsonl (1,350) with internal val_distill.jsonl (183).
- Hybrid loss: 0.6 * CE(gold) + 0.4 * KL(teacher_probs || student_probs) when teacher agrees with gold,
  else 1.0 * CE(gold).
- Selects checkpoint solely on internal validation (LOWEST_VAL: highest acc, lowest NLL).
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup

LABELS = ["reply", "keep_listening", "not_for_me"]
LABEL2ID = {k: i for i, k in enumerate(LABELS)}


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


class GateDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        text = format_state(r["state"])
        gold = LABEL2ID[r["label"]]
        tp = r.get("teacher_probs") or {}
        t_vec = [float(tp.get(k, 0.0)) for k in LABELS]
        s = sum(t_vec)
        if s > 0:
            t_vec = [v / s for v in t_vec]
        else:
            t_vec = [1.0 if i == gold else 0.0 for i in range(3)]
        agree = 1.0 if r.get("teacher_choice") == r["label"] else 0.0
        return text, gold, t_vec, agree


def make_collate(tok, max_len):
    def collate(batch):
        texts, golds, tvecs, agrees = zip(*batch)
        enc = tok(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return (
            enc,
            torch.tensor(golds, dtype=torch.long),
            torch.tensor(tvecs, dtype=torch.float32),
            torch.tensor(agrees, dtype=torch.float32),
        )
    return collate


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    total_nll = 0.0
    fd = 0
    ft = 0
    for enc, golds, _, _ in loader:
        enc = {k: v.to(device) for k, v in enc.items()}
        golds = golds.to(device)
        logits = model(**enc).logits.float()
        total_nll += F.cross_entropy(logits, golds, reduction="sum").item()
        preds = logits.argmax(dim=-1)
        correct += (preds == golds).sum().item()
        total += golds.size(0)
        fd += ((golds == 0) & (preds == 2)).sum().item()
        ft += ((golds == 2) & (preds == 0)).sum().item()
    return {
        "correct": correct,
        "total": total,
        "acc": round(correct / total, 4),
        "nll": round(total_nll / total, 4),
        "false_drop": fd,
        "false_trig": ft,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default="/work/dataset")
    ap.add_argument("--train-file", default="train_distill.jsonl")
    ap.add_argument("--val-file", default="val_distill.jsonl")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--kl-weight", type=float, default=0.4)
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    with open(os.path.join(args.data_dir, args.train_file)) as f:
        train_rows = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(args.data_dir, args.val_file)) as f:
        val_rows = [json.loads(l) for l in f if l.strip()]

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        num_labels=3,
        id2label={i: k for i, k in enumerate(LABELS)},
        label2id=LABEL2ID,
        torch_dtype=torch.bfloat16,
    )
    if model.config.pad_token_id is None and tok.pad_token_id is not None:
        model.config.pad_token_id = tok.pad_token_id

    if args.lora_r > 0:
        from peft import LoraConfig, get_peft_model, TaskType
        lcfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=["score"],
        )
        model = get_peft_model(model, lcfg)

    device = "cuda"
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[load] {args.model_id} params={params/1e6:.1f}M trainable={trainable/1e6:.2f}M in {time.time()-t0:.2f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    collate = make_collate(tok, args.max_len)
    train_loader = DataLoader(GateDataset(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(GateDataset(val_rows), batch_size=32, shuffle=False, collate_fn=collate)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = max(5, int(total_steps * 0.1))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_score = (-1, -1e9)
    best_meta = None
    os.makedirs(args.out_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for enc, golds, tvecs, agrees in train_loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            golds = golds.to(device)
            tvecs = tvecs.to(device)
            agrees = agrees.to(device)

            logits = model(**enc).logits.float()
            ce = F.cross_entropy(logits, golds, reduction="none")
            log_p = F.log_softmax(logits, dim=-1)
            kl = F.kl_div(log_p, tvecs.clamp(min=1e-6), reduction="none").sum(dim=-1)
            # Blend KL distillation where teacher agrees with gold; pure CE otherwise
            w_kl = args.kl_weight * agrees
            loss = ((1.0 - w_kl) * ce + w_kl * kl).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += loss.item()

        vr = evaluate(model, val_loader, device)
        sc = (vr["correct"], -vr["nll"])
        tag = ""
        if sc > best_score:
            best_score = sc
            best_meta = {
                "model_id": args.model_id,
                "epoch": ep,
                "lora_r": args.lora_r,
                "val": vr,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "params_m": round(params / 1e6, 1),
            }
            if args.lora_r > 0:
                import copy
                merged = copy.deepcopy(model).merge_and_unload()
                merged.save_pretrained(args.out_dir)
                del merged
            else:
                model.save_pretrained(args.out_dir)
            tok.save_pretrained(args.out_dir)
            with open(os.path.join(args.out_dir, "train_meta.json"), "w") as f:
                json.dump(best_meta, f, indent=2)
            tag = " <-- NEW LOWEST_VAL (saved)"
        print(
            f"[ep {ep}/{args.epochs}] train_loss={ep_loss/len(train_loader):.4f} "
            f"val={vr} peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB{tag}",
            flush=True,
        )

    print(f"[DONE] {args.model_id} trained in {time.time()-t_train:.1f}s | best={json.dumps(best_meta)}", flush=True)


if __name__ == "__main__":
    main()
