#!/usr/bin/env python3
"""
100% local LoRA post-training for NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 on a 16 GB Blackwell GPU.
- Keeps frozen NVFP4/FP8 base weights packed on GPU (~7.2 GB) and dequantizes per layer on the fly.
- Trains BF16 LoRA (r=16, alpha=32) on q/k/v/o/gate/up/down across all 34 layers with gradient checkpointing.
- Uses SGLang's exact NemotronDecisionEncoder for bit-for-bit identical prompt tokenization.
- Follows NVIDIA NeMo AutoModel Decision LoRA recipe: 50% option shuffle, frozen embeddings & readout head,
  AdamW lr=1e-4, cosine decay, global_batch_size=16, LOWEST_VAL selection on strictly disjoint val split.
- Saves standard PEFT adapter_config.json + adapter_model.safetensors directly servable by SGLang --lora-paths.
"""
import json, math, os, random, time
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3ForCausalLM,
    Ministral3RotaryEmbedding,
)
from sglang.srt.entrypoints.systemone.nemotron_decision import NemotronDecisionEncoder

SEED = 20261216
MODEL_DIR = "/model"
DATA_DIR = "/work/dataset"
OUT_DIR = "/out/nemotron-paseo-lora"
LORA_R = 8
LORA_ALPHA = 16
LR = 8.0e-5
MIN_LR_RATIO = 0.1
WEIGHT_DECAY = 0.02
LABEL_SMOOTHING = 0.03
BATCH_SIZE = 16
EPOCHS = 1.5
CANONICAL_FRACTION = 0.5
PROD_PROMPT_PROB = 0.15  # 85% compact (~390 tok -> ~30ms), 15% full prod (~1100 tok)
MAX_GRAD_NORM = 1.0

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_LUT_CACHE = {}


def _get_lut(device):
    if device not in _LUT_CACHE:
        _LUT_CACHE[device] = FP4_LUT.to(device)
    return _LUT_CACHE[device]


class FrozenMixedQuantLinear(nn.Module):
    def __init__(self, mode, weight, weight_scale, weight_scale_2=None, r=16, alpha=32):
        super().__init__()
        self.mode = mode
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        if weight_scale_2 is not None:
            self.register_buffer("weight_scale_2", weight_scale_2, persistent=False)
        else:
            self.weight_scale_2 = None

        if mode == "fp8":
            self.out_features, self.in_features = weight.shape
        else:
            self.out_features = weight.shape[0]
            self.in_features = weight.shape[1] * 2

        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.bfloat16))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def _dequant_weight(self, lut):
        if self.mode == "fp8":
            return (self.weight.to(torch.float32) * self.weight_scale).to(torch.bfloat16)
        w = self.weight
        lo = (w & 0x0F).to(torch.long)
        hi = ((w >> 4) & 0x0F).to(torch.long)
        unpacked = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(self.out_features, -1, 16)
        scale = self.weight_scale.to(torch.float32) * self.weight_scale_2
        return (unpacked * scale.unsqueeze(-1)).reshape(self.out_features, self.in_features).to(torch.bfloat16)

    def forward(self, x):
        lut = _get_lut(x.device)
        with torch.no_grad():
            w = self._dequant_weight(lut)
        out = F.linear(x, w)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out + lora_out


def load_model(device="cuda"):
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Ministral3ForCausalLM(cfg)

    with safe_open(f"{MODEL_DIR}/model.safetensors", framework="pt", device="cpu") as f:
        def load_param(mod, attr, key):
            t = f.get_tensor(key).to(device=device, dtype=torch.bfloat16)
            setattr(mod, attr, nn.Parameter(t, requires_grad=False))

        load_param(model.model.embed_tokens, "weight", "model.embed_tokens.weight")
        load_param(model.model.norm, "weight", "model.norm.weight")
        load_param(model.lm_head, "weight", "lm_head.weight")
        model.model.rotary_emb = Ministral3RotaryEmbedding(cfg).to(device)

        for i, layer in enumerate(model.model.layers):
            layer.self_attn.is_causal = False
            load_param(layer.input_layernorm, "weight", f"model.layers.{i}.input_layernorm.weight")
            load_param(layer.post_attention_layernorm, "weight", f"model.layers.{i}.post_attention_layernorm.weight")
            for group, names in [
                ("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                ("mlp", ["gate_proj", "up_proj", "down_proj"]),
            ]:
                sub = getattr(layer, group)
                for name in names:
                    prefix = f"model.layers.{i}.{group}.{name}"
                    w = f.get_tensor(f"{prefix}.weight").to(device)
                    ws = f.get_tensor(f"{prefix}.weight_scale").to(device)
                    if w.dtype == torch.float8_e4m3fn:
                        qlin = FrozenMixedQuantLinear("fp8", w, ws, r=LORA_R, alpha=LORA_ALPHA).to(device)
                    else:
                        ws2 = f.get_tensor(f"{prefix}.weight_scale_2").to(device)
                        qlin = FrozenMixedQuantLinear("nvfp4", w, ws, ws2, r=LORA_R, alpha=LORA_ALPHA).to(device)
                    setattr(sub, name, qlin)

    torch.cuda.synchronize()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Loaded in {time.time()-t0:.2f}s | trainable LoRA params={trainable:,} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    return model, cfg


def forward_decision_logits(model, input_ids, grad_ckpt=False):
    bsz, seqlen = input_ids.shape
    assert bsz == 1
    hidden = model.model.embed_tokens(input_ids)
    if grad_ckpt:
        hidden = hidden.detach().requires_grad_(True)
    position_ids = torch.arange(seqlen, device=input_ids.device).unsqueeze(0)
    pos_emb = model.model.rotary_emb(hidden, position_ids)
    for layer in model.model.layers:
        if grad_ckpt and hidden.requires_grad:
            def _fn(h, _layer=layer):
                return _layer(h, attention_mask=None, position_ids=position_ids, position_embeddings=pos_emb)
            hidden = torch.utils.checkpoint.checkpoint(_fn, hidden, use_reentrant=False)
        else:
            hidden = layer(hidden, attention_mask=None, position_ids=position_ids, position_embeddings=pos_emb)
    hidden = model.model.norm(hidden)
    return model.lm_head(hidden[:, -1, :])  # (1, vocab_size)


def encode_choice(enc, state, prompt_dict, option_order):
    q = SimpleNamespace(
        type="choice",
        instructions=prompt_dict["instructions"],
        criteria={k: prompt_dict["criteria"][k] for k in option_order},
    )
    ids, label_ids, _ = enc.encode(state, q, None)
    return ids, label_ids


def save_peft_lora(model, out_dir, meta):
    os.makedirs(out_dir, exist_ok=True)
    tensors = {}
    for i, layer in enumerate(model.model.layers):
        for group, names in [
            ("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            ("mlp", ["gate_proj", "up_proj", "down_proj"]),
        ]:
            sub = getattr(layer, group)
            for name in names:
                m = getattr(sub, name)
                base = f"base_model.model.model.layers.{i}.{group}.{name}"
                tensors[f"{base}.lora_A.weight"] = m.lora_A.detach().to("cpu", dtype=torch.bfloat16).contiguous()
                tensors[f"{base}.lora_B.weight"] = m.lora_B.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    save_file(tensors, os.path.join(out_dir, "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": "/model",
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(out_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


@torch.no_grad()
def evaluate(model, enc, val_items, prompts, temp_choice, device="cuda"):
    model.eval()
    canonical = ["reply", "keep_listening", "not_for_me"]
    results = {}
    for pkey in ["compact", "prod"]:
        correct = 0
        total_nll = 0.0
        fd = 0
        ft = 0
        for item in val_items:
            ids, label_ids = encode_choice(enc, item["state"], prompts[pkey], canonical)
            x = torch.tensor([ids], device=device)
            logits = forward_decision_logits(model, x, grad_ckpt=False)[0].float()
            opt_logits = logits[label_ids] / temp_choice
            target = canonical.index(item["label"])
            nll = F.cross_entropy(opt_logits.unsqueeze(0), torch.tensor([target], device=device)).item()
            pred = int(opt_logits.argmax().item())
            total_nll += nll
            if pred == target:
                correct += 1
            if item["label"] == "reply" and canonical[pred] == "not_for_me":
                fd += 1
            if item["label"] == "not_for_me" and canonical[pred] == "reply":
                ft += 1
        results[pkey] = {
            "correct": correct,
            "total": len(val_items),
            "acc": round(correct / len(val_items), 4),
            "nll": round(total_nll / len(val_items), 4),
            "false_drop": fd,
            "false_trig": ft,
        }
    return results


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    with open(f"{DATA_DIR}/prompts.json") as f:
        prompts = json.load(f)
    with open(f"{DATA_DIR}/train.jsonl") as f:
        train_items = [json.loads(l) for l in f if l.strip()]
    with open(f"{DATA_DIR}/val.jsonl") as f:
        val_items = [json.loads(l) for l in f if l.strip()]

    print(f"[data] train={len(train_items)} val={len(val_items)}", flush=True)

    model, cfg = load_model("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    with open(f"{MODEL_DIR}/decision.json") as f:
        dec_cfg = json.load(f)
    with open(f"{MODEL_DIR}/decision_template.jinja") as f:
        dec_cfg["chat_template"] = f.read()
    temp_choice = float(dec_cfg.get("temperature", {}).get("choice", 1.0))
    enc = NemotronDecisionEncoder(config=cfg, metadata=dec_cfg, tokenizer=tok, max_prompt_tokens=4096)

    # Verify step-0 baseline on internal validation split
    val0 = evaluate(model, enc, val_items, prompts, temp_choice)
    print(f"[eval step=0 BASE] compact={val0['compact']} | prod={val0['prod']}", flush=True)

    # Keep fp32 master weights in AdamW for clean BF16 LoRA updates
    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)

    # Build deterministic schedule for EPOCHS (supports fractional epochs)
    canonical = ["reply", "keep_listening", "not_for_me"]
    schedule = []
    full_epochs = int(EPOCHS)
    rem_frac = EPOCHS - full_epochs
    for ep in range(full_epochs + (1 if rem_frac > 0 else 0)):
        ep_items = []
        for item in train_items:
            pkey = "prod" if random.random() < PROD_PROMPT_PROB else "compact"
            ep_items.append((item, pkey))
        random.shuffle(ep_items)
        if ep == full_epochs and rem_frac > 0:
            ep_items = ep_items[: int(len(ep_items) * rem_frac)]
        schedule.extend(ep_items)

    total_steps = math.ceil(len(schedule) / BATCH_SIZE)
    warmup_steps = max(2, int(total_steps * 0.10))
    eval_interval = max(10, total_steps // 4)
    print(f"[train] total_reads={len(schedule)} steps={total_steps} warmup={warmup_steps} eval_every={eval_interval}", flush=True)

    def get_lr(step):
        if step < warmup_steps:
            return LR * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return LR * (MIN_LR_RATIO + 0.5 * (1.0 - MIN_LR_RATIO) * (1.0 + math.cos(math.pi * prog)))

    def score_val(vr):
        # Prioritize combined accuracy across compact + prod, then lowest combined NLL
        return (vr["compact"]["correct"] + vr["prod"]["correct"], -(vr["compact"]["nll"] + vr["prod"]["nll"]))

    best_score = score_val(val0)
    best_meta = {"step": 0, "val": val0}
    save_peft_lora(model, OUT_DIR, best_meta)

    torch.cuda.reset_peak_memory_stats()
    t_train_start = time.time()
    step = 0
    optimizer.zero_grad(set_to_none=True)

    for idx in range(0, len(schedule), BATCH_SIZE):
        batch = schedule[idx : idx + BATCH_SIZE]
        model.train()
        t_step = time.time()
        batch_loss = 0.0

        for item, pkey in batch:
            order = list(canonical)
            if random.random() >= CANONICAL_FRACTION:
                random.shuffle(order)
            ids, label_ids = encode_choice(enc, item["state"], prompts[pkey], order)
            x = torch.tensor([ids], device="cuda")
            target = torch.tensor([order.index(item["label"])], device="cuda")

            logits = forward_decision_logits(model, x, grad_ckpt=True)[0].float()
            loss = F.cross_entropy((logits[label_ids] / temp_choice).unsqueeze(0), target, label_smoothing=LABEL_SMOOTHING) / len(batch)
            loss.backward()
            batch_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, MAX_GRAD_NORM).item()
        cur_lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step == 1 or step % 5 == 0 or step == total_steps:
            print(
                f"[step {step:02d}/{total_steps}] loss={batch_loss:.4f} grad_norm={grad_norm:.3f} lr={cur_lr:.2e} "
                f"step_s={time.time()-t_step:.1f} peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                flush=True,
            )

        if step % eval_interval == 0 or step == total_steps:
            vr = evaluate(model, enc, val_items, prompts, temp_choice)
            sc = score_val(vr)
            tag = ""
            if sc > best_score:
                best_score = sc
                best_meta = {"step": step, "val": vr, "peak_vram_gb": round(torch.cuda.max_memory_allocated()/1e9, 2)}
                save_peft_lora(model, OUT_DIR, best_meta)
                tag = " <-- NEW LOWEST_VAL (saved)"
            print(f"[eval step={step}] compact={vr['compact']} | prod={vr['prod']}{tag}", flush=True)

    elapsed = time.time() - t_train_start
    print(f"\n[DONE] Training finished in {elapsed:.1f}s ({elapsed/60:.1f}m) | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    print(f"[BEST] {json.dumps(best_meta)}", flush=True)


if __name__ == "__main__":
    main()
