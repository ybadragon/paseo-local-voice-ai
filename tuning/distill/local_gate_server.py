#!/usr/bin/env python3
"""
Lightweight on-demand /v1/systemone HTTP server for our distilled Qwen3 voice-gate classifier.
- Starts at 0 MB GPU VRAM (lazy-loads on first request).
- Auto-unloads back to 0 MB GPU VRAM after IDLE_UNLOAD_SEC (default 180s = 3 minutes, matching Whisper).
- Reloads from Linux page cache in ~0.8-2.0s on the next spoken turn.
- Exposes exact TypeSafe /v1/systemone response shape so server.mjs works drop-in.
"""
import gc, os, threading, time
import torch
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any, Dict, Optional
import uvicorn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ["reply", "keep_listening", "not_for_me"]
MODEL_DIR = os.environ.get("GATE_MODEL_DIR", "/models/distill/qwen3-1.7b-lora")
IDLE_UNLOAD_SEC = float(os.environ.get("GATE_IDLE_UNLOAD_SEC", "180"))
PORT = int(os.environ.get("GATE_PORT", "8094"))
HOST = os.environ.get("GATE_HOST", "0.0.0.0")


def pick_device() -> str:
    env_dev = os.environ.get("GATE_DEVICE")
    if env_dev:
        return env_dev
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = pick_device()
DTYPE = torch.bfloat16 if DEVICE == "cuda" else (torch.float16 if DEVICE == "mps" else torch.float32)

app = FastAPI(title="Paseo Local Voice Gate")

_lock = threading.Lock()
_tok = None
_model = None
_last_used = 0.0
_last_load_ms = 0.0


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


def ensure_loaded():
    global _tok, _model, _last_used, _last_load_ms
    if _model is not None:
        _last_used = time.monotonic()
        return False
    t0 = time.perf_counter()
    if _tok is None:
        _tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    _model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, dtype=DTYPE
    ).to(DEVICE)
    _model.eval()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    _last_load_ms = (time.perf_counter() - t0) * 1000.0
    _last_used = time.monotonic()
    alloc_mb = torch.cuda.memory_allocated() / 1e6 if DEVICE == "cuda" else 0.0
    print(f"[gate] Loaded {MODEL_DIR} onto {DEVICE} in {_last_load_ms:.0f}ms | gpu_alloc={alloc_mb:.0f} MB", flush=True)
    return True


def unload_model():
    global _model
    with _lock:
        if _model is None:
            return False
        del _model
        _model = None
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        elif DEVICE == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        alloc_mb = torch.cuda.memory_allocated() / 1e6 if DEVICE == "cuda" else 0.0
        print(f"[gate] Unloaded model from {DEVICE} (idle) | gpu_alloc={alloc_mb:.0f} MB", flush=True)
        return True


def _idle_watcher():
    while True:
        time.sleep(5)
        if IDLE_UNLOAD_SEC > 0 and _model is not None:
            if (time.monotonic() - _last_used) >= IDLE_UNLOAD_SEC:
                unload_model()


threading.Thread(target=_idle_watcher, daemon=True).start()


class SystemOneReq(BaseModel):
    model: Optional[str] = "local-gate"
    state: Any
    questions: Dict[str, Any]


@app.get("/health")
def health():
    return {
        "ok": True,
        "loaded": _model is not None,
        "model_dir": MODEL_DIR,
        "idle_unload_sec": IDLE_UNLOAD_SEC,
        "last_load_ms": round(_last_load_ms, 1),
        "device": DEVICE,
        "gpu_alloc_mb": round(torch.cuda.memory_allocated() / 1e6, 1) if DEVICE == "cuda" else 0.0,
    }


@app.post("/unload")
def api_unload():
    unloaded = unload_model()
    return {"ok": True, "unloaded": unloaded}


@app.post("/v1/systemone")
def systemone(req: SystemOneReq):
    with _lock:
        t0 = time.perf_counter()
        was_cold = ensure_loaded()
        text = format_state(req.state if isinstance(req.state, dict) else {"said_so_far": str(req.state), "last_part": str(req.state)})
        with torch.inference_mode():
            enc = _tok(text, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
            logits = _model(**enc).logits[0].float()
            probs = F.softmax(logits, dim=-1).tolist()
            if DEVICE == "cuda":
                torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        _last_used = time.monotonic()

    best_i = max(range(3), key=lambda i: probs[i])
    conf = max(0.0, (3.0 * probs[best_i] - 1.0) / 2.0)
    turn_ans = {
        "type": "choice",
        "choice": LABELS[best_i],
        "confidence": conf,
        "probabilities": {LABELS[i]: probs[i] for i in range(3)},
    }
    answers = {qname: turn_ans for qname in req.questions.keys()}
    return {
        "model": os.path.basename(MODEL_DIR),
        "answers": answers,
        "meta": {"cold_load": was_cold, "ms": round(ms, 1)},
    }


if __name__ == "__main__":
    print(f"[gate] Starting on http://{HOST}:{PORT} | model={MODEL_DIR} | idle_unload={IDLE_UNLOAD_SEC}s (starts at 0 MB VRAM)", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
