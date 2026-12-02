import codecs
import gc
import io
import json
import math
import os
import pickle
import threading
import time
import zipfile
from collections import OrderedDict, defaultdict, deque
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import tiktoken
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


_TORCH_DTYPE_MAP: dict[str, np.dtype[Any]] = {
    "HalfStorage": np.dtype(np.float16),
    "FloatStorage": np.dtype(np.float32),
    "DoubleStorage": np.dtype(np.float64),
    "BFloat16Storage": np.dtype(np.uint16),
    "LongStorage": np.dtype(np.int64),
    "IntStorage": np.dtype(np.int32),
    "ShortStorage": np.dtype(np.int16),
    "CharStorage": np.dtype(np.int8),
    "ByteStorage": np.dtype(np.uint8),
    "BoolStorage": np.dtype(np.bool_),
}


class _StorageSpec:
    def __init__(
        self, storage_type: np.dtype[Any], key: str, is_bfloat16: bool = False
    ):
        self.storage_type = storage_type
        self.key = key
        self.is_bfloat16 = is_bfloat16


def _rebuild_tensor_v2(
    storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None
):
    return (storage, storage_offset, size, stride)


def _decode_bfloat16_to_float32(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.uint32) << 16).view(np.float32)


def load_pt_checkpoint(path: str) -> tuple[GPTConfig, dict[str, np.ndarray]]:
    # pytorch .pt files are just zip archives (data.pkl + raw tensor blobs)
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        if not names:
            raise ValueError("Empty checkpoint archive")
        prefix = f"{names[0].split('/', 1)[0]}/" if "/" in names[0] else ""
        pkl_bytes = zf.read(f"{prefix}data.pkl")

        # only allow tensor rebuild globals (same safety as weights_only=True)
        class _SafeUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in _TORCH_DTYPE_MAP:
                    return name
                raise pickle.UnpicklingError(f"Disallowed global: {module}.{name}")

            def persistent_load(self, saved_id):
                _, storage_name, key, _location, _numel = saved_id
                if storage_name not in _TORCH_DTYPE_MAP:
                    raise ValueError(
                        f"Unsupported checkpoint storage type: {storage_name}"
                    )
                return _StorageSpec(
                    _TORCH_DTYPE_MAP[storage_name],
                    key,
                    is_bfloat16=(storage_name == "BFloat16Storage"),
                )

        raw = _SafeUnpickler(io.BytesIO(pkl_bytes)).load()
        config = GPTConfig(**raw["config"]) if raw.get("config") else GPTConfig()

        storages: dict[str, np.ndarray] = {}
        state_dict: dict[str, np.ndarray] = {}
        for name, spec in raw["model"].items():
            # skip tied lm_head so we don't duplicate a 50304x768 tensor
            if name == "lm_head.weight" and "transformer.wte.weight" in raw["model"]:
                continue
            storage, offset, size, stride = spec
            if storage.key not in storages:
                buf = zf.read(f"{prefix}data/{storage.key}")
                storages[storage.key] = np.frombuffer(buf, dtype=storage.storage_type)
            arr = storages[storage.key]
            itemsize = storage.storage_type.itemsize
            byte_strides = tuple(s * itemsize for s in stride)
            view = np.lib.stride_tricks.as_strided(
                arr[offset:], shape=size, strides=byte_strides
            )
            tensor = np.array(view, copy=True)
            if storage.is_bfloat16:
                tensor = _decode_bfloat16_to_float32(tensor)
            state_dict[name] = tensor

        storages.clear()
        return config, state_dict


_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _layer_norm(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * (x * x * x))))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class GPT:
    def __init__(self, config: GPTConfig, state_dict: dict[str, np.ndarray]):
        self.config = config
        self.head_dim = config.n_embd // config.n_head
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)

        def pop_f32(key: str) -> np.ndarray:
            return state_dict.pop(key).astype(np.float32, copy=False)

        def pop_f32_t(key: str) -> np.ndarray:
            # transpose once here so matmuls stay contiguous for blas
            return np.ascontiguousarray(pop_f32(key).T)

        # keep wte in fp16 (~77mb) and cast looked-up rows on the fly
        wte_raw = state_dict.pop("transformer.wte.weight")
        self.wte_f16 = np.ascontiguousarray(wte_raw.astype(np.float16, copy=False))
        self.lm_head_w_t = np.ascontiguousarray(
            wte_raw.astype(np.float32, copy=False).T
        )
        del wte_raw

        self.wpe = pop_f32("transformer.wpe.weight")
        self.ln_f_w = pop_f32("transformer.ln_f.weight")
        self.ln_f_b = pop_f32("transformer.ln_f.bias")

        self.blocks: list[dict[str, np.ndarray]] = []
        for i in range(config.n_layer):
            p = f"transformer.h.{i}"
            self.blocks.append(
                {
                    "ln_1_w": pop_f32(f"{p}.ln_1.weight"),
                    "ln_1_b": pop_f32(f"{p}.ln_1.bias"),
                    "c_attn_w_t": pop_f32_t(f"{p}.attn.c_attn.weight"),
                    "c_attn_b": pop_f32(f"{p}.attn.c_attn.bias"),
                    "c_proj_w_t": pop_f32_t(f"{p}.attn.c_proj.weight"),
                    "c_proj_b": pop_f32(f"{p}.attn.c_proj.bias"),
                    "ln_2_w": pop_f32(f"{p}.ln_2.weight"),
                    "ln_2_b": pop_f32(f"{p}.ln_2.bias"),
                    "c_fc_w_t": pop_f32_t(f"{p}.mlp.c_fc.weight"),
                    "c_fc_b": pop_f32(f"{p}.mlp.c_fc.bias"),
                    "c_mlp_proj_w_t": pop_f32_t(f"{p}.mlp.c_proj.weight"),
                    "c_mlp_proj_b": pop_f32(f"{p}.mlp.c_proj.bias"),
                }
            )
        state_dict.clear()
        gc.collect()

    def forward_step(
        self,
        token_ids: Sequence[int],
        start_pos: int = 0,
        kv_cache: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        idx = np.asarray(token_ids, dtype=np.int64)
        seq_len = idx.shape[0]
        pos = np.arange(start_pos, start_pos + seq_len, dtype=np.int64)
        x = self.wte_f16[idx].astype(np.float32) + self.wpe[pos]

        next_cache: list[tuple[np.ndarray, np.ndarray]] = []
        for i, blk in enumerate(self.blocks):
            h = _layer_norm(x, blk["ln_1_w"], blk["ln_1_b"])
            qkv = h @ blk["c_attn_w_t"] + blk["c_attn_b"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(seq_len, self.config.n_head, self.head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, self.config.n_head, self.head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, self.config.n_head, self.head_dim).transpose(1, 0, 2)

            if kv_cache is not None:
                prev_k, prev_v = kv_cache[i]
                k = np.concatenate((prev_k, k), axis=1)
                v = np.concatenate((prev_v, v), axis=1)
            next_cache.append((k, v))

            att = (q @ k.transpose(0, 2, 1)) * self.attn_scale
            # prefill needs causal masking; single token steps just attend to cache
            if seq_len > 1:
                total_len = k.shape[1]
                mask = np.triu(
                    np.ones((seq_len, total_len), dtype=bool),
                    k=total_len - seq_len + 1,
                )
                att = np.where(mask[None, :, :], -np.inf, att)
            att = _softmax(att, axis=-1)
            y = (att @ v).transpose(1, 0, 2).reshape(seq_len, self.config.n_embd)
            x = x + (y @ blk["c_proj_w_t"] + blk["c_proj_b"])

            h2 = _layer_norm(x, blk["ln_2_w"], blk["ln_2_b"])
            mlp_h = _gelu_tanh(h2 @ blk["c_fc_w_t"] + blk["c_fc_b"])
            x = x + (mlp_h @ blk["c_mlp_proj_w_t"] + blk["c_mlp_proj_b"])

        # only need logits for the last token
        x_last = _layer_norm(x[-1:], self.ln_f_w, self.ln_f_b)
        logits = (x_last @ self.lm_head_w_t)[0]
        return logits, next_cache


DEVICE = "cpu"
MODEL_PATH = os.getenv("MODEL_PATH", "")
HF_REPO_ID = os.getenv("HF_REPO_ID", "Harsh-Kumar-Shaw/gpt2-124M-3.5BT")
HF_FILENAME = os.getenv("HF_FILENAME", "gpt2-124M-3.5BT.pt")
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "15"))

state: dict[str, Any] = {}
infer_lock = threading.Lock()
rate_lock = threading.Lock()
ip_hits: dict[str, deque[float]] = defaultdict(deque)
_rng = np.random.default_rng()


def check_rate_limit(request: Request):
    # vercel/proxies pass real client ip first in x-forwarded-for
    forwarded = request.headers.get("x-forwarded-for")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "unknown")
    )
    now = time.monotonic()
    with rate_lock:
        q = ip_hits[client_ip]
        while q and now - q[0] > 60.0:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_MIN:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({RATE_LIMIT_PER_MIN} requests/minute).",
            )
        q.append(now)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ckpt_path = MODEL_PATH or hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
    config, state_dict = load_pt_checkpoint(ckpt_path)
    state["model"] = GPT(config, state_dict)
    state["enc"] = tiktoken.get_encoding("gpt2")
    yield
    state.clear()


app = FastAPI(
    title="Custom GPT-2 124M SFT API",
    description=(
        "Public keyless inference API with SSE streaming "
        "for a custom-trained 124M GPT-2 SFT model."
    ),
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class ChatTurn(BaseModel):
    user: str = Field(..., min_length=1, max_length=2000)
    assistant: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)
    max_new_tokens: int = Field(160, ge=1, le=300)
    temperature: float = Field(0.65, ge=0.0, le=2.0)
    top_k: int = Field(40, ge=0, le=200)
    top_p: float = Field(0.90, gt=0.0, le=1.0)
    repetition_penalty: float = Field(1.15, ge=1.0, le=2.0)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(120, ge=1, le=300)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_k: int = Field(40, ge=0, le=200)
    top_p: float = Field(0.90, gt=0.0, le=1.0)
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0)


STOP_MARKER = "### User:"


def _require_model() -> tuple[GPT, tiktoken.Encoding]:
    model: GPT | None = state.get("model")
    enc: tiktoken.Encoding | None = state.get("enc")
    if model is None or enc is None:
        raise HTTPException(status_code=503, detail="Model is still loading")
    return model, enc


def _holdback_len(text: str) -> int:
    # buffer partial "### user:" suffix so we don't leak stop markers mid-stream
    max_check = min(len(text), len(STOP_MARKER) - 1)
    for size in range(max_check, 0, -1):
        if STOP_MARKER.startswith(text[-size:]):
            return size
    return 0


def build_chat_tokens(
    history: list[ChatTurn],
    message: str,
    enc: tiktoken.Encoding,
    block_size: int,
    max_new_tokens: int,
) -> list[int]:
    eot_id = enc._special_tokens["<|endoftext|>"]
    # encode_ordinary so user input can't spoof special tokens like <|endoftext|>
    user_prefix = enc.encode_ordinary("### User:\n")
    assist_prefix = enc.encode_ordinary("\n\n### Assistant:\n")
    turn_sep = enc.encode_ordinary("\n\n")

    max_prompt_budget = max(64, block_size - min(max_new_tokens, block_size // 2))
    cur_user_toks = enc.encode_ordinary(message.strip())
    max_cur_len = max(16, max_prompt_budget - len(user_prefix) - len(assist_prefix))
    cur_user_toks = cur_user_toks[:max_cur_len]

    # fill context backwards from newest turn until budget runs out
    kept_turns: list[list[int]] = []
    used = len(user_prefix) + len(cur_user_toks) + len(assist_prefix)
    for turn in reversed(history):
        turn_toks = (
            user_prefix
            + enc.encode_ordinary(turn.user.strip())
            + assist_prefix
            + enc.encode_ordinary(turn.assistant.strip())
            + [eot_id]
            + turn_sep
        )
        if used + len(turn_toks) > max_prompt_budget:
            break
        kept_turns.append(turn_toks)
        used += len(turn_toks)

    kept_turns.reverse()
    tokens: list[int] = []
    for t in kept_turns:
        tokens.extend(t)
    tokens.extend(user_prefix + cur_user_toks + assist_prefix)
    return tokens


def _sample_next_token(
    logits: np.ndarray,
    generated_ids: list[int],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> int:
    logits = logits.astype(np.float32, copy=True)
    # mask out 50257..50303 padding slots from the checkpoint
    logits[50257:] = -np.inf

    if repetition_penalty != 1.0 and generated_ids:
        for tid in set(generated_ids[-64:]):
            if logits[tid] > 0:
                logits[tid] /= repetition_penalty
            else:
                logits[tid] *= repetition_penalty

    if temperature == 0.0:
        return int(np.argmax(logits))

    logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.shape[-1])
        kth = np.partition(logits, -k)[-k]
        logits[logits < kth] = -np.inf
    if 0.0 < top_p < 1.0:
        order = np.argsort(-logits, kind="mergesort")
        sorted_logits = logits[order]
        cum_probs = np.cumsum(_softmax(sorted_logits, axis=-1))
        remove = cum_probs > top_p
        # shift by 1 so we always keep at least the top token
        remove[1:] = remove[:-1].copy()
        remove[0] = False
        logits[order[remove]] = -np.inf

    # renorm in fp64 so numpy.choice doesn't complain about float32 rounding
    probs = _softmax(logits, axis=-1).astype(np.float64)
    probs /= probs.sum()
    return int(_rng.choice(len(probs), p=probs))


def _iter_generated_tokens(
    model: GPT,
    enc: tiktoken.Encoding,
    prompt_tokens: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generated_ids: list[int],
):
    if not prompt_tokens:
        return

    eot_id = enc._special_tokens["<|endoftext|>"]
    allowed_new = max(
        0, min(max_new_tokens, model.config.block_size - len(prompt_tokens))
    )
    if allowed_new == 0:
        return

    # one inference at a time per worker so cpu threads don't fight
    with infer_lock:
        logits, kv_cache = model.forward_step(prompt_tokens, start_pos=0)
        cur_pos = len(prompt_tokens)
        for step in range(allowed_new):
            tok_id = _sample_next_token(
                logits,
                generated_ids,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
            )
            if tok_id == eot_id:
                break

            generated_ids.append(tok_id)
            yield tok_id

            if step + 1 < allowed_new and cur_pos < model.config.block_size:
                logits, kv_cache = model.forward_step(
                    [tok_id], start_pos=cur_pos, kv_cache=kv_cache
                )
                cur_pos += 1


def sample_tokens(
    model: GPT,
    enc: tiktoken.Encoding,
    prompt_tokens: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    stop_on_user_tag: bool = False,
) -> tuple[str, int]:
    generated_ids: list[int] = []
    for _tok_id in _iter_generated_tokens(
        model,
        enc,
        prompt_tokens,
        max_new_tokens,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        generated_ids,
    ):
        if (
            stop_on_user_tag
            and len(generated_ids) % 4 == 0
            and STOP_MARKER in enc.decode(generated_ids)
        ):
            break

    text = enc.decode(generated_ids)
    if stop_on_user_tag and STOP_MARKER in text:
        text = text.split(STOP_MARKER)[0]
    return text.strip(), len(generated_ids)


def stream_chat_events(
    model: GPT, enc: tiktoken.Encoding, prompt_tokens: list[int], req: ChatRequest
):
    # incremental decoder avoids splitting multi-byte utf-8 chars across bpe tokens
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    generated_ids: list[int] = []
    pending = ""

    for tok_id in _iter_generated_tokens(
        model,
        enc,
        prompt_tokens,
        req.max_new_tokens,
        req.temperature,
        req.top_k,
        req.top_p,
        req.repetition_penalty,
        generated_ids,
    ):
        chunk = decoder.decode(enc.decode_bytes([tok_id]))
        if not chunk:
            continue

        pending += chunk
        if STOP_MARKER in pending:
            before = pending.split(STOP_MARKER, 1)[0]
            if before:
                yield f"data: {json.dumps({'token': before})}\n\n"
            pending = ""
            break

        hold = _holdback_len(pending)
        emit = pending[:-hold] if hold > 0 else pending
        pending = pending[-hold:] if hold > 0 else ""
        if emit:
            yield f"data: {json.dumps({'token': emit})}\n\n"

    tail = decoder.decode(b"", final=True)
    if tail:
        pending += tail
    if pending and STOP_MARKER not in pending:
        yield f"data: {json.dumps({'token': pending})}\n\n"

    done_payload = json.dumps({"done": True, "tokens_generated": len(generated_ids)})
    yield f"data: {done_payload}\n\n"


@app.get("/")
def root():
    return {
        "model": "GPT-2 124M (Custom Pretrained + SFT)",
        "auth_required": False,
        "endpoints": {
            "chat": "POST /chat",
            "chat_stream": "POST /chat/stream",
            "generate": "POST /generate",
            "docs": "GET /docs",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "model_loaded": "model" in state}


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    check_rate_limit(request)
    model, enc = _require_model()

    prompt_tokens = build_chat_tokens(
        req.history, req.message, enc, model.config.block_size, req.max_new_tokens
    )
    reply, n_toks = sample_tokens(
        model=model,
        enc=enc,
        prompt_tokens=prompt_tokens,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        stop_on_user_tag=True,
    )
    return {"reply": reply, "tokens_generated": n_toks}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, request: Request):
    check_rate_limit(request)
    model, enc = _require_model()

    prompt_tokens = build_chat_tokens(
        req.history, req.message, enc, model.config.block_size, req.max_new_tokens
    )
    return StreamingResponse(
        stream_chat_events(model, enc, prompt_tokens, req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/generate")
def generate(req: GenerateRequest, request: Request):
    check_rate_limit(request)
    model, enc = _require_model()

    # leave at least 16 tokens for generation output
    prompt_tokens = enc.encode_ordinary(req.prompt)[-(model.config.block_size - 16):]
    completion, n_toks = sample_tokens(
        model=model,
        enc=enc,
        prompt_tokens=prompt_tokens,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        stop_on_user_tag=False,
    )
    return {"completion": completion, "tokens_generated": n_toks}
