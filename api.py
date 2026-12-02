import codecs
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import os
import threading
import time
from typing import List

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F


# -----------------------------------------------------------------------------
# 1. Model Architecture (exact match to sft_gpt2.py)

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        return self.lm_head(self.transformer.ln_f(x))


# -----------------------------------------------------------------------------
# 2. Startup Weight Loader & Public Rate Limiter

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
MODEL_PATH = os.getenv("MODEL_PATH", "")
HF_REPO_ID = os.getenv("HF_REPO_ID", "Harsh-Kumar-Shaw/gpt2-124M-3.5BT")
HF_FILENAME = os.getenv("HF_FILENAME", "gpt2-124M-3.5BT.pt")
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "15"))

if DEVICE == "cpu":
    torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "2")))

state = {}
infer_lock = threading.Lock()
rate_lock = threading.Lock()
ip_hits: dict[str, deque[float]] = defaultdict(deque)


def check_rate_limit(request: Request):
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
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = GPTConfig(**ckpt["config"]) if ckpt.get("config") else GPTConfig()

    model = GPT(config)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device=DEVICE, dtype=DTYPE).eval()

    state["model"] = model
    state["enc"] = tiktoken.get_encoding("gpt2")
    yield
    state.clear()


app = FastAPI(
    title="Custom GPT-2 124M SFT API",
    description="Public keyless inference API with SSE streaming for a custom-trained 124M GPT-2 SFT model.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------------
# 3. Request Schemas & Generation Helpers

class ChatTurn(BaseModel):
    user: str = Field(..., min_length=1, max_length=2000)
    assistant: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatTurn] = Field(default_factory=list, max_length=10)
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


def _holdback_len(text: str) -> int:
    max_check = min(len(text), len(STOP_MARKER) - 1)
    for size in range(max_check, 0, -1):
        if STOP_MARKER.startswith(text[-size:]):
            return size
    return 0


def build_chat_tokens(history: List[ChatTurn], message: str, enc, block_size: int, max_new_tokens: int):
    eot_id = enc._special_tokens["<|endoftext|>"]
    user_prefix = enc.encode_ordinary("### User:\n")
    assist_prefix = enc.encode_ordinary("\n\n### Assistant:\n")
    turn_sep = enc.encode_ordinary("\n\n")

    max_prompt_budget = max(64, block_size - min(max_new_tokens, block_size // 2))
    cur_user_toks = enc.encode_ordinary(message.strip())
    max_cur_len = max(16, max_prompt_budget - len(user_prefix) - len(assist_prefix))
    cur_user_toks = cur_user_toks[:max_cur_len]

    kept_turns = []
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
    tokens = []
    for t in kept_turns:
        tokens.extend(t)
    tokens.extend(user_prefix + cur_user_toks + assist_prefix)
    return tokens


def _sample_next_token(
    logits: torch.Tensor,
    generated_ids: list[int],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> torch.Tensor:
    logits = logits[:, -1, :].float()
    logits[:, 50257:] = float("-inf")  # mask padded vocab IDs

    if repetition_penalty != 1.0 and generated_ids:
        for tid in set(generated_ids[-64:]):
            if logits[0, tid] > 0:
                logits[0, tid] /= repetition_penalty
            else:
                logits[0, tid] *= repetition_penalty

    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float("-inf")
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        mask = remove.scatter(1, sorted_indices, remove)
        logits[mask] = float("-inf")

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def sample_tokens(
    model: GPT,
    enc,
    prompt_tokens: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    stop_on_user_tag: bool = False,
):
    eot_id = enc._special_tokens["<|endoftext|>"]
    x = torch.tensor(prompt_tokens, dtype=torch.long, device=DEVICE).unsqueeze(0)
    generated_ids: list[int] = []
    allowed_new = min(max_new_tokens, model.config.block_size - x.size(1))

    with infer_lock, torch.no_grad():
        for _ in range(max(0, allowed_new)):
            logits = model(x)
            next_tok = _sample_next_token(
                logits, generated_ids, temperature, top_k, top_p, repetition_penalty
            )
            tok_id = next_tok.item()
            if tok_id == eot_id:
                break

            generated_ids.append(tok_id)
            x = torch.cat((x, next_tok), dim=1)

            if stop_on_user_tag and len(generated_ids) % 4 == 0:
                if STOP_MARKER in enc.decode(generated_ids):
                    break

    text = enc.decode(generated_ids)
    if stop_on_user_tag and STOP_MARKER in text:
        text = text.split(STOP_MARKER)[0]
    return text.strip(), len(generated_ids)


def stream_chat_events(model: GPT, enc, prompt_tokens: list[int], req: ChatRequest):
    eot_id = enc._special_tokens["<|endoftext|>"]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    x = torch.tensor(prompt_tokens, dtype=torch.long, device=DEVICE).unsqueeze(0)
    generated_ids: list[int] = []
    pending = ""
    allowed_new = min(req.max_new_tokens, model.config.block_size - x.size(1))

    with infer_lock, torch.no_grad():
        for _ in range(max(0, allowed_new)):
            logits = model(x)
            next_tok = _sample_next_token(
                logits,
                generated_ids,
                req.temperature,
                req.top_k,
                req.top_p,
                req.repetition_penalty,
            )
            tok_id = next_tok.item()
            if tok_id == eot_id:
                break

            generated_ids.append(tok_id)
            x = torch.cat((x, next_tok), dim=1)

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

    yield f"data: {json.dumps({'done': True, 'tokens_generated': len(generated_ids)})}\n\n"


# -----------------------------------------------------------------------------
# 4. Endpoints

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
    model = state.get("model")
    enc = state.get("enc")
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading")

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
    model = state.get("model")
    enc = state.get("enc")
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading")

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
    model = state.get("model")
    enc = state.get("enc")
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading")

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