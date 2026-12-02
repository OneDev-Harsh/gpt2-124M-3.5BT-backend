import os

# vercel fs is read-only outside /tmp
os.environ.setdefault("HF_HOME", "/tmp/huggingface")
os.environ.setdefault("TIKTOKEN_CACHE_DIR", "/tmp/tiktoken")
# openblas reads this before numpy gets imported in api.py
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.getenv("TORCH_NUM_THREADS", "2"))

from api import app

__all__ = ["app"]
