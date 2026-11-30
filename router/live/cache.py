"""The S6 response cache (S6 spec §8): one write-once JSON file per request key.

The key is the SHA-256 of the canonical JSON of the request's identity, `run_index` included, so run
2 is never a cache hit of run 1. A key that is present is never requested again. Entries hold the
request body (no headers), the provider's response JSON, and the call's metadata.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from router.settings import REPO_ROOT

CACHE_DIR = REPO_ROOT / "data" / "live" / "cache"
KEY_FIELDS = ("provider", "model_id", "api_version", "endpoint", "messages", "max_tokens",
              "temperature", "reasoning", "prompt_template_version", "task_id", "run_index")


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def cache_key(ident: dict) -> str:
    missing = [f for f in KEY_FIELDS if f not in ident]
    extra = [f for f in ident if f not in KEY_FIELDS]
    if missing or extra:
        raise ValueError(f"key fields: missing {missing}, unexpected {extra}")
    return hashlib.sha256(canonical(ident)).hexdigest()


class Cache:
    def __init__(self, root: Path = CACHE_DIR):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def get(self, key: str) -> dict | None:
        p = self.path(key)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, key: str, entry: dict) -> Path:
        p = self.path(key)
        if p.exists():
            raise FileExistsError(f"cache entry {key} exists; entries are written once")
        if entry.get("key") != key or cache_key(entry["ident"]) != key:
            raise ValueError("entry key does not match its identity")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(json.dumps(entry, sort_keys=True, indent=1, ensure_ascii=False).encode()
                        + b"\n")
        tmp.rename(p)
        return p

    def sha256(self, key: str) -> str:
        return hashlib.sha256(self.path(key).read_bytes()).hexdigest()

    def entries(self):
        for p in sorted(self.root.glob("*/*.json")):
            yield json.loads(p.read_text(encoding="utf-8"))
