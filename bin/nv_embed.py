#!/usr/bin/env python3
"""Batch-embed chunk texts via NVIDIA NIM (OpenAI-compatible /v1/embeddings).

Usage: nv_embed.py <in.jsonl> <out.jsonl> <model.json> <model|auto> [batch_size]

- in.jsonl lines:  {"chunk_id": ..., "text": ...}
- out.jsonl lines: {"chunk_id": ..., "embedding": [...], "model": ..., "model_version": ...}
- model.json:      {"model": ..., "model_version": ..., "dims": ..., "texts": N,
                    "batches": M, "batch_size": B, "pace_seconds": S,
                    "retries": R, "request_params": {...}}

Auth: dynamic credential surrogate for `custom.nvidia-nim`, attached only to
integrate.api.nvidia.com. The raw key is never printed, logged, or persisted.

Fail-closed: any batch that exhausts retries exits nonzero with the retry
trail on stderr; no partial out.jsonl is left behind (written atomically).
"""

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/opt/hatch/skills/skill-creator/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

HOST = "integrate.api.nvidia.com"
BASE = f"https://{HOST}"
CRED = "custom.nvidia-nim"
PACE_SECONDS = 1.0
MAX_ATTEMPTS = 6


def authed_request(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method="POST" if payload is not None else "GET",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    add_surrogate_to_request(req, CRED, allowed_hosts=[HOST])
    return req


def call_with_retries(url, payload):
    """POST with exponential backoff. Returns parsed JSON. Raises on exhaustion."""
    trail = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            req = authed_request(url, payload)
            with urllib.request.urlopen(req, timeout=120) as resp:
                return read_json_response(resp), trail
        except urllib.error.HTTPError as e:
            body = e.read(4096).decode("utf-8", "replace")[:400]
            trail.append(f"attempt={attempt} http={e.code} body={body}")
            print(f"[nv_embed] attempt {attempt}: HTTP {e.code}", file=sys.stderr)
            if e.code in (401, 429, 500, 502, 503, 504) and attempt < MAX_ATTEMPTS:
                time.sleep(min(2 ** attempt, 60))
                continue
            raise RuntimeError(f"HTTP {e.code} after {attempt} attempts: {body}")
        except Exception as e:  # noqa: BLE001 - network flakiness, retry
            trail.append(f"attempt={attempt} err={type(e).__name__}:{e}")
            print(f"[nv_embed] attempt {attempt}: {type(e).__name__}: {e}", file=sys.stderr)
            if attempt < MAX_ATTEMPTS:
                time.sleep(min(2 ** attempt, 60))
                continue
            raise RuntimeError(f"failed after {attempt} attempts: {e}")
    raise RuntimeError("unreachable")


def pick_model():
    """Probe embedding candidates with a real /v1/embeddings call; the model
    list alone does not prove an account can serve a function (404s observed)."""
    req = authed_request(f"{BASE}/v1/models")
    with urllib.request.urlopen(req, timeout=60) as resp:
        models = read_json_response(resp)
    ids = sorted(
        m.get("id", "")
        for m in models.get("data", [])
        if "embed" in m.get("id", "").lower()
    )
    prefer = [i for i in ids if "nemotron-3-embed" in i] + [i for i in ids if "nemotron-3-embed" not in i]
    for cand in prefer:
        payload = {"model": cand, "input": ["probe"], "encoding_format": "float"}
        try:
            resp, _ = call_with_retries(f"{BASE}/v1/embeddings", payload)
            dims = len(resp["data"][0]["embedding"])
            print(f"[nv_embed] auto-picked servable model: {cand} dims={dims}", file=sys.stderr)
            return cand
        except Exception as e:  # noqa: BLE001 - try next candidate
            print(f"[nv_embed] candidate {cand} not servable: {e}", file=sys.stderr)
    raise RuntimeError("no servable embedding model found")


def main():
    in_path, out_path, model_path = sys.argv[1], sys.argv[2], sys.argv[3]
    model_arg = sys.argv[4] if len(sys.argv) > 4 else "auto"
    batch_size = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    # Measured 2026-10-11 on real chunks (nvidia/nemotron-3-embed-1b, batch=24):
    # 1w=4.1/s, 2w=5.6/s, 4w=10.1/s, 6w=16.1/s, 8w=10.9/s. 6 is the sweet spot.
    workers = int(os.environ.get("NV_EMBED_WORKERS", "6"))

    model = pick_model() if model_arg == "auto" else model_arg
    print(f"[nv_embed] model={model} batch_size={batch_size}", file=sys.stderr)

    items = []
    with open(in_path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    request_params = {"model": model, "encoding_format": "float"}
    # Split into batches, then embed batches with a small worker pool.
    # (Measured 2026-10-11: batch=24 @ ~8 texts/s single-thread; large
    # batches collapse super-linearly, e.g. 48 -> 1.3 texts/s.)
    splits = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]

    def embed_one(args):
        bi, batch = args
        texts = [b["text"] if b["text"].strip() else " " for b in batch]
        payload = dict(request_params, input=texts)
        resp, trail = call_with_retries(f"{BASE}/v1/embeddings", payload)
        data = sorted(resp.get("data", []), key=lambda d: d["index"])
        if len(data) != len(batch):
            raise RuntimeError(
                f"batch {bi} returned {len(data)} embeddings for {len(batch)} inputs"
            )
        returned_model = resp.get("model", model)
        lines = []
        for b, d in zip(batch, data):
            lines.append(
                json.dumps(
                    {
                        "chunk_id": b["chunk_id"],
                        "embedding": d["embedding"],
                        "model": returned_model,
                        "model_version": returned_model,
                    }
                )
            )
        time.sleep(PACE_SECONDS)
        return bi, lines, len(trail)

    out_by_batch = {}
    total_retries = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for bi, lines, retries in ex.map(embed_one, enumerate(splits)):
            out_by_batch[bi] = lines
            total_retries += retries
            if (bi + 1) % 50 == 0:
                print(f"[nv_embed] {bi + 1}/{len(splits)} batches", file=sys.stderr, flush=True)
    out_lines = []
    for bi in range(len(splits)):
        out_lines.extend(out_by_batch[bi])
    batches = len(splits)

    dims = len(json.loads(out_lines[0])["embedding"]) if out_lines else 0
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(out_lines) + ("\n" if out_lines else ""))
    os.replace(tmp, out_path)
    with open(model_path, "w") as f:
        json.dump(
            {
                "model": model,
                "model_version": model,
                "dims": dims,
                "texts": len(items),
                "batches": batches,
                "batch_size": batch_size,
                "pace_seconds": PACE_SECONDS,
                "retries": total_retries,
                "request_params": request_params,
            },
            f,
            indent=2,
        )
    print(
        f"[nv_embed] done: texts={len(items)} batches={batches} dims={dims} retries={total_retries}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
