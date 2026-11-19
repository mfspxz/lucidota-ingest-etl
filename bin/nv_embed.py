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
HTTP 422 (provider content-safety screening) is NOT a failure: the batch is
bisected recursively until the offending text(s) are isolated; singles that
422 are recorded to <out>.rejected.jsonl and skipped, and the rest embed.
Rejected chunk_ids are never resubmitted on resume. The loader marks
rejected chunks `skipped` with the 422 reason so the queue invariant
(blocked + embedded + skipped == eligible) still reconciles.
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


class ContentRejected(Exception):
    """HTTP 422: the provider's content-safety screening rejected the input."""


def call_with_retries(url, payload):
    """POST with exponential backoff. Returns parsed JSON. Raises on exhaustion."""
    trail = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            req = authed_request(url, payload)
            with urllib.request.urlopen(req, timeout=300) as resp:
                return read_json_response(resp), trail
        except urllib.error.HTTPError as e:
            body = e.read(4096).decode("utf-8", "replace")[:400]
            trail.append(f"attempt={attempt} http={e.code} body={body}")
            print(f"[nv_embed] attempt {attempt}: HTTP {e.code}", file=sys.stderr)
            if e.code == 422:
                # Content safety screening: deterministic per input, never
                # retried. The caller isolates the offending text(s).
                raise ContentRejected(body)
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
        payload = {"model": cand, "input": ["probe"], "encoding_format": "float",
                   "input_type": "query"}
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
    # 2026-10-29: nemotron-3.5 asymmetric embed models REQUIRE input_type
    # (HTTP 400 without it). Archive chunks are documents -> "passage";
    # retrieval-time queries use "query". Passed as optional 6th arg.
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

    input_type = sys.argv[6] if len(sys.argv) > 6 else "passage"
    request_params = {"model": model, "encoding_format": "float",
                      "input_type": input_type}
    # Split into batches, then embed batches with a small worker pool.
    # (Measured 2026-10-11: batch=24 @ ~8 texts/s single-thread; large
    # batches collapse super-linearly, e.g. 48 -> 1.3 texts/s.)
    splits = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]

    def embed_texts(batch):
        """Embed one batch. On HTTP 422, bisect recursively until the
        offending text(s) are isolated; singles that 422 are rejected
        (recorded, not embedded) and the rest of the batch still embeds.
        Returns (lines, rejects, retries)."""
        texts = [b["text"] if b["text"].strip() else " " for b in batch]
        payload = dict(request_params, input=texts)
        try:
            resp, trail = call_with_retries(f"{BASE}/v1/embeddings", payload)
        except ContentRejected as e:
            if len(batch) == 1:
                return [], [{"chunk_id": batch[0]["chunk_id"],
                             "reason": f"HTTP 422 content safety screening: {e}",
                             "model": model}], 0
            mid = len(batch) // 2
            l1, r1, t1 = embed_texts(batch[:mid])
            l2, r2, t2 = embed_texts(batch[mid:])
            return l1 + l2, r1 + r2, t1 + t2
        data = sorted(resp.get("data", []), key=lambda d: d["index"])
        if len(data) != len(batch):
            raise RuntimeError(
                f"batch returned {len(data)} embeddings for {len(batch)} inputs"
            )
        returned_model = resp.get("model", model)
        lines = []
        for b, d in zip(batch, data):
            lines.append(json.dumps({"chunk_id": b["chunk_id"],
                                     "embedding": d["embedding"],
                                     "model": returned_model,
                                     "model_version": returned_model}))
        time.sleep(PACE_SECONDS)
        return lines, [], len(trail)

    def embed_one(args):
        bi, batch = args
        lines, rejects, retries = embed_texts(batch)
        return bi, lines, retries, rejects

    out_by_batch = {}
    total_retries = 0
    total_rejects = 0
    # Progressive checkpointing: append each completed batch to the output
    # file immediately, so a killed process loses at most one batch.
    # (Order doesn't matter: the Rust stage joins by chunk_id.)
    tmp = out_path + ".tmp"
    rejects_path = out_path + ".rejected.jsonl"
    # Resume: if a partial .tmp exists, skip already-done chunk_ids.
    done_ids = set()
    if os.path.exists(tmp):
        with open(tmp) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done_ids.add(json.loads(line)["chunk_id"])
                    except Exception:
                        pass
        print(f"[nv_embed] resuming: {len(done_ids)} chunks already done", file=sys.stderr, flush=True)
    # Resume: already-rejected chunk_ids are never resubmitted.
    if os.path.exists(rejects_path):
        with open(rejects_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done_ids.add(json.loads(line)["chunk_id"])
                    except Exception:
                        pass
    # Filter splits to only those with unfinished chunks.
    pending = []
    for bi, batch in enumerate(splits):
        remaining = [b for b in batch if b["chunk_id"] not in done_ids]
        if remaining:
            pending.append((bi, remaining))
    print(f"[nv_embed] {len(pending)}/{len(splits)} batches pending", file=sys.stderr, flush=True)
    with open(tmp, "a") as out_f, open(rejects_path, "a") as rej_f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            completed = 0
            for bi, lines, retries, rejects in ex.map(embed_one, pending):
                for line in lines:
                    out_f.write(line + "\n")
                out_f.flush()
                for r in rejects:
                    rej_f.write(json.dumps(r) + "\n")
                rej_f.flush()
                total_retries += retries
                total_rejects += len(rejects)
                completed += 1
                if completed % 50 == 0:
                    print(f"[nv_embed] {completed}/{len(pending)} batches rejects={total_rejects}", file=sys.stderr, flush=True)
    # All done: atomic rename to final path.
    os.replace(tmp, out_path)
    # Count final lines for the model info.
    out_lines = []
    with open(out_path) as f:
        for line in f:
            if line.strip():
                out_lines.append(line.strip())
    batches = len(splits)
    dims = len(json.loads(out_lines[0])["embedding"]) if out_lines else 0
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
                "rejected": total_rejects,
                "request_params": request_params,
            },
            f,
            indent=2,
        )
    print(
        f"[nv_embed] done: texts={len(items)} batches={batches} dims={dims} retries={total_retries} rejects={total_rejects}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
