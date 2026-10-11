#!/usr/bin/env python3
"""Merge embeddings via offset index (memory-efficient).

Builds chunk_id -> file offset index (small), then streams chunks,
seeking to read each embedding on demand. Uses ~10MB RAM, not 1GB.
"""
import json
import hashlib
import os
import sys
import shutil

def canonical(payload):
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

def main():
    noembed_dir, emb_path, out_dir, model = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)

    print("[merge] building offset index...", flush=True)
    index = {}
    with open(emb_path, "rb") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            # Parse just the chunk_id (fast: find the field).
            # chunk_id is 64 hex chars.
            try:
                d = json.loads(line)
                index[d["chunk_id"]] = off
            except Exception:
                continue
    print(f"[merge] index: {len(index)} entries", flush=True)

    for name in ["files.jsonl", "entities.jsonl", "edges.jsonl"]:
        src = os.path.join(noembed_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, name))

    print("[merge] merging...", flush=True)
    prev = "GENESIS"
    n = 0
    with open(emb_path, "rb") as ef, \
         open(os.path.join(noembed_dir, "chunks.jsonl")) as fin, \
         open(os.path.join(out_dir, "chunks.jsonl"), "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            p = r["payload"]
            cid = p.get("chunk_id", "")
            off = index.get(cid)
            if off is None:
                raise RuntimeError(f"missing embedding for {cid}")
            ef.seek(off)
            emb_line = ef.readline().strip()
            vec = json.loads(emb_line)["embedding"]
            p["embedding"] = vec
            p["embedding_dim"] = len(vec)
            p["embedding_model"] = model
            p["embedding_model_version"] = model
            canon = canonical(p)
            line_hash = hashlib.sha256((prev + "\x00" + canon).encode()).hexdigest()
            fout.write(
                '{"line_hash":"' + line_hash + '","payload":' + canon +
                ',"prev_hash":"' + prev + '","record_id":"' + r["record_id"] +
                '","seq":' + str(r["seq"]) + '}\n'
            )
            prev = line_hash
            n += 1
            if n % 5000 == 0:
                print(f"[merge] {n}", flush=True)
    print(f"[merge] done: {n} chunks", flush=True)

    for name in ["manifest.json", "run-params.json", "run-summary.json"]:
        src = os.path.join(noembed_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, name))
    rp_path = os.path.join(out_dir, "run-params.json")
    if os.path.exists(rp_path):
        with open(rp_path) as f:
            rp = json.load(f)
        rp["embeddings_merged_posthoc"] = True
        rp["embeddings_merge_tool"] = "bin/merge_embeddings.py (offset-index streaming, chain recomputed)"
        rp["embedding_model"] = model
        with open(rp_path, "w") as f:
            json.dump(rp, f, indent=2)

if __name__ == "__main__":
    main()
