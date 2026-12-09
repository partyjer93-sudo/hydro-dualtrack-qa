# -*- coding: utf-8 -*-
"""Milestone 4a: Cache offline embeddings for all graph nodes & build SYNONYM_OF edges."""
from __future__ import annotations

import concurrent.futures as cf
import json
import pathlib
import random
import sqlite3
import sys
import threading
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eemv_graph.domain_config import has_antonym_conflict
from eemv_graph.llm_cache import CachedLLMClient

SNAP_DIR = pathlib.Path(__file__).resolve().parent / "snapshot"
EMB_CACHE_DB = pathlib.Path(__file__).resolve().parent / "cache" / "emb_cache.sqlite"
EMB_MODEL = "qwen3.7-text-embedding"
SYNONYM_THRESHOLD = 0.90


def _get_cached_embeddings(texts: list[str], client: CachedLLMClient, model: str = EMB_MODEL) -> dict[str, np.ndarray]:
    EMB_CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(EMB_CACHE_DB), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("CREATE TABLE IF NOT EXISTS emb_cache (text_key TEXT PRIMARY KEY, model TEXT, vec BLOB)")
    conn.commit()
    db_lock = threading.Lock()

    unique_texts = list(dict.fromkeys(texts))
    result: dict[str, np.ndarray] = {}
    missing: list[str] = []

    for t in unique_texts:
        row = conn.execute("SELECT vec FROM emb_cache WHERE text_key = ? AND model = ?", (t, model)).fetchone()
        if row is not None:
            result[t] = np.frombuffer(row[0], dtype=np.float32)
        else:
            missing.append(t)

    print(f"Unique node texts: {len(unique_texts)}, cached: {len(result)}, to embed: {len(missing)}", flush=True)
    if missing:
        t0 = time.time()
        batch_size = 20  # DashScope max batch size is 20
        batches = [missing[i : i + batch_size] for i in range(0, len(missing), batch_size)]
        done_cnt = 0

        def _embed_batch(batch: list[str]) -> list[tuple[str, np.ndarray]]:
            clean_batch = [t[:6000] if t.strip() else "空" for t in batch]
            last_err = None
            for attempt in range(4):
                try:
                    resp = client.client.embeddings.create(model=model, input=clean_batch)
                    ordered = sorted(resp.data, key=lambda d: d.index)
                    return [(orig, np.asarray(d.embedding, dtype=np.float32)) for orig, d in zip(batch, ordered)]
                except Exception as e:
                    last_err = e
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"Embedding batch failed: {last_err}")

        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_embed_batch, b) for b in batches]
            for fut in cf.as_completed(futs):
                pairs = fut.result()
                with db_lock:
                    for txt, arr in pairs:
                        result[txt] = arr
                        conn.execute(
                            "INSERT OR REPLACE INTO emb_cache (text_key, model, vec) VALUES (?, ?, ?)",
                            (txt, model, arr.tobytes()),
                        )
                    conn.commit()
                    done_cnt += len(pairs)
                    if done_cnt % 1000 < batch_size or done_cnt == len(missing):
                        print(f"  embedded {done_cnt}/{len(missing)} in {time.time()-t0:.1f}s", flush=True)
    conn.close()
    return result


def main() -> None:
    nodes = [json.loads(ln) for ln in (SNAP_DIR / "nodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_edges = [
        json.loads(ln)
        for ln in (SNAP_DIR / "edges.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    edges = [e for e in base_edges if e.get("edge_type") != "SYNONYM_OF"]

    client = CachedLLMClient()
    texts = [str(n.get("text") or "空") for n in nodes]
    text_to_vec = _get_cached_embeddings(texts, client, model=EMB_MODEL)

    dim = len(next(iter(text_to_vec.values())))
    mat = np.zeros((len(nodes), dim), dtype=np.float32)
    node_id_to_idx: dict[str, int] = {}
    for idx, n in enumerate(nodes):
        node_id_to_idx[n["node_id"]] = idx
        mat[idx] = text_to_vec[str(n.get("text") or "空")]

    np.savez_compressed(SNAP_DIR / "embeddings_cache.npz", embeddings=mat, model=np.array([EMB_MODEL]))
    (SNAP_DIR / "node_id_to_idx.json").write_text(
        json.dumps(node_id_to_idx, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Compute Metric <-> Metric cosine similarities
    metric_nodes = [(idx, n) for idx, n in enumerate(nodes) if n["node_type"] == "Metric"]
    m_idxs = [idx for idx, _ in metric_nodes]
    m_mat = mat[m_idxs].astype(np.float64)
    norms = np.linalg.norm(m_mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    m_norm = m_mat / norms
    sim_matrix = m_norm @ m_norm.T

    syn_pairs: list[dict[str, Any]] = []
    n_m = len(metric_nodes)
    for i in range(n_m):
        _, ni = metric_nodes[i]
        ti = ni["text"].strip()
        for j in range(i + 1, n_m):
            sim = float(sim_matrix[i, j])
            if sim < SYNONYM_THRESHOLD:
                continue
            _, nj = metric_nodes[j]
            tj = nj["text"].strip()
            if ti == tj:
                continue
            if has_antonym_conflict(ti, tj):
                continue
            w = round(sim, 4)
            edges.append({"src": ni["node_id"], "dst": nj["node_id"], "edge_type": "SYNONYM_OF", "weight": w})
            edges.append({"src": nj["node_id"], "dst": ni["node_id"], "edge_type": "SYNONYM_OF", "weight": w})
            syn_pairs.append({"metric_a": ti, "metric_b": tj, "sim": w, "id_a": ni["node_id"], "id_b": nj["node_id"]})

    with (SNAP_DIR / "edges.jsonl").open("w", encoding="utf-8") as fe:
        for e in edges:
            fe.write(json.dumps(e, ensure_ascii=False) + "\n")

    syn_pairs.sort(key=lambda x: -x["sim"])
    (SNAP_DIR / "synonym_pairs_all.json").write_text(
        json.dumps(syn_pairs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    top15 = syn_pairs[:15]
    rest = syn_pairs[15:]
    rng = random.Random(42)
    rand15 = rng.sample(rest, min(15, len(rest))) if rest else []
    sample30 = top15 + rand15
    (SNAP_DIR / "synonym_sample_30.json").write_text(
        json.dumps(sample30, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Embeddings saved: shape={mat.shape}, SYNONYM_OF pairs={len(syn_pairs)} ({len(syn_pairs)*2} directed edges)")


if __name__ == "__main__":
    main()
