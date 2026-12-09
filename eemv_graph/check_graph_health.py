# -*- coding: utf-8 -*-
"""Milestone 4b: Go/No-Go graph health gate checks & snapshot freeze manifest."""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eemv_graph.domain_config import has_antonym_conflict

CORPUS_MANIFEST = pathlib.Path(__file__).resolve().parent / "corpus" / "corpus_manifest.json"
SNAP_DIR = pathlib.Path(__file__).resolve().parent / "snapshot"


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    nodes = [json.loads(ln) for ln in (SNAP_DIR / "nodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    edges = [json.loads(ln) for ln in (SNAP_DIR / "edges.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    node_map = {n["node_id"]: n for n in nodes}

    # Gate 1: Corpus scale
    n_basins = manifest["total_projects_or_basins"]
    n_docs = manifest["total_docs"]
    n_units = manifest["total_logical_units"]
    n_passages = manifest["total_passages"]

    # Gate 2: Graph scale
    node_counts = collections.Counter(n["node_type"] for n in nodes)
    edge_counts = collections.Counter(e["edge_type"] for e in edges)

    # Gate 3: Structural integrity (0 dangling edges, 0 incomplete Events)
    dangling = [e for e in edges if e["src"] not in node_map or e["dst"] not in node_map]

    event_has_metric = collections.defaultdict(list)
    event_evidenced_by = collections.defaultdict(list)
    metric_has_value_by_ev = collections.defaultdict(list)
    for e in edges:
        et = e["edge_type"]
        if et == "HAS_METRIC" and node_map[e["src"]]["node_type"] == "Event":
            event_has_metric[e["src"]].append(e["dst"])
        elif et == "EVIDENCED_BY" and node_map[e["src"]]["node_type"] == "Event":
            event_evidenced_by[e["src"]].append(e["dst"])
        elif et == "HAS_VALUE" and e.get("source_event_id"):
            metric_has_value_by_ev[e["source_event_id"]].append(e["dst"])

    events = [n for n in nodes if n["node_type"] == "Event"]
    incomplete_events = []
    for ev in events:
        eid = ev["node_id"]
        if not event_has_metric[eid] or not event_evidenced_by[eid] or not metric_has_value_by_ev[eid]:
            incomplete_events.append(eid)

    # Gate 4: Time interval parse rate
    events_time_ok = sum(1 for ev in events if ev.get("time_start") and ev.get("time_end"))
    events_explicit = [ev for ev in events if not ev.get("time_inferred")]
    events_explicit_ok = sum(1 for ev in events_explicit if ev.get("time_start") and ev.get("time_end"))
    time_rate = events_time_ok / len(events) if events else 0.0
    explicit_time_rate = events_explicit_ok / len(events_explicit) if events_explicit else 0.0

    # Gate 5: Synonym purity on sample 30
    syn_sample = json.loads((SNAP_DIR / "synonym_sample_30.json").read_text(encoding="utf-8"))
    syn_conflicts = [p for p in syn_sample if has_antonym_conflict(p["metric_a"], p["metric_b"])]

    # Gate 6: Embeddings alignment
    npz = np.load(SNAP_DIR / "embeddings_cache.npz")
    emb = npz["embeddings"]
    id2idx = json.loads((SNAP_DIR / "node_id_to_idx.json").read_text(encoding="utf-8"))
    nan_count = int(np.isnan(emb).sum())
    norms = np.linalg.norm(emb, axis=1)
    zero_vec_count = int((norms == 0).sum())
    emb_aligned = (emb.shape[0] == len(nodes) == len(id2idx)) and all(nid in id2idx for nid in node_map)

    checks = {
        "gate_1_corpus": {
            "basins": n_basins,
            "docs": n_docs,
            "units": n_units,
            "passages": n_passages,
            "passed": n_basins >= 2 and n_docs >= 5 and n_units >= 150,
        },
        "gate_2_graph_scale": {
            "total_nodes": len(nodes),
            "node_counts": dict(node_counts),
            "total_edges": len(edges),
            "edge_counts": dict(edge_counts),
            "passed": len(nodes) >= 4000 and len(edges) >= 10000,
        },
        "gate_3_structural_integrity": {
            "dangling_edges": len(dangling),
            "incomplete_events": len(incomplete_events),
            "incomplete_event_ratio": round(len(incomplete_events) / len(events), 6) if events else 0.0,
            "passed": len(dangling) == 0 and len(incomplete_events) == 0,
        },
        "gate_4_time_parse": {
            "events_total": len(events),
            "events_time_ok": events_time_ok,
            "time_parse_rate": round(time_rate, 4),
            "events_explicit_total": len(events_explicit),
            "events_explicit_ok": events_explicit_ok,
            "explicit_time_parse_rate": round(explicit_time_rate, 4),
            "passed": time_rate >= 0.90,
        },
        "gate_5_synonym_purity": {
            "sample_size": len(syn_sample),
            "antonym_conflicts": len(syn_conflicts),
            "passed": len(syn_conflicts) == 0,
        },
        "gate_6_embedding_alignment": {
            "emb_shape": list(emb.shape),
            "nodes_count": len(nodes),
            "id2idx_count": len(id2idx),
            "nan_count": nan_count,
            "zero_vec_count": zero_vec_count,
            "passed": emb_aligned and nan_count == 0 and zero_vec_count == 0,
        },
    }

    all_passed = all(v["passed"] for v in checks.values())
    checks["ALL_GATES_PASSED"] = all_passed
    (SNAP_DIR / "health_report.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")

    # Freeze manifest
    freeze_files = [
        CORPUS_MANIFEST,
        pathlib.Path(__file__).resolve().parent / "corpus" / "units.jsonl",
        pathlib.Path(__file__).resolve().parent / "corpus" / "passages.jsonl",
        SNAP_DIR / "nodes.jsonl",
        SNAP_DIR / "edges.jsonl",
        SNAP_DIR / "embeddings_cache.npz",
        SNAP_DIR / "node_id_to_idx.json",
    ]
    freeze_manifest = {
        "frozen_status": "FROZEN" if all_passed else "FAILED_GATE",
        "all_gates_passed": all_passed,
        "files": {str(p.relative_to(ROOT)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in freeze_files if p.exists()},
    }
    (SNAP_DIR / "snapshot_manifest.json").write_text(
        json.dumps(freeze_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
