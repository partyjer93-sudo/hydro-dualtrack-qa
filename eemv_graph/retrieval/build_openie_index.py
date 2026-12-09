# -*- coding: utf-8 -*-
"""Build Open-IE Triple & Phrase Index over passages.jsonl for the B4/B5 API-compatible baseline reimplementations."""
from __future__ import annotations

import concurrent.futures as cf
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.tm_ppr import QueryEmbedder

PASSAGES_PATH = pathlib.Path(__file__).resolve().parent.parent / "corpus" / "passages.jsonl"
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "openie_baseline"

OPENIE_SYSTEM = "你是开放式信息抽取（OpenIE）系统。从文本中抽取原子三元组 (subject, predicate, object)，只输出合法 JSON。"
OPENIE_PROMPT = """请从下列段落中抽取所有事实性开放三元组 (subject, predicate, object)，严格输出 JSON：
{{"triples": [["主体短语", "谓词关系", "客体短语"]]}}

【段落（{passage_id}）】
{text}"""


def _extract_passage_oie(p: dict[str, Any], client: CachedLLMClient) -> list[dict[str, str]]:
    pid = p["passage_id"]
    resp = client.call(
        model="deepseek-v4.1-flash",
        prompt=OPENIE_PROMPT.format(passage_id=pid, text=p["text"]),
        system_prompt=OPENIE_SYSTEM,
        stage="openie_extract",
        json_mode=True,
        max_tokens=3072,
    )
    parsed = resp["parsed"] if isinstance(resp["parsed"], dict) else {}
    raw_list = parsed.get("triples") if isinstance(parsed.get("triples"), list) else []
    out: list[dict[str, str]] = []
    for item in raw_list:
        if isinstance(item, list) and len(item) >= 3:
            s, pr, o = str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()
        elif isinstance(item, dict):
            s = str(item.get("subject") or "").strip()
            pr = str(item.get("predicate") or "").strip()
            o = str(item.get("object") or "").strip()
        else:
            continue
        if s and pr and o and len(s) <= 50 and len(o) <= 60:
            out.append({"subj": s, "pred": pr, "obj": o, "passage_id": pid})
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    passages = [json.loads(ln) for ln in PASSAGES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    client = CachedLLMClient()

    t0 = time.time()
    by_pid: dict[str, list[dict[str, str]]] = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_extract_passage_oie, p, client): p["passage_id"] for p in passages}
        done = 0
        for fut in cf.as_completed(futs):
            pid = futs[fut]
            by_pid[pid] = fut.result()
            done += 1
            if done % 40 == 0 or done == len(passages):
                print(f"OpenIE [{done}/{len(passages)}] {time.time()-t0:.1f}s", flush=True)

    phrases: list[str] = []
    phrase_to_idx: dict[str, int] = {}

    def get_pidx(ph: str) -> int:
        if ph not in phrase_to_idx:
            phrase_to_idx[ph] = len(phrases)
            phrases.append(ph)
        return phrase_to_idx[ph]

    triples: list[dict[str, Any]] = []
    for p in passages:
        for tr in by_pid[p["passage_id"]]:
            si = get_pidx(tr["subj"])
            oi = get_pidx(tr["obj"])
            triples.append(
                {
                    "subj": tr["subj"],
                    "pred": tr["pred"],
                    "obj": tr["obj"],
                    "subj_idx": si,
                    "obj_idx": oi,
                    "passage_id": tr["passage_id"],
                    "text": f"{tr['subj']} {tr['pred']} {tr['obj']}",
                }
            )

    print(f"OpenIE total phrases={len(phrases)}, triples={len(triples)}. Embedding...", flush=True)
    # Reuse embed_and_synonyms batch logic via CachedLLMClient + SQLite emb_cache
    from eemv_graph.embed_and_synonyms import _get_cached_embeddings

    all_texts = phrases + [tr["text"] for tr in triples]
    vec_map = _get_cached_embeddings(all_texts, client)

    dim = len(next(iter(vec_map.values())))
    phrase_emb = np.zeros((len(phrases), dim), dtype=np.float32)
    for i, ph in enumerate(phrases):
        v = vec_map[ph].copy()
        nrm = float(np.linalg.norm(v))
        phrase_emb[i] = v / nrm if nrm > 0 else v

    triple_emb = np.zeros((len(triples), dim), dtype=np.float32)
    for i, tr in enumerate(triples):
        v = vec_map[tr["text"]].copy()
        nrm = float(np.linalg.norm(v))
        triple_emb[i] = v / nrm if nrm > 0 else v

    # HippoRAG 2 standard open-IE synonymy edges (cosine >= 0.85, top-5 neighbors per phrase to keep sparse)
    sim_mat = phrase_emb @ phrase_emb.T
    syn_edges: list[dict[str, Any]] = []
    for i in range(len(phrases)):
        row = sim_mat[i]
        cand = np.where(row >= 0.85)[0]
        cand = [int(j) for j in cand if j > i]
        cand.sort(key=lambda j: -float(row[j]))
        for j in cand[:5]:
            syn_edges.append({"i": i, "j": j, "sim": round(float(row[j]), 4)})

    np.savez_compressed(OUT_DIR / "openie_embeddings.npz", phrase_emb=phrase_emb, triple_emb=triple_emb)
    (OUT_DIR / "openie_index.json").write_text(
        json.dumps({"phrases": phrases, "triples": triples, "synonym_edges": syn_edges}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"OpenIE index saved: phrases={len(phrases)}, triples={len(triples)}, syn_edges={len(syn_edges)}")


if __name__ == "__main__":
    main()

