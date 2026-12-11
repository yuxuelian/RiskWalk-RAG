"""Full-1000 semantic gate verification (closure for the reversal table).

Purpose: the reversal table in `path_a_diagnostics.json` is measured on the
seed43 first-100 subset. This script re-measures the SAME quantity on the full
1000-question query set per dataset, so the reversal table can be aligned 1:1
with the main paper table (lexically-passed EM=0 counts 283 / 154 / 197).

Scope discipline:
  * initial retrieval + native QA + `egr_gate.decide` ONLY (no repair loop);
  * gold answers are used ONLY post-hoc for EM and for the frozen semantic
    judge prompt (never for retrieval/routing);
  * read-only sealed seed43 index, QA cache reused (first 100 questions hit the
    cache written by run_path_a_diagnostics.py, so `--limit 100` must reproduce
    that run exactly).

Outputs:
  semantic_gate_full1000.json            -> per-dataset summary (diag1 schema)
  semantic_gate_full1000_samples.jsonl   -> per-sample records for Cohen's kappa
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from common import OUTPUT, SHARED, atomic
from verify_rag_2026_falsification import exact_match, load_questions_and_answers
from run_path_a_diagnostics import judge_semantic_equiv, make_rag

OUT_DIR = OUTPUT / "rag2026-falsification"
_tls = threading.local()


def client() -> httpx.Client:
    c = getattr(_tls, "c", None)
    if c is None:
        c = httpx.Client(timeout=60.0)
        _tls.c = c
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:9999/v1")
    ap.add_argument("--llm-model", default="Qwen3.5-9B-AWQ-4bit")
    args = ap.parse_args()

    from hipporag.egr_gate import decide
    from hipporag.utils.misc_utils import QuerySolution

    ds = args.dataset
    rag, cfg = make_rag(ds, SHARED / "02_indexs_seed43", args.llm_base_url, args.llm_model)
    rows = load_questions_and_answers(ds, args.limit)

    def work(r: dict[str, Any]) -> dict[str, Any]:
        q, golds = r["question"], r["answers"]
        qfs = rag.get_fact_scores(q)
        tk_idx, tk_facts, _ = rag.rerank_facts(q, qfs)
        if not tk_facts:
            top5, _ = rag.dense_passage_retrieval(q)
            top5 = top5[:5]
        else:
            ppr_ids, _ = rag.graph_search_with_fact_entities(
                query=q, link_top_k=5, query_fact_scores=qfs,
                top_k_facts=tk_facts, top_k_fact_indices=tk_idx,
                passage_node_weight=cfg.passage_node_weight,
            )
            top5 = ppr_ids[:5]
        c0_docs = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[int(d)])["content"] for d in top5]
        ans, _, _ = rag._native_qa([QuerySolution(question=q, docs=list(c0_docs))])
        a0 = str(ans[0].answer).strip()
        gate = decide(q, a0, c0_docs)
        is_em = exact_match(a0, golds)
        rec: dict[str, Any] = {
            "id": r["id"], "question": q, "a0": a0, "golds": golds,
            "em": bool(is_em), "triggered": bool(gate.route_to_repair),
        }
        # Semantic judging only where it changes a count (EM-wrong samples).
        if not is_em:
            eq, reason = judge_semantic_equiv(client(), args.llm_base_url, args.llm_model, q, a0, golds)
            rec["semantic_equiv"] = bool(eq)
            rec["reason"] = reason
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        recs = list(ex.map(work, rows))

    trig = [x for x in recs if x["triggered"]]
    passed = [x for x in recs if not x["triggered"]]
    trig_em_wrong = [x for x in trig if not x["em"]]
    pass_em_wrong = [x for x in passed if not x["em"]]
    trig_sem_wrong = [x for x in trig_em_wrong if not x.get("semantic_equiv", False)]
    pass_sem_false = [x for x in pass_em_wrong if x.get("semantic_equiv", False)]
    pass_true_wrong = [x for x in pass_em_wrong if not x.get("semantic_equiv", False)]

    summary = {
        "dataset": ds,
        "limit": args.limit,
        "threads": args.threads,
        "elapsed_s": round(time.time() - t0, 1),
        "gate_triggered": len(trig),
        "gate_passed": len(passed),
        "em_correct": sum(1 for x in recs if x["em"]),
        "pass_em_wrong": len(pass_em_wrong),
        "pass_em_format_false_wrong": len(pass_sem_false),
        "pass_em_format_false_wrong_ratio": round(len(pass_sem_false) / max(1, len(pass_em_wrong)), 4),
        "pass_true_semantic_wrong": len(pass_true_wrong),
        "trig_em_wrong": len(trig_em_wrong),
        "trig_semantic_wrong": len(trig_sem_wrong),
        "strict_em_gate_recall": round(len(trig_em_wrong) / max(1, len(trig_em_wrong) + len(pass_em_wrong)), 4),
        "semantic_gate_recall": round(len(trig_sem_wrong) / max(1, len(trig_sem_wrong) + len(pass_true_wrong)), 4),
        "gate_precision_em": round(len(trig_em_wrong) / max(1, len(trig)), 4),
        "gate_precision_semantic": round(len(trig_sem_wrong) / max(1, len(trig)), 4),
    }

    suffix = "" if args.limit >= 1000 else f"_limit{args.limit}"
    atomic(OUT_DIR / f"semantic_gate_full1000_{ds}{suffix}.json", summary)
    with (OUT_DIR / f"semantic_gate_samples_{ds}{suffix}.jsonl").open("w") as fh:
        for x in recs:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
