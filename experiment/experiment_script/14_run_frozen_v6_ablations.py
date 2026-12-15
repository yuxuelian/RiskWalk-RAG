#!/usr/bin/env python3
"""Strict single-variable ablations on frozen seed43-v6 (C_0, a_0, logprobs).

Guarantees 100% identical pre-gate routed rates across Full, w/o DAG, and w/o Residual PPR,
and mathematically exact subsetting for w/o Risk Gate (g_rule only) and w/o Rule Fallback
(high-efficiency mode, g_risk only, lambda=2).
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiment" / "experiment_script"))

from common import OUTPUT, atomic
from factory import create
from hipporag.egr_adapter import run_chain
from hipporag.egr_gate import decide
from hipporag.evaluation.qa_eval import QAExactMatch, QAF1Score
from hipporag.utils.misc_utils import QuerySolution, compute_mdhash_id
from native_cache import decode as decode_native_cache, load as load_native_cache


def score_items(items_dir: Path, gold_path: Path, runtime_path: Path):
    em_eval, f1_eval = QAExactMatch(None), QAF1Score(None)
    gold = {
        r["id"]: r
        for r in map(json.loads, gold_path.read_text().splitlines())
        if r
    }
    rows = [json.loads(l) for l in runtime_path.read_text().splitlines() if l.strip()]
    ems, f1s, recs, fcrs = [], [], [], []
    tot_calls, routed = 0, 0
    for r in rows:
        qid = r["id"]
        fn = hashlib.sha256(str(qid).encode()).hexdigest() + ".json"
        d = json.loads((items_dir / fn).read_text())
        g = gold[qid]
        g_ans = g.get("answers") or g.get("gold_answers") or [g.get("gold_answer", "")]
        ems.append(em_eval.calculate_metric_scores([g_ans], [d["answer"]])[0]["ExactMatch"])
        f1s.append(f1_eval.calculate_metric_scores([g_ans], [d["answer"]])[0]["F1"])
        g_ids = set(g.get("gold_chunk_ids") or g.get("supporting_chunk_ids") or [])
        c_ids = set(d.get("context_ids") or [])
        if g_ids:
            recs.append(len(g_ids & c_ids) / len(g_ids))
            fcrs.append(1.0 if g_ids.issubset(c_ids) else 0.0)
        if d["metadata"].get("egr_chain_called"):
            routed += 1
            tr = d.get("trace") or {}
            tot_calls += 1 + 1 + len(tr.get("usage", []))
        else:
            tot_calls += 1
    n = len(rows)
    em = sum(ems) / n
    cpq = tot_calls / n
    return {
        "n": n,
        "em": round(em * 100, 2),
        "f1": round(sum(f1s) / n * 100, 2),
        "r_match": round((sum(recs) / len(recs) if recs else 0.0) * 100, 2),
        "ar_match": round((sum(fcrs) / len(fcrs) if fcrs else 0.0) * 100, 2),
        "routed_rate": round(routed / n * 100, 1),
        "calls_per_q": round(cpq, 2),
        "calls_per_em": round(cpq / em, 2) if em > 0 else 0.0,
    }


def run_dataset(ds: str):
    manifest_path = OUTPUT / "site-manifests" / "seed43-v6" / f"{ds}.json"
    cfg = json.loads(manifest_path.read_text())
    v6_dir = OUTPUT / "seed43-v6" / ds / "dense-egr-v2" / "full" / "items"
    out_base = OUTPUT / "seed43-v6-ablations" / ds
    runtime_path = Path(cfg["runtime"])
    gold_path = ROOT / "experiment" / "shared" / "00_1000_query" / f"{ds}.official_gold_evidence.jsonl"
    rows = [json.loads(l) for l in runtime_path.read_text().splitlines() if l.strip()]

    # 1) Offline exact subset ablations: wo-risk-gate (g_rule only) & wo-rule-fallback (g_risk only, lam=2)
    for arm in ("wo-risk-gate", "wo-rule-fallback"):
        arm_dir = out_base / arm / "items"
        arm_dir.mkdir(parents=True, exist_ok=True)
        for r in rows:
            qid = r["id"]
            fn = hashlib.sha256(str(qid).encode()).hexdigest() + ".json"
            d6 = json.loads((v6_dir / fn).read_text())
            eg = d6["metadata"].get("egr_gate") or {}
            rf = eg.get("risk_features") or {}
            if arm == "wo-risk-gate":
                # g_rule only: triggered iff NOT purely cost_sensitive_risk_above_tau
                keep_repair = bool(d6["metadata"].get("egr_chain_called")) and (eg.get("reason") != "cost_sensitive_risk_above_tau")
            else:
                # wo-rule-fallback (efficient mode, lam=2, tau=2/3): v_struct==1 or risk_score > 2/3
                rs = eg.get("risk_score")
                vs = rf.get("v_struct", 0.0)
                keep_repair = bool(d6["metadata"].get("egr_chain_called")) and (vs >= 0.5 or (rs is not None and rs > 2.0 / 3.0))

            if keep_repair:
                rec = dict(d6, arm=arm)
            else:
                # Use frozen initial a_0 and C_0
                init_ans = d6["metadata"].get("native_answer", d6["answer"])
                init_meta = dict(d6["metadata"].get("native_metadata") or d6["metadata"])
                init_meta["egr_gate"] = eg
                init_meta["egr_chain_called"] = False
                rec = {
                    **d6,
                    "answer": init_ans,
                    "context_ids": d6["initial_context_ids"],
                    "final_k": len(d6["initial_context_ids"]),
                    "metadata": init_meta,
                    "trace": None,
                    "arm": arm,
                }
            atomic(arm_dir / fn, rec)

    # 2) Online repair-only ablations on exact frozen routed subset: wo-dag and wo-rppr
    native_cache = load_native_cache(cfg)
    for arm, switches in [
        ("wo-dag", {"dense_enabled": True, "egr_enabled": True, "residual_ppr_enabled": True, "risk_gate_enabled": True, "dag_frontier_enabled": False}),
        ("wo-rppr", {"dense_enabled": True, "egr_enabled": True, "residual_ppr_enabled": False, "risk_gate_enabled": True, "dag_frontier_enabled": True}),
    ]:
        arm_dir = out_base / arm / "items"
        arm_dir.mkdir(parents=True, exist_ok=True)
        rag, _ = create(cfg=cfg, switches=switches, output_root=str(out_base / arm))
        # Build chunk_id -> text lookup from sealed chunk_embedding_store
        chunk_store = rag.chunk_embedding_store

        def process_one(r):
            qid = r["id"]
            fn = hashlib.sha256(str(qid).encode()).hexdigest() + ".json"
            dst = arm_dir / fn
            if dst.exists():
                return None
            d6 = json.loads((v6_dir / fn).read_text())
            if not d6["metadata"].get("egr_chain_called"):
                # Unrouted in v6 -> identical early exit!
                atomic(dst, dict(d6, arm=arm))
                return None
            # Routed in v6 -> run_chain on exact frozen C_0!
            if hasattr(rag.global_config.egr_subqueries, "bind_id"):
                rag.global_config.egr_subqueries.bind_id(qid)
            c0_texts = [chunk_store.get_row(cid)["content"] for cid in d6["initial_context_ids"]]
            sol = QuerySolution(question=r["question"], docs=list(c0_texts))
            repaired, raw_resp, meta = run_chain(rag, sol, c0_texts)
            meta.update(
                egr_gate=d6["metadata"].get("egr_gate"),
                native_answer=d6["metadata"].get("native_answer"),
                native_metadata=d6["metadata"].get("native_metadata"),
                egr_chain_called=True,
            )
            rec = {
                **d6,
                "answer": repaired.answer,
                "final_k": len(repaired.docs),
                "context_ids": [compute_mdhash_id(p, prefix="chunk-") for p in repaired.docs],
                "raw": raw_resp,
                "metadata": meta,
                "trace": repaired.qa_trace,
                "arm": arm,
            }
            atomic(dst, rec)
            return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(process_one, rows))

    summary = {"dataset": ds}
    summary["full"] = score_items(v6_dir, gold_path, runtime_path)
    for arm in ("wo-dag", "wo-risk-gate", "wo-rppr", "wo-rule-fallback"):
        summary[arm] = score_items(out_base / arm / "items", gold_path, runtime_path)
    atomic(out_base / "ablation-summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "two_wiki", "musique"])
    a = ap.parse_args()
    for ds in a.datasets:
        print(f"=== FROZEN V6 ABLATIONS: {ds} ===", flush=True)
        run_dataset(ds)


if __name__ == "__main__":
    main()
