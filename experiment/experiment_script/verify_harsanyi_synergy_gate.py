"""Track 1 Verification: Counterfactual Cross-Passage Harsanyi Synergy & Token Margin Gate.

Zero autoregressive decoding (Prefill-only via vLLM /v1/completions echo=True, logprobs=5).
Reuses cached _native_qa answers on seed43 (two_wiki, hotpotqa, musique, 100q each).
Computes AUROC and Max Recall @ Precision >= 0.85 (and >= 0.80) on lexical-pass blind-spot samples:
  1. mean_logprob   = (1/L) * ll(C_0)
  2. min_logprob    = min_j log P(y_j | C_0)
  3. min_margin     = min_j (top1_lp - top2_lp)
  4. delta_bridge   = ll(C_0) - ll(p*)
  5. delta_lso      = ll(C_0) - ll(C_0 \ p*)
  6. harsanyi_syn   = ll(C_0) - ll(p*) - ll(C_0 \ p*) + ll(empty)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from common import OUTPUT, SHARED, atomic
from verify_rag_2026_falsification import (
    compute_auroc,
    exact_match,
    load_questions_and_answers,
)


def prefill_answer_stats(
    client: httpx.Client,
    completions_url: str,
    model: str,
    question: str,
    passages: list[str],
    answer: str,
) -> dict[str, float]:
    ctx = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages)) if passages else "(No context provided.)"
    prefix = f"Read the passages and answer the question concisely.\n\nPassages:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    full_prompt = prefix + " " + answer
    resp = client.post(
        completions_url,
        json={
            "model": model,
            "prompt": full_prompt,
            "max_tokens": 1,
            "echo": True,
            "logprobs": 5,
            "temperature": 0.0,
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    lp = resp.json()["choices"][0]["logprobs"]
    offsets = lp["text_offset"]
    tokens = lp["tokens"]
    tok_lps = lp["token_logprobs"]
    top_lps = lp["top_logprobs"]

    start_char = len(prefix)
    end_char = len(full_prompt)
    ans_lps = []
    ans_margins = []
    for off, tok, tlp, tops in zip(offsets, tokens, tok_lps, top_lps):
        # Include every prompt token that starts at or after "Answer:" (capturing BPE leading-space first token)
        if start_char <= off < end_char and tlp is not None:
            ans_lps.append(float(tlp))
            if isinstance(tops, dict) and len(tops) >= 2:
                vals = sorted((float(v) for v in tops.values()), reverse=True)
                ans_margins.append(vals[0] - vals[1])
            else:
                ans_margins.append(0.0)

    if not ans_lps:
        return {"ll": 0.0, "mean_lp": 0.0, "min_lp": 0.0, "min_margin": 0.0, "n_tok": 0}
    return {
        "ll": float(sum(ans_lps)),
        "mean_lp": float(np.mean(ans_lps)),
        "min_lp": float(min(ans_lps)),
        "min_margin": float(min(ans_margins)) if ans_margins else 0.0,
        "n_tok": len(ans_lps),
    }


def max_recall_at_precision(y_true: list[int], y_score: list[float], min_prec: float) -> dict[str, float]:
    total_pos = sum(y_true)
    if total_pos == 0:
        return {"recall": 0.0, "precision": 0.0, "tp": 0, "fp": 0}
    best = {"recall": 0.0, "precision": 0.0, "tp": 0, "fp": 0}
    for th in sorted(set(y_score)):
        tp = sum(1 for y, s in zip(y_true, y_score) if y == 1 and s >= th)
        fp = sum(1 for y, s in zip(y_true, y_score) if y == 0 and s >= th)
        if tp + fp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / total_pos
        if prec >= min_prec and rec > best["recall"]:
            best = {"recall": rec, "precision": prec, "tp": tp, "fp": fp}
    return best


def run_dataset(dataset: str, index_root: Path, limit: int, llm_base_url: str, llm_model: str, completions_url: str) -> dict[str, Any]:
    from hipporag import HippoRAG
    from hipporag.egr_gate import decide
    from hipporag.utils.config_utils import BaseConfig
    from hipporag.utils.misc_utils import QuerySolution

    index_dir = (index_root / dataset).resolve()
    cfg = BaseConfig(
        dataset=dataset,
        save_dir=str(index_dir),
        llm_name=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key_env=None,
        temperature=0,
        max_new_tokens=768,
        max_retry_attempts=0,
        response_format={"type": "json_object"},
        llm_extra_body={"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}},
        embedding_model_name="bge-m3",
        embedding_base_url="http://127.0.0.1:12001/v1",
        embedding_provider="openai",
        embedding_return_as_normalized=True,
        embedding_max_seq_len=2048,
        vector_store_type="parquet",
        openie_mode="online",
        openie_ner_max_tokens=1024,
        openie_triple_max_tokens=768,
        synonymy_edge_topk=2047,
        synonymy_edge_sim_threshold=0.8,
        is_directed_graph=False,
        linking_top_k=5,
        retrieval_top_k=30,
        qa_top_k=5,
        llm_cache_dir=str(OUTPUT / "rag2026-falsification" / "llm_cache" / dataset),
        read_only_index=True,
        force_index_from_scratch=False,
        force_openie_from_scratch=False,
    )
    rag = HippoRAG(global_config=cfg)
    rag.prepare_retrieval_objects()
    rag.global_config.response_format = None
    if hasattr(rag, "llm_model") and hasattr(rag.llm_model, "global_config"):
        rag.llm_model.global_config.response_format = None

    rows = load_questions_and_answers(dataset, limit)
    records = []
    t0 = time.time()

    with httpx.Client() as client:
        for idx, row in enumerate(rows):
            q = row["question"]
            golds = row["answers"]
            qfs = rag.get_fact_scores(q)
            tk_idx, tk_facts, _ = rag.rerank_facts(q, qfs)
            if not tk_facts:
                top30, _ = rag.dense_passage_retrieval(q)
                top5 = top30[:5]
            else:
                ppr_ids, _ = rag.graph_search_with_fact_entities(
                    query=q,
                    link_top_k=cfg.linking_top_k,
                    query_fact_scores=qfs,
                    top_k_facts=tk_facts,
                    top_k_fact_indices=tk_idx,
                    passage_node_weight=cfg.passage_node_weight,
                )
                top5 = ppr_ids[:5]

            c0_docs = [rag.chunk_embedding_store.get_row(rag.passage_node_keys[int(d)])["content"] for d in top5]
            sol = QuerySolution(question=q, docs=list(c0_docs))
            answered, _, _ = rag._native_qa([sol])
            a0 = str(answered[0].answer).strip()
            gate = decide(q, a0, c0_docs)
            if gate.route_to_repair or not a0:
                continue

            is_wrong = int(not exact_match(a0, golds))
            matched_set = set(gate.matched_context_indices)
            p_star = [c0_docs[i] for i in range(len(c0_docs)) if i in matched_set] or [c0_docs[0]]
            p_bar = [c0_docs[i] for i in range(len(c0_docs)) if i not in matched_set]

            st_full = prefill_answer_stats(client, completions_url, llm_model, q, c0_docs, a0)
            st_solo = prefill_answer_stats(client, completions_url, llm_model, q, p_star, a0)
            st_lso = prefill_answer_stats(client, completions_url, llm_model, q, p_bar, a0)
            st_empty = prefill_answer_stats(client, completions_url, llm_model, q, [], a0)

            delta_bridge = st_full["ll"] - st_solo["ll"]
            delta_lso = st_full["ll"] - st_lso["ll"]
            harsanyi_syn = (st_full["ll"] - st_solo["ll"]) - (st_lso["ll"] - st_empty["ll"])

            records.append({
                "id": row["id"],
                "is_wrong": is_wrong,
                # Higher score => more likely WRONG (for AUROC)
                "neg_mean_logprob": -st_full["mean_lp"],
                "neg_min_logprob": -st_full["min_lp"],
                "neg_min_margin": -st_full["min_margin"],
                "neg_delta_bridge": -delta_bridge,
                "neg_delta_lso": -delta_lso,
                "neg_harsanyi_syn": -harsanyi_syn,
            })

    y_true = [r["is_wrong"] for r in records]
    metrics_out = {}
    for key in (
        "neg_mean_logprob",
        "neg_min_logprob",
        "neg_min_margin",
        "neg_delta_bridge",
        "neg_delta_lso",
        "neg_harsanyi_syn",
    ):
        scores = [r[key] for r in records]
        metrics_out[key] = {
            "auroc": compute_auroc(y_true, scores),
            "max_rec_at_p85": max_recall_at_precision(y_true, scores, 0.85),
            "max_rec_at_p80": max_recall_at_precision(y_true, scores, 0.80),
        }

    return {
        "dataset": dataset,
        "limit": limit,
        "elapsed_s": round(time.time() - t0, 2),
        "lexical_pass_count": len(records),
        "wrong_in_lexical_pass": sum(y_true),
        "metrics": metrics_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["two_wiki", "hotpotqa", "musique"])
    parser.add_argument("--index-root", type=Path, default=SHARED / "02_indexs_seed43")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:9999/v1")
    parser.add_argument("--completions-url", default="http://127.0.0.1:12030/v1/completions")
    parser.add_argument("--llm-model", default="Qwen3.5-9B-AWQ-4bit")
    parser.add_argument("--out", type=Path, default=OUTPUT / "rag2026-falsification" / "harsanyi_synergy_gate.json")
    args = parser.parse_args()

    results = {}
    for ds in args.datasets:
        print(f"=== Running Harsanyi Synergy Gate on {ds} ===", flush=True)
        results[ds] = run_dataset(ds, args.index_root, args.limit, args.llm_base_url, args.llm_model, args.completions_url)
        atomic(args.out, results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
