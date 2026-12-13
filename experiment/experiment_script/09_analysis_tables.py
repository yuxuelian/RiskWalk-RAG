"""Offline table builder for the seed=42 main experiment and its ablations.

Reads only finished run items plus the Gold sidecar (never prompts or retrieves),
and reproduces the exact metric definitions used by ``05_score_run.py``:
EM / Token-F1 on answers, R@Match / AR@Match on supporting-passage coverage.
It additionally derives the gate-takeover and final-verifier statistics of the
full arm, plus the per-question online cost table.
"""
import argparse
import collections
import hashlib
import json
import re
import statistics
from pathlib import Path

from common import OUTPUT, atomic

ARMS = ('dense-egr', 'egr', 'egr-no-retrieval', 'no-verifier', 'original-query')
DATASETS = ('hotpotqa', 'two_wiki', 'musique')


def norm(s):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', str(s).lower()).split())


def tokens(s):
    return norm(s).split()


def em(pred, answers):
    return int(any(norm(pred) == norm(a) for a in answers))


def f1(pred, answers):
    p = tokens(pred)
    if not p:
        return 0.0
    best = 0.0
    for answer in answers:
        a = tokens(answer)
        overlap = sum((collections.Counter(p) & collections.Counter(a)).values())
        best = max(best, 0.0 if not overlap else 2 * overlap / (len(p) + len(a)))
    return best


def chunk_id(title, text):
    return 'chunk-' + hashlib.md5((title + '\n' + text).encode()).hexdigest()


def load_gold(path):
    gold = {}
    for row in map(json.loads, Path(path).read_text().splitlines()):
        evidence = row['gold_evidence']['evidence']
        gold[row['id']] = {'answers': row['answers'],
                           'ids': {chunk_id(v['title'], v['text']) for v in evidence}}
    return gold


def load_items(run_dir):
    return [json.loads(p.read_text()) for p in sorted((run_dir / 'items').glob('*.json'))]


def _rounds(value):
    """rescue_rounds is an integer count in the frozen trace; tolerate a list too."""
    if isinstance(value, int):
        return value
    return len(value or [])


def verifier_stats(items, gold):
    requests = adopted = fixed = broken = 0
    recovered = invalid = budget = 0
    for item in items:
        events = (item.get('metadata', {}).get('egr') or {}).get('events') or []
        kinds = [e.get('kind') for e in events]
        if any(k == 'verification_bounded_recovery' for k in kinds):
            recovered += 1
        if any(k == 'verification_invalid_preserve_candidate' for k in kinds):
            invalid += 1
        if any(k == 'verification_context_budget_exceeded' for k in kinds):
            budget += 1
        consistency = [e for e in events if e.get('kind') == 'answer_consistency_check']
        if not consistency:
            continue
        requests += 1
        before, after = consistency[-1]['before'], consistency[-1]['after']
        accepted = any(e.get('kind') == 'verification_change_contract' and e.get('accepted') for e in events)
        adopted += int(accepted and before != after)
        if before != after:
            true = gold[item['id']]['answers']
            if not em(before, true) and em(after, true):
                fixed += 1
            elif em(before, true) and not em(after, true):
                broken += 1
    return {'verifier_requests': requests, 'verifier_adopted': adopted, 'verifier_fixed': fixed,
            'verifier_broken': broken, 'verifier_bounded_recovery': recovered,
            'verifier_invalid_preserve': invalid, 'verifier_budget_exceeded': budget}


def trace_cost(item):
    """Exact LLM calls/tokens for one question, read from the recorded trace.

    Native QA records its own usage in the item metadata; every repair-loop and
    verifier call is appended to ``metadata.egr.usage``. This is authoritative
    even when a run was resumed (the process-level meter restarts), while the
    HTTP meter remains the cross-check for embedding/reranker volume.
    """
    meta = item.get('metadata') or {}
    calls = 1 if meta.get('prompt_tokens') is not None else 0
    prompt = int(meta.get('prompt_tokens') or 0)
    completion = int(meta.get('completion_tokens') or 0)
    for entry in ((meta.get('egr') or {}).get('usage') or []):
        if entry.get('prompt_tokens') is None:
            continue
        calls += 1
        prompt += int(entry.get('prompt_tokens') or 0)
        completion += int(entry.get('completion_tokens') or 0)
    return calls, prompt, completion


def summarise(dataset, arm, run_dir, gold, manifest=None):
    items = load_items(run_dir)
    assert items, f'no items in {run_dir}'
    rows = []
    for item in items:
        true = gold[item['id']]
        ids = true['ids']
        initial = set(item['initial_context_ids'])
        final = set(item['context_ids'])
        meta = item.get('metadata') or {}
        routed = bool(meta.get('egr_chain_called'))
        native_answer = meta.get('native_answer')
        rows.append({'id': item['id'], 'em': em(item['answer'], true['answers']),
                     'f1': f1(item['answer'], true['answers']),
                     'initial_recall': len(ids & initial) / len(ids),
                     'final_recall': len(ids & final) / len(ids),
                     'initial_complete': int(ids <= initial), 'final_complete': int(ids <= final),
                     'k_final': len(final), 'k_initial': len(initial),
                     'routed': routed,
                     'native_em': None if native_answer is None else em(native_answer, true['answers']),
                     'rounds': _rounds((meta.get('egr') or {}).get('rescue_rounds')),
                     'native_cache_hit': bool(item.get('native_cache_hit')),
                     'llm_calls': trace_cost(item)[0],
                     'llm_prompt_tokens': trace_cost(item)[1],
                     'llm_completion_tokens': trace_cost(item)[2]})
    mean = lambda key: statistics.mean(r[key] for r in rows)
    summary = {'dataset': dataset, 'arm': arm, 'n': len(rows),
               'em': 100 * mean('em'), 'f1': 100 * mean('f1'),
               'r_match': 100 * mean('final_recall'), 'ar_match': 100 * mean('final_complete'),
               'r_match_initial': 100 * mean('initial_recall'),
               'ar_match_initial': 100 * mean('initial_complete'),
               'k_mean': mean('k_final'), 'k_initial_mean': mean('k_initial'),
               'routed_rate': 100 * mean('routed'),
               'native_cache_hit_rate': 100 * mean('native_cache_hit'),
               'trace_llm_calls_per_q': mean('llm_calls'),
               'trace_llm_prompt_tokens_per_q': mean('llm_prompt_tokens'),
               'trace_llm_completion_tokens_per_q': mean('llm_completion_tokens')}
    if arm == 'dense-egr':
        unrouted = [r for r in rows if not r['routed']]
        routed = [r for r in rows if r['routed']]
        summary['gate'] = {
            'routed': len(routed), 'unrouted': len(unrouted),
            'unrouted_early_stop_em': 100 * statistics.mean(r['em'] for r in unrouted) if unrouted else None,
            'routed_initial_em': 100 * statistics.mean(r['native_em'] for r in routed) if routed else None,
            'routed_repaired_em': 100 * statistics.mean(r['em'] for r in routed) if routed else None,
            'routed_mean_rounds': statistics.mean(r['rounds'] for r in routed) if routed else None,
            **verifier_stats(items, gold)}
    if manifest:
        summary['online_cost'] = {'llm_calls': manifest['qa_usage']['attempted'],
                                  'llm_completed': manifest['qa_usage']['completed'],
                                  'llm_prompt_tokens': manifest['qa_usage']['prompt_tokens'],
                                  'llm_completion_tokens': manifest['qa_usage']['completion_tokens'],
                                  'cost_totals': manifest.get('cost_totals'),
                                  'call_bound': manifest['qa_usage']['call_bound']}
        summary['online_cost']['llm_calls_per_q'] = summary['online_cost']['llm_calls'] / len(rows)
        summary['online_cost']['llm_prompt_tokens_per_q'] = summary['online_cost']['llm_prompt_tokens'] / len(rows)
        summary['online_cost']['llm_completion_tokens_per_q'] = summary['online_cost']['llm_completion_tokens'] / len(rows)
        totals = manifest.get('cost_totals') or {}
        for key in ('retrieve_calls', 'dense_retrieval_calls', 'reranker_calls', 'embedding_calls',
                    'embedding_prompt_tokens', 'reranker_documents'):
            if key in totals:
                summary['online_cost'][key + '_per_q'] = totals[key] / len(rows)
    return summary, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', default='seed42-main')
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS))
    ap.add_argument('--arms', nargs='+', default=list(ARMS))
    ap.add_argument('--stage', default='full', help='run stage directory to analyse')
    ap.add_argument('--gold-template', default='experiment/shared42/00_1000_query/{dataset}.official_gold_evidence.jsonl')
    a = ap.parse_args()

    table = {}
    for dataset in a.datasets:
        gold = load_gold(Path(a.gold_template.format(dataset=dataset)))
        for arm in a.arms:
            run_dir = OUTPUT / a.name / dataset / arm / a.stage
            if not (run_dir / 'run-manifest.json').exists():
                continue
            manifest = json.loads((run_dir / 'run-manifest.json').read_text())
            if manifest.get('status') != 'complete':
                print(f'skip incomplete {dataset}/{arm}: {manifest.get("status")}')
                continue
            summary, rows = summarise(dataset, arm, run_dir, gold, manifest)
            table[f'{dataset}/{arm}'] = summary
            out = OUTPUT / 'analysis' / a.name / dataset / arm
            out.mkdir(parents=True, exist_ok=True)
            atomic(out / 'summary.json', summary)
            (out / 'per-question.jsonl').write_text(
                ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                              for k, v in summary.items() if k != 'online_cost'}, ensure_ascii=False))
    atomic(OUTPUT / 'analysis' / a.name / 'table.json', table)


if __name__ == '__main__':
    main()
