"""Paired bootstrap tests on per-question exact match, with Holm correction.

Inputs are the per-question files written by ``09_analysis_tables.py`` (BG arms) and
``12_score_external_run.py`` (external baselines). Questions are paired by ID and
nothing is regenerated: a pair that is missing on either side is dropped and counted.
"""
import argparse
import json
import random
import statistics
from pathlib import Path

from common import OUTPUT, atomic

DATASETS = ('hotpotqa', 'two_wiki', 'musique')
MAIN = ('dense', 'proprag', 'sdrag', 's2g')
ABL = ('egr', 'egr-no-retrieval', 'no-verifier', 'original-query')


def load(path):
    if not path.exists():
        return None
    return {row['id']: row for row in map(json.loads, path.read_text().splitlines()) if row}


def compare(left, right, samples=10000, seed=42):
    ids = sorted(set(left) & set(right))
    assert ids, 'no paired questions'
    delta = [float(right[k]['em']) - float(left[k]['em']) for k in ids]
    rng = random.Random(seed)
    n = len(delta)
    boots = sorted(sum(delta[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    mean = statistics.mean(delta)
    # two-sided bootstrap p: share of resamples on the other side of zero, doubled
    if mean >= 0:
        p = 2 * sum(1 for x in boots if x <= 0) / samples
    else:
        p = 2 * sum(1 for x in boots if x >= 0) / samples
    return {'n': n, 'baseline_em': 100 * statistics.mean(float(left[k]['em']) for k in ids),
            'candidate_em': 100 * statistics.mean(float(right[k]['em']) for k in ids),
            'delta_pp': 100 * mean, 'wins': sum(1 for d in delta if d > 0),
            'ties': sum(1 for d in delta if d == 0), 'losses': sum(1 for d in delta if d < 0),
            'ci95_pp': [100 * boots[int(0.025 * samples)], 100 * boots[int(0.975 * samples)]],
            'p_value': min(1.0, p), 'bootstrap_samples': samples, 'seed': seed}


def holm(results):
    """Holm-Bonferroni over the family of tests, keyed by test name."""
    ordered = sorted(results.items(), key=lambda kv: kv[1]['p_value'])
    m = len(ordered)
    adjusted, running = {}, 1.0
    for rank, (name, res) in enumerate(ordered):
        value = min(1.0, (m - rank) * res['p_value'])
        running = min(running, value) if rank else value
        adjusted[name] = max(running, res['p_value']) if rank else value
        res['holm_p'] = min(1.0, (m - rank) * res['p_value'])
    # enforce monotonicity of Holm-adjusted values
    last = 0.0
    for name, _ in ordered:
        adj = next(v['holm_p'] for n, v in ordered if n == name)
        adj = max(adj, last)
        results[name]['holm_p'] = min(1.0, adj)
        last = adj
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', default='seed43-main')
    a = ap.parse_args()
    root = OUTPUT / 'analysis' / a.name

    def bg(ds, arm):
        return load(root / ds / arm / 'per-question.jsonl')

    def ext(ds, cond):
        return load(root / f'{cond}-{ds}.per-question.jsonl')

    out = {'main': {}, 'ablation': {}}
    for ds in DATASETS:
        cand = bg(ds, 'dense-egr')
        if not cand:
            continue
        for cond in MAIN:
            base = bg(ds, 'dense') if cond == 'dense' else ext(ds, cond)
            if not base:
                continue
            out['main'][f'{ds}:gatedbridge_vs_{cond}'] = compare(base, cand)
        for arm in ABL:
            other = bg(ds, arm)
            if not other:
                continue
            out['ablation'][f'{ds}:full_vs_{arm}'] = compare(other, cand)
    holm(out['main'])
    holm(out['ablation'])
    atomic(root / 'paired-statistics.json', out)

    lines = ['# Paired bootstrap (10000 resamples, seed 42) on per-question EM', '',
             '## GatedBridge-RAG vs each method (Holm over the family)', '',
             '| dataset | comparison | n | base EM | ours EM | Δ pp | 95% CI | wins/ties/losses | p | Holm p |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for name, r in out['main'].items():
        ds, cmp_ = name.split(':')
        lines.append(f"| {ds} | {cmp_.replace('gatedbridge_vs_', 'vs ')} | {r['n']} | {r['baseline_em']:.2f} | "
                     f"{r['candidate_em']:.2f} | {r['delta_pp']:+.2f} | [{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] | "
                     f"{r['wins']}/{r['ties']}/{r['losses']} | {r['p_value']:.4g} | {r['holm_p']:.4g} |")
    lines += ['', '## Full model vs each ablation', '',
              '| dataset | comparison | n | ablation EM | full EM | Δ pp | 95% CI | wins/ties/losses | p | Holm p |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for name, r in out['ablation'].items():
        ds, cmp_ = name.split(':')
        lines.append(f"| {ds} | {cmp_.replace('full_vs_', 'vs ')} | {r['n']} | {r['baseline_em']:.2f} | "
                     f"{r['candidate_em']:.2f} | {r['delta_pp']:+.2f} | [{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] | "
                     f"{r['wins']}/{r['ties']}/{r['losses']} | {r['p_value']:.4g} | {r['holm_p']:.4g} |")
    text = '\n'.join(lines) + '\n'
    (root / 'paired-statistics.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
