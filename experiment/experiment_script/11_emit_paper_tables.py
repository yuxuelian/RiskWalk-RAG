"""Emit the paper's result tables for the single seed=43 batch.

Sources, all machine-produced by this experiment directory:
  * ``analysis/<name>/table.json``          – GatedBridge arms + HippoRAG2 (Match) from 09
  * ``analysis/<name>/<cond>-<ds>.json``    – SDRAG / PropRAG / S2G-RAG from 12
Baseline rows are never hand-typed; a missing file renders as ``--``.
"""
import argparse
import json
from pathlib import Path

from common import OUTPUT

DATASETS = ('hotpotqa', 'two_wiki', 'musique')
BASELINES = (('dense', 'HippoRAG2 (Match)'), ('proprag', 'PropRAG'), ('sdrag', 'SDRAG'), ('s2g', 'S2G-RAG'))
ARMS = (('dense-egr', 'GatedBridge-RAG'), ('egr', 'w/o dense entry (graph Top-5)'),
        ('egr-no-retrieval', 'w/o bridge retrieval'), ('no-verifier', 'w/o closed-loop verifier'),
        ('original-query', 'original-question equal-budget retrieval'))


def fmt(value, digits=2):
    return '--' if value is None else f'{value:.{digits}f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', default='seed43-main')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    arms = json.loads((OUTPUT / 'analysis' / a.name / 'table.json').read_text())
    base = {}
    for cond, _ in BASELINES:
        for ds in DATASETS:
            path = OUTPUT / 'analysis' / a.name / f'{cond}-{ds}.json'
            if path.exists():
                base[f'{ds}/{cond}'] = json.loads(path.read_text())

    def baseline_row(cond, label):
        cells = []
        for ds in DATASETS:
            entry = base.get(f'{ds}/{cond}') or {}
            cells += [fmt(entry.get('em')), fmt(entry.get('f1')), fmt(entry.get('r_match')),
                      fmt(entry.get('ar_match'))]
        return f'| {label} | ' + ' | '.join(cells) + ' |'

    def arm_row(arm, label):
        cells = []
        for ds in DATASETS:
            entry = arms.get(f'{ds}/{arm}') or {}
            cells += [fmt(entry.get('em')), fmt(entry.get('f1')), fmt(entry.get('r_match')),
                      fmt(entry.get('ar_match'))]
        return f'| {label} | ' + ' | '.join(cells) + ' |'

    lines = ['# Generated result tables (seed=43 batch, do not edit by hand)', '']

    lines += ['## Main comparison', '',
              '| method | HotpotQA EM | F1 | R@M | AR@M | 2Wiki EM | F1 | R@M | AR@M | MuSiQue EM | F1 | R@M | AR@M |',
              '| --- |' + ' --- |' * 12]
    for cond, label in BASELINES:
        if cond == 'dense':
            lines.append(arm_row('dense', label))       # HippoRAG2 (Match) is a BG arm
        else:
            lines.append(baseline_row(cond, label))
    lines.append(arm_row('dense-egr', 'GatedBridge-RAG (ours)'))

    lines += ['', '## Ablation and repair controls', '',
              '| condition | HotpotQA EM | F1 | R@M | AR@M | 2Wiki EM | F1 | R@M | AR@M | MuSiQue EM | F1 | R@M | AR@M |',
              '| --- |' + ' --- |' * 12]
    for arm, label in ARMS:
        lines.append(arm_row(arm, label))

    lines += ['', '## Gate take-over and final-verifier statistics (unified C0)', '',
              '| dataset | routed | unrouted | early-stop EM (g=0) | routed initial EM | routed repaired EM | verifier req | adopted | fixed | broken |',
              '| --- |' + ' --- |' * 9]
    for ds in DATASETS:
        gate = (arms.get(f'{ds}/dense-egr') or {}).get('gate') or {}
        lines.append(f"| {ds} | {gate.get('routed','--')} | {gate.get('unrouted','--')} | "
                     f"{fmt(gate.get('unrouted_early_stop_em'))} | {fmt(gate.get('routed_initial_em'))} | "
                     f"{fmt(gate.get('routed_repaired_em'))} | {gate.get('verifier_requests','--')} | "
                     f"{gate.get('verifier_adopted','--')} | {gate.get('verifier_fixed','--')} | "
                     f"{gate.get('verifier_broken','--')} |")

    lines += ['', '## Online cost per question', '',
              '| dataset | method | LLM calls/q | in tok/q | out tok/q | K_q | calls per 1% EM | ktok per 1% EM |',
              '| --- |' + ' --- |' * 7]
    for ds in DATASETS:
        entry = arms.get(f'{ds}/dense-egr') or {}
        calls = entry.get('trace_llm_calls_per_q')
        pin = entry.get('trace_llm_prompt_tokens_per_q')
        pout = entry.get('trace_llm_completion_tokens_per_q')
        emv = entry.get('em')
        ratio = None if (not emv or calls is None) else 100 * calls / emv
        tokens_ratio = None if (not emv or pin is None) else (pin + (pout or 0)) / emv
        lines.append(f"| {ds} | GatedBridge-RAG | {fmt(calls)} | {fmt(pin,0)} | {fmt(pout,0)} | "
                     f"{fmt(entry.get('k_mean'))} | {fmt(ratio,3)} | {fmt(tokens_ratio,3)} |")
        for cond, label in (('dense', 'HippoRAG2 (Match)'), ('proprag', 'PropRAG'), ('sdrag', 'SDRAG'), ('s2g', 'S2G-RAG')):
            if cond == 'dense':
                b = arms.get(f'{ds}/dense') or {}
                calls = b.get('trace_llm_calls_per_q')
                pin = b.get('trace_llm_prompt_tokens_per_q')
                pout = b.get('trace_llm_completion_tokens_per_q')
            else:
                b = base.get(f'{ds}/{cond}') or {}
                calls = b.get('llm_calls_per_q')
                pin = b.get('llm_input_tokens_per_q', b.get('llm_prompt_tokens_per_q'))
                pout = b.get('llm_output_tokens_per_q', b.get('llm_completion_tokens_per_q'))
            emv = b.get('em')
            ratio = None if (not emv or calls is None) else 100 * calls / emv
            tokens_ratio = None if (not emv or pin is None) else (pin + (pout or 0)) / emv
            lines.append(f"| {ds} | {label} | {fmt(calls)} | {fmt(pin,0)} | {fmt(pout,0)} | "
                         f"{fmt(b.get('k_mean'))} | {fmt(ratio,3)} | {fmt(tokens_ratio,3)} |")

    text = '\n'.join(lines) + '\n'
    out = Path(a.out) if a.out else OUTPUT / 'analysis' / 'paper-tables.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == '__main__':
    main()
