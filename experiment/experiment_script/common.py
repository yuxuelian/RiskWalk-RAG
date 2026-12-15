"""Paths, experiment variants and atomic JSON writes."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # <repo>/experiment/experiment_script -> <repo>
SHARED = Path(os.environ.get('DEGR_SHARED', ROOT / 'experiment/shared')).resolve()
OUTPUT = Path(os.environ.get('DEGR_OUTPUT', ROOT / 'experiment/experiment_results/dense-egr')).resolve()
DATASETS = ('hotpotqa', 'two_wiki', 'musique')
ARMS = {
    'dense': {'dense_enabled': True, 'egr_enabled': False},
    'egr': {'dense_enabled': False, 'egr_enabled': True},
    'dense-egr': {'dense_enabled': True, 'egr_enabled': True},
    'rppr-only': {'dense_enabled': True, 'egr_enabled': True, 'residual_ppr_enabled': True, 'risk_gate_enabled': False},
    'risk-gate-only': {'dense_enabled': True, 'egr_enabled': True, 'residual_ppr_enabled': False, 'risk_gate_enabled': True},
    'dense-egr-v2': {'dense_enabled': True, 'egr_enabled': True, 'residual_ppr_enabled': True, 'risk_gate_enabled': True, 'dag_frontier_enabled': True},
}


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)
