<div align="center">

# RiskWalk-RAG

### Risk-Gated Online Residual Graph Re-Walking for Multi-Hop RAG Breakpoint Repair

**Cost-Sensitive Risk-Gated Residual Walk RAG**

Bing Wang · Kaibo Wang · Xingpeng Zhang<br>
School of Computer Science and Software Engineering, Southwest Petroleum University

[![Python](https://img.shields.io/badge/Python-%3E%3D3.10-blue.svg)](https://www.python.org/)
[![Base](https://img.shields.io/badge/Built%20on-HippoRAG2-2ea44f.svg)](https://github.com/OSU-NLP-Group/HippoRAG)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[简体中文](README.md) | **English**

</div>

---

## 📖 Overview

**RiskWalk-RAG** is a selective post-hoc repair framework for multi-hop graph retrieval-augmented generation that operates without modifying the offline knowledge graph index. It integrates two core algorithmic mechanisms:

1. **Cost-Sensitive Evidence–Uncertainty Joint Risk Gating**: Combines zero-extra-LLM-call token log-probability uncertainty $u(a_0)$, cross-lingual continuous semantic evidence support $s_{\mathrm{evid}}(a_0,\mathcal{C}_0)$, and structural violation priors $v_{\mathrm{struct}}$ under a Bayesian minimum-expected-risk rule $\hat{P}(y=1\mid\mathbf{z}) > \tau^*(\lambda)=\frac{\lambda}{1+\lambda}$ (with optional lexical safety fallback for extractive QA).
2. **DAG-Frontier-Guided Online Residual PPR Re-Walking**: Formulates multi-hop sub-questions as an explicit dependency DAG $G_Q=(V_Q,E_Q)$ to deterministically derive blocked propagation and the earliest executable topological frontier breakpoint $v^*$; injects solved parent-node entity anchors $\mathcal{E}_{\mathrm{anchor}}^{(t)}=\bigcup_{u\in\mathrm{Pa}(v^*)}\mathcal{E}(u)$ and negative damping on visited passages into a composite personalization vector $\mathbf{p}^{(t)}$ over the frozen transition matrix $\mathbf{M}$, followed by closed-loop citation verification.

## 📊 Main Results (1,000 questions per dataset, unified local 9B stack, per-question aligned budget $K_q$)

| Method | HotpotQA EM / F1 | 2Wiki EM / F1 | MuSiQue EM / F1 | Calls/EM (Hotpot / 2Wiki / MuSiQue) |
|---|---:|---:|---:|---:|
| HippoRAG2 (Match) | 55.90 / 72.80 | 58.00 / 65.54 | 29.10 / 37.87 | 1.79 / 1.72 / 3.44 |
| PropRAG | 54.10 / 68.69 | 49.80 / 58.81 | 25.20 / 37.27 | 1.85 / 2.01 / 3.97 |
| SDRAG | 47.90 / 62.70 | 55.90 / 64.08 | 24.70 / 32.49 | 15.46 / 13.28 / 30.91 |
| S2G-RAG | 59.20 / 74.95 | 57.30 / 65.60 | 35.70 / 48.25 | 8.53 / 10.67 / 22.91 |
| **RiskWalk-RAG (Ours)** | **60.10 / 76.58** | **66.10 / 75.03** | **38.10 / 49.01** | **2.51 / 3.14 / 9.20** |

- Outperforms budget-matched HippoRAG2 (Match) by **+4.20, +8.10, and +9.00 pp EM** (Holm-adjusted paired bootstrap $p<0.001$ on all three datasets).
- Reduces Calls/EM by **70.2%–83.8%** vs. SDRAG and **59.8%–70.6%** vs. S2G-RAG; the high-efficiency mode ($\lambda=2$) further lowers Calls/EM to **2.12 / 2.52 / 7.58**.

## 🚀 Installation & Code Structure

```bash
git clone https://github.com/yuxuelian/RiskWalk-RAG.git
cd RiskWalk-RAG
conda create -n riskwalk-rag python=3.10 -y
conda activate riskwalk-rag
pip install -e .
```

Key source modules:
- `src/hipporag/egr_gate.py`: Cost-sensitive joint risk gate (`decide_cost_sensitive`)
- `src/hipporag/egr_dag.py`: Dependency DAG builder & deterministic topological-frontier solver (`build_dependency_dag`, `propagate_blocked_and_frontier`)
- `src/hipporag/HippoRAG.py`: Anchor-driven online residual PPR re-walk (`retrieve_anchor_residual_ppr`)
- `src/hipporag/egr_chain.py` / `egr_adapter.py` / `egr_verifier.py`: Repair loop and closed-loop citation verifier
- `experiment/experiment_script/`: Evaluation, offline scoring, paired bootstrap, and strict 2×2 single-variable ablation scripts
