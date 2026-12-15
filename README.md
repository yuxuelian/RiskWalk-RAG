<div align="center">

# RiskWalk-RAG

### 基于风险门控与残差图重游走的多跳问答断点修复

**Risk-Gated Online Residual Graph Re-Walking for Multi-Hop RAG Breakpoint Repair**

Bing Wang · Kaibo Wang · Xingpeng Zhang<br>
西南石油大学计算机与软件学院

[![Python](https://img.shields.io/badge/Python-%3E%3D3.10-blue.svg)](https://www.python.org/)
[![Base](https://img.shields.io/badge/Built%20on-HippoRAG2-2ea44f.svg)](https://github.com/OSU-NLP-Group/HippoRAG)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**简体中文** | [English](README_en.md)

</div>

---

## 📖 简介

**RiskWalk-RAG**（Cost-Sensitive Risk-Gated Residual Walk RAG）是一种在不改动底层离线知识图谱索引的前提下，面向多跳问答的选择性后验修复方法。针对单步图检索难以补救中间证据断点、全量多轮迭代检索开销过高的问题，方法围绕两项核心算法机制构建修复闭环：

1. **代价敏感的证据—不确定性联合风险门控**：在零额外 LLM 推理调用条件下，融合词元对数概率不确定性 $u(a_0)$、跨语言连续语义证据支撑度 $s_{\mathrm{evid}}(a_0,\mathcal{C}_0)$ 与结构完整性先验 $v_{\mathrm{struct}}$，按贝叶斯最小期望风险准则 $\hat{P}(y=1\mid\mathbf{z}) > \tau^*(\lambda)=\frac{\lambda}{1+\lambda}$ 决定是否早停（抽取式场景支持结合词面规则作为安全兜底）。
2. **依赖 DAG 拓扑前沿引导的在线残差 PPR 图重游走**：将多跳子问题显式建模为推理依赖有向无环图 $G_Q=(V_Q,E_Q)$，以确定性图遍历推导阻塞传播与拓扑前沿断点 $v^*$，提取已解父节点实体锚点集合 $\mathcal{E}_{\mathrm{anchor}}^{(t)}=\bigcup_{u\in\mathrm{Pa}(v^*)}\mathcal{E}(u)$ 并融合已访问段落负阻尼构造复合个性化重启向量 $\mathbf{p}^{(t)}$，在冻结图转移矩阵 $\mathbf{M}$ 上执行定向残差 PPR 重游走，末端辅以原文引句闭合校验抑制过度修正。

## 📊 论文主实验结果（三库各 1,000 题，统一本地 9B 模型栈，逐题等段落预算 $K_q$）

| 方法 | HotpotQA EM / F1 | 2Wiki EM / F1 | MuSiQue EM / F1 | Calls/EM (Hotpot / 2Wiki / MuSiQue) |
|---|---:|---:|---:|---:|
| HippoRAG2 (Match) | 55.90 / 72.80 | 58.00 / 65.54 | 29.10 / 37.87 | 1.79 / 1.72 / 3.44 |
| PropRAG | 54.10 / 68.69 | 49.80 / 58.81 | 25.20 / 37.27 | 1.85 / 2.01 / 3.97 |
| SDRAG | 47.90 / 62.70 | 55.90 / 64.08 | 24.70 / 32.49 | 15.46 / 13.28 / 30.91 |
| S2G-RAG | 59.20 / 74.95 | 57.30 / 65.60 | 35.70 / 48.25 | 8.53 / 10.67 / 22.91 |
| **RiskWalk-RAG (本文)** | **60.10 / 76.58** | **66.10 / 75.03** | **38.10 / 49.01** | **2.51 / 3.14 / 9.20** |

- 相比等预算 HippoRAG2 (Match)，EM 分别提升 **+4.20、+8.10、+9.00 个百分点**（10,000 次配对自助法 Holm 校正后均 $p<0.001$）。
- 相比多步迭代基线 SDRAG 与 S2G-RAG，Calls/EM 分别降低 **70.2%–83.8%** 与 **59.8%–70.6%**；在无词面兜底的高效模式（$\lambda=2$）下，Calls/EM 可进一步降至 **2.12 / 2.52 / 7.58**。

## 🚀 安装与使用

```bash
git clone https://github.com/yuxuelian/RiskWalk-RAG.git
cd RiskWalk-RAG
conda create -n riskwalk-rag python=3.10 -y
conda activate riskwalk-rag
pip install -e .
```

核心模块源码位置：
- `src/hipporag/egr_gate.py`：代价敏感联合风险门控（`decide_cost_sensitive`）
- `src/hipporag/egr_dag.py`：推理依赖 DAG 构建与确定性拓扑前沿断点推导（`build_dependency_dag`、`propagate_blocked_and_frontier`）
- `src/hipporag/HippoRAG.py`：锚点驱动在线残差 PPR 重游走（`retrieve_anchor_residual_ppr`）
- `src/hipporag/egr_chain.py` / `egr_adapter.py` / `egr_verifier.py`：修复闭环与引句闭合校验
- `experiment/experiment_script/`：全量评测、离线评分、配对统计与 2×2 严格单变量消融脚本
