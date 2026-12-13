# seed=43 全量实验报告（论文数据来源）

本文件记录 `manuscript-zh.tex` 中表 2–7 与摘要数字的**唯一来源**：全部条件都在本机
统一本地模型栈、同一 `seed=43` 题序、同一逐题等段落预算 $K_q$ 下重跑，未使用任何历史归档数值。
复算命令见本文末。

## 1. 范围

- 数据集：HotpotQA (distractor validation)、2WikiMultiHopQA (dev)、MuSiQue (answerable v1.0 dev)。
- 题序：`seed=43`，各 1000 题，唯一批次；三库题号互不相交。
- 语料：该 1000 题上下文投影去重，**9756 / 6327 / 11562** 个文本块。
- 索引：`experiment/shared/02_indexs_seed43/{hotpotqa,two_wiki,musique}`（既有封存索引，**未重建**）。
- 子问题链 $\mathcal{S}(q)$：本地 Qwen 离线预生成，每批每题恰好一次，全条件共用同一份。
- 模型栈：Qwen3.5-9B-AWQ-4bit(:9999 llm-pool)、bge-m3(:12001)、bge-reranker-v2-m3(:12002)；全流程 loopback，无外部 API。

## 2. 27 个条件矩阵

本方法 6 个配置 × 3 库 = 18；外部基线 3 方法 × 3 库 = 9。

| 配置 | 语义 |
| --- | --- |
| `dense-egr` | 完整 GatedBridge-RAG |
| `egr` | 纯图 Top-5 入口（去稠密入口） |
| `egr-no-retrieval` | 去除桥接检索（保留门控与校验） |
| `no-verifier` | 去除闭环校验 |
| `original-query` | 原问题等预算补检索（替换断点种子） |
| `dense` | HippoRAG2 (Match)：同预算稠密入口、无修复 |
| SDRAG / PropRAG / S2G-RAG | 各自原生控制流，仅把交给 QA 的段落裁剪为 $K_q$ |

## 3. 本方法 18 个条件的实测结果（%）

| 数据集 | 配置 | EM | F1 | R@Match | AR@Match | 接管率 | K_q | LLM 调用/题 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | dense-egr | 60.10 | 76.40 | 97.15 | 94.40 | 12.6 | 7.25 | 1.23 |
| hotpotqa | egr | 59.10 | 75.54 | 93.60 | 87.70 | 17.6 | 5.37 | 1.40 |
| hotpotqa | egr-no-retrieval | 55.60 | 71.17 | 90.05 | 81.00 | 17.5 | 5.00 | 1.22 |
| hotpotqa | no-verifier | 60.10 | 76.30 | 97.05 | 94.20 | 12.6 | 7.25 | 1.08 |
| hotpotqa | original-query | 58.10 | 74.62 | 95.75 | 91.60 | 12.8 | 7.28 | 1.28 |
| hotpotqa | dense (HippoRAG2 Match) | 55.90 | 72.80 | 95.65 | 91.40 | 0.0 | 7.09 | 1.00 |
| two_wiki | dense-egr | 63.50 | 72.96 | 94.03 | 82.80 | 24.6 | 8.03 | 1.54 |
| two_wiki | egr | 62.50 | 72.12 | 91.85 | 79.30 | 30.0 | 5.58 | 1.68 |
| two_wiki | egr-no-retrieval | 59.90 | 67.74 | 86.55 | 69.00 | 28.8 | 5.00 | 1.35 |
| two_wiki | no-verifier | 63.10 | 71.97 | 94.20 | 83.10 | 24.9 | 8.05 | 1.25 |
| two_wiki | original-query | 62.50 | 70.77 | 90.90 | 76.50 | 25.1 | 8.02 | 1.58 |
| two_wiki | dense (HippoRAG2 Match) | 58.00 | 65.54 | 90.60 | 75.90 | 0.0 | 7.58 | 1.00 |
| musique | dense-egr | 37.90 | 49.05 | 77.28 | 51.80 | 48.3 | 8.94 | 2.53 |
| musique | egr | 35.90 | 46.26 | 71.11 | 44.30 | 54.5 | 6.65 | 2.70 |
| musique | egr-no-retrieval | 27.70 | 38.08 | 61.05 | 30.80 | 55.2 | 5.00 | 1.82 |
| musique | no-verifier | 33.80 | 43.36 | 77.04 | 51.60 | 48.7 | 8.95 | 1.80 |
| musique | original-query | 33.40 | 44.44 | 72.56 | 44.50 | 48.4 | 8.90 | 2.58 |
| musique | dense (HippoRAG2 Match) | 29.10 | 37.87 | 70.89 | 42.40 | 0.0 | 7.61 | 1.00 |

## 4. 9 个外部基线（%）

| 方法 | HotpotQA EM/F1/Calls | 2Wiki EM/F1/Calls | MuSiQue EM/F1/Calls |
| --- | --- | --- | --- |
| PropRAG | 54.10 / 68.69 / 1.00 | 49.80 / 58.81 / 1.00 | 25.20 / 37.27 / 1.00 |
| SDRAG | 47.90 / 62.70 / 7.40 | 55.90 / 64.08 / 7.42 | 24.70 / 32.49 / 7.63 |
| S2G-RAG | 59.20 / 74.95 / 5.05 | 57.30 / 65.60 / 6.11 | 35.70 / 48.25 / 8.18 |

S2G-RAG 交付的证据 id 是其自有语料清单编号（sha256），用 `12_score_external_run.py --passage-ids <S2G corpus>/passages.jsonl` 按 `chunk_id(title, text)` 映射回语料块编号后即可计算 R@Match/AR@Match，三库映射后 `evidence_id_space=corpus_chunk_ids`：HotpotQA 96.85/93.90、2Wiki 93.27/85.60、MuSiQue 75.92/48.00。

## 5. 门控与校验器（完整臂，统一 $\mathcal{C}_0$）

| 数据集 | 接管 | 未接管 | 未接管早停 EM | 接管子集初始 EM | 接管子集修复后 EM | 校验请求 | 采纳 | 改对 | 改错 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HotpotQA | 126 | 874 | 64.42 | 0.79 | 30.16 | 126 | 35 | 7 | 2 |
| 2Wiki | 246 | 754 | 76.53 | 0.41 | 23.58 | 246 | 69 | 18 | 4 |
| MuSiQue | 483 | 517 | 55.90 | 0.21 | 18.63 | 483 | 178 | 28 | 5 |

## 6. 主要结论与边界（按实测，不按预期）

1. 完整方法在三个库上的 EM/F1 均最高；相对 HippoRAG2 (Match) 提升 4.20/5.50/8.80 个百分点，
   配对自助法 + Holm 校正后均 $p<0.001$。
2. 相对 SDRAG 与 PropRAG 三个库均显著；相对 S2G-RAG 仅 2Wiki 显著（+6.20），
   HotpotQA (+0.90) 与 MuSiQue (+2.20) 为正向但不显著 —— 论文正文与摘要已如实写明。
3. 断点桥接是主要增益来源（去桥接在三个库均显著回落）；闭环校验的收益集中在 MuSiQue
   （−4.10，$p=0.0018$），在 HotpotQA 上持平、2Wiki 上 −0.40（不显著）。
4. 稠密入口（`egr` → `dense-egr`）+1.00/+1.00/+2.00，仅 MuSiQue 边缘接近显著，属辅助增强。
5. 成本：题均 LLM 调用 1.23–2.53 次，Calls/1%EM 2.04–6.67，较 SDRAG 降 78.4%–86.8%、
   较 S2G-RAG 降 70.9%–77.2%。

## 7. 复算与复现

```bash
cd /home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
export DEGR_SHARED=$PWD/experiment/shared
export DEGR_OUTPUT=$PWD/experiment/experiment_results/dense-egr
export PYTHONPATH=$PWD/src:$PWD/experiment/experiment_script

# 1) 子问题链（幂等）
bash experiment/run/decompose_seed43.sh hotpotqa two_wiki musique
# 2) 主实验 + 基线（dataset-major，flock 串行，逐题断点续跑）
bash experiment/run/seed43_final_chain.sh
# 3) 汇总
python experiment/experiment_script/09_analysis_tables.py --name seed43-main \
  --arms dense-egr egr egr-no-retrieval no-verifier original-query dense \
  --gold-template 'experiment/shared/00_1000_query/{dataset}.official_gold_evidence.jsonl'
python experiment/experiment_script/13_paired_stats.py --name seed43-main
python experiment/experiment_script/11_emit_paper_tables.py --name seed43-main
python experiment/experiment_script/10_case_study.py --name seed43-main --dataset two_wiki \
  --plan-source experiment/shared43-run/two_wiki.cache.jsonl
```

产物目录：
- 运行：`experiment/experiment_results/dense-egr/seed43-main/<ds>/<arm>/full/`
- 评分：`experiment/experiment_results/dense-egr/scored/seed43-main/<ds>/<arm>/`
- 分析：`experiment/experiment_results/dense-egr/analysis/seed43-main/`
  （`table.json`、`paired-statistics.{json,md}`、`case-study-*.json`、`<cond>-<ds>.json`）
- 论文表格：`experiment/experiment_results/dense-egr/analysis/paper-tables.md`
- 外部基线原始运行：
  `baseline/SDRAG|PropRAG|S2G-RAG/experiment/experiment_results/seed43-aligned-v1/<ds>/`

## 8. 基线适配说明（只改路径与计量，不改方法）

| 基线 | 改动 | 依据 |
| --- | --- | --- |
| SDRAG | 新增 `SDRAG_SHARED`/`SDRAG_INDEX_STEM` 路径开关；重写缺失的 `cost_meter.py`（HTTP 计量）；允许同一输出根断点续跑 | 原脚本硬编码已失效的绝对路径与缺失模块，无法启动 |
| PropRAG | 新增 `PR_INDEX_ROOT`/`PR_QUERY_ROOT`/`PR_SOURCE_ROOT`；命题索引由既有 seed43 OpenIE 纯 CPU 派生（无 LLM 抽取） | 其索引是自有命题结构，不能直接用 HippoRAG 图 |
| S2G-RAG | 新增 `S2G_SHARED`；seed43 的 BM25+dense 索引（434 次嵌入调用，无 LLM 抽取）；Java 25 运行 Lucene；补齐 `cost_meter`；统一 Qwen judge 与 bge-m3/bge-reranker | 原 `shared` 为 seed42 语料；默认 Java 8 与 Lucene 9 不兼容 |

三者的控制流、提示词、停止规则均未改动，仅把交付给最终 QA 的段落裁剪为 $K_q$。
