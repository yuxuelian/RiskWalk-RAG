# seed=43 全量实验：最终状态

> 本文件替代早前的 `seed42-rerun-status.md` 阶段记录。当前论文（`BG-HippoRAG2-sage/manuscript-zh.tex`）
> 的全部结果表与摘要数字都来自 **seed=43 单一批次**，明细见 `docs/seed43-experiment-report.md`。

## 已完成

| 项目 | 数量 | 证据 |
| --- | --- | --- |
| 本方法配置 × 数据集 | 6 × 3 = 18 | `experiment/experiment_results/dense-egr/seed43-main/<ds>/<arm>/full/run-manifest.json`（均 `status=complete`, 1000 items） |
| 外部基线 × 数据集 | 3 × 3 = 9 | `baseline/{SDRAG,PropRAG,S2G-RAG}/experiment/experiment_results/seed43-aligned-v1/<ds>/`（均 complete, 1000 items） |
| 离线评分 | 18 | `experiment/experiment_results/dense-egr/scored/seed43-main/<ds>/<arm>/summary.json` |
| 汇总分析 | 18 + 9 | `experiment/experiment_results/dense-egr/analysis/seed43-main/table.json` 与 `<cond>-<ds>.json` |
| 配对统计 | 12 主检验 + 12 消融检验 | `analysis/seed43-main/paired-statistics.{json,md}`（Holm 校正） |
| 实例分析 | 1（2Wiki） | `analysis/seed43-main/case-study-two_wiki.json` |
| 论文回填 | 表 2–7 + 中英文摘要 + 贡献点 + 结论 | `manuscript-zh.tex`，`latexmk -xelatex` 通过（10 页，无未定义引用） |

## 索引使用情况（未重建论文索引）

- 论文主索引：`experiment/shared/02_indexs_seed43/{hotpotqa,two_wiki,musique}`（既有封存，只读）。
- 基线自有索引（用户批准的小构建，与论文索引无关）：
  - PropRAG 命题索引：由既有 seed43 OpenIE 纯 CPU 派生，无 LLM 抽取；
  - S2G-RAG BM25+dense 索引：434 次嵌入调用，无 LLM 抽取，已封存（24 文件/库）。
- seed=42 批次已冻结：构建断点与恢复步骤见 `docs/seed42-build-checkpoint.md`（未删除，可恢复）。

## 关键结论（按实测）

- EM/F1 三库均第一：60.10/76.40、63.50/72.96、37.90/49.05。
- 相对 HippoRAG2 (Match)：+4.20 / +5.50 / +8.80 pp，Holm 后 $p<0.001$。
- 相对 S2G-RAG：+0.90（$p$=0.42）/ +6.20（$p<0.001$）/ +2.20（$p$=0.145）。
- 成本：LLM 调用 1.23–2.53 次/题；Calls/1%EM 较 SDRAG 降 78.4%–86.8%，较 S2G-RAG 降 70.9%–77.2%。
- 消融：断点桥接三库均显著；闭环校验仅在 MuSiQue 显著（−4.10，$p$=0.0018）；稠密入口为辅助增强。

## 仍需人工处理（非实验项）

- 论文头部作者、单位、基金项目编号；
- 投稿前如需附加材料，可直接引用 `experiment/experiment_results/dense-egr/analysis/paper-tables.md`。
