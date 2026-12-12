# 交接文档：BG-HippoRAG2 · rag_2026 创新点证伪与正刊路线（2026-12-11，2026-12-12 更新）

> 交接对象：接手本项目的开发 Agent。
> 一句话现状：**创新提案 `rag_2026.md` 已被 7 轮 seed43 受控实验彻底证伪（含最后的桥接混合补召）；蓝图一已就地否决，正式转入路径 C（极简机制 + 深度边界实证）正刊重构。报告已写到第十一节（312 行）。**实验已封板**：全部 GPU 服务已停止，不再启动任何推理服务；下一步只有写稿。**

> **2026-12-12 更新摘要**：① 补完桥接并集口径（三库）→ 混合补召天花板 +0/+1/+2 题 → 蓝图一证伪；② 语义门控反转表补齐**全量 1000 题**（`semantic_gate_full1000_*.json`）并做 40 题独立复核（κ=0.486，判官零误判、召回 54.2% ⇒ 反转表是保守下界）；③ 发现 **EM 噪声双向污染**（精确率 0.979–0.993 → 语义口径 0.767–0.888），已列为投稿必改项；④ 修正报告第八节误用 v1 数字的问题；⑤ **GPU 全部停止，实验封板**。

---

## 1. 任务背景

- 原提案：`BG-HippoRAG2-sage/rag_2026.md`（"互补狄利克雷边界扩散"：Taboo-Boundary PPR + 内闭预解式泄漏审计 ρ_leak/κ_min，用于多跳 RAG 的修复触发与检索增强）。
- 任务性质：**先低成本证伪，再决定是否投入全量实验/写论文**。所有验证都在 seed43、每数据集前 100 题上进行。
- 用户核心诉求：快速止损、数据驱动、每个新机制先 3 分钟级小样本验真再谈论文；重视 10 线程并行、表格化输出、简洁中文回复。

## 2. 关键路径与环境

### 2.1 目录（全部在 `/home/kaibo/old-2t/all-paper/BG-HippoRAG2/` 下）

| 路径 | 内容 |
| :--- | :--- |
| `BG-HippoRAG2-code/` | 代码主仓（git 分支 `bg-hipporag2`），实验脚本与报告都在这里 |
| `BG-HippoRAG2-sage/rag_2026.md` | 被证伪的原提案文档 |
| `BG-HippoRAG2-code/experiment/shared/02_indexs_seed43/{two_wiki,hotpotqa,musique}` | **已封存索引**（SEALED.json 校验通过，勿动、勿重建） |
| `BG-HippoRAG2-code/experiment/shared/02_indexs_ref/` | 嵌入身份清单（bge-m3 @12001, openai provider）——加载只读索引时 preflight 需要它 |
| `BG-HippoRAG2-code/experiment/shared/00_1000_query/`、`01_corpora/` | seed43 题目与 gold-free 语料投影 |
| `BG-HippoRAG2-code/experiment/experiment_results/dense-egr/rag2026-falsification/` | 全部结果 JSON + QA LLM 缓存 `llm_cache/{dataset}` |
| `BG-HippoRAG2-code/docs/rag2026-falsification-report.md` | 证伪报告（**已写到第九节，第十节未写**） |

### 2.2 运行环境

- Python：**只能用 `conda run -n hippo-rag`**（本机政策：禁 venv）。
- 环境变量（每次跑脚本前 export）：
  ```bash
  cd /home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
  export DEGR_SHARED=$PWD/experiment/shared
  export DEGR_OUTPUT=$PWD/experiment/experiment_results/dense-egr
  export PYTHONPATH=$PWD/src:$PWD/experiment/experiment_script
  ```
- 模型服务（docker compose，定义在 `/home/kaibo/old-2t/model-service/model-start-scripts/model-server/models-compose.no-cache.yaml`）：
  - Qwen3.5-9B-AWQ-4bit：GPU0 端口 12030 / GPU1 端口 12031（QA/OpenIE 生成用）
  - llm-pool：9999；bge-m3 嵌入：12001；bge-reranker-v2-m3：12002
  - **当前状态（2026-12-12 实测）**：GPU0 已由用户释放。以下容器正在跑：`vllm-qwen35-9b-awq-4bit-cuda0`（:12030）、`vllm-qwen35-9b-awq-4bit-cuda1`（:12031）、`llm-pool`（127.0.0.1:9999）、`bge-m3-gpu1`（:12001）。显存占用 GPU0 ≈14.6/20.5GB，GPU1 ≈12.5/16.4GB。
  - 拉起命令：`cd /home/kaibo/old-2t/model-service/model-start-scripts/model-server && docker compose -f models-compose.no-cache.yaml up -d qwen35-cuda0 qwen35-cuda1 llm-pool`（`llm-pool` 依赖两个 cuda 节点 healthy，约 4 分钟）。脚本一律连 `http://127.0.0.1:9999/v1`。
- 硬件：GPU0=RTX3080 20GB（当前被占），GPU1=RTX4060Ti 16GB（空闲，可用）。

### 2.3 脚本清单（`experiment/experiment_script/`，均未提交 git）

| 脚本 | 作用 | 状态 |
| :--- | :--- | :--- |
| `verify_rag_2026_falsification.py` | 机制一（ρ_leak/κ_min AUROC）+ 机制二（Taboo-PPR） | ✅ 完成 |
| `verify_rag_2026_alternatives.py` | reranker 门控 + frontier-shift PPR | ✅ 完成 |
| `verify_anchor_adaptive_damping.py` | MuSiQue 100 题配对消融（含可复用函数 `extract_bridge_anchor`、`f1_score`） | ✅ 完成 |
| `verify_harsanyi_synergy_gate.py` | 生成侧 Harsanyi 协同 + min-margin（v2 修过 BPE 切片 bug） | ✅ 完成 |
| `run_path_a_diagnostics.py` | 语义门控召回 + MuSiQue 5 桶解剖（含可复用 `make_rag`） | ✅ 完成 |
| `verify_bridge_hybrid_recall.py` | 桥接混合补召·端到端 QA 版 | ⚠️ **太慢（>30min），已 kill，未完成** |
| `verify_bridge_hybrid_recall_fast.py` | 桥接混合补召·纯检索版（10 线程，含并集上限口径 + per-question 落盘 + anchor 缓存；输出名按数据集后缀区分，musique 无后缀） | ✅ 完成（已定案） |
| `verify_semantic_gate_full1000.py` | 语义门控反转表·全量 1000 题版（初始检索+门控+事后语义复判，逐题落盘供算 κ） | ✅ 完成（已封板） |

脚本间复用关系：fast 版 import 了 `verify_anchor_adaptive_damping.extract_bridge_anchor`（**需要 LLM 服务**，当前卡点）；`run_path_a_diagnostics.make_rag` 和 `verify_rag_2026_falsification` 的 `load_questions_and_answers/load_gold_titles/exact_match/doc_title/compute_auroc` 也被多处 import。

## 3. 已完成：七轮证伪总账（全部 seed43，前 100 题）

| # | 方向 | 核心结果 | 判定 |
| :--- | :--- | :--- | :--- |
| 1 | 图流泄漏审计 ρ_leak/κ_min（`summary.json`） | 三库 AUROC 0.39–0.59 | ❌ 证伪 |
| 2 | Taboo-Boundary PPR（`summary_m2.json`） | Hit@30 ±0.0pp；two_wiki hit3 −7.4pp、hotpotqa hit10 −5.3pp | ❌ 证伪 |
| 3 | 交叉编码器 Reranker 门控（`summary_alternatives.json`） | hotpotqa AUROC 0.438（被强词面干扰段反向误导） | ❌ 证伪 |
| 4 | Frontier-shift PPR | musique hit30 67.3→40.4 | ❌ 证伪 |
| 5 | 断点重锚定+自适应阻尼 α0.7 配对 100 题（`anchor_adaptive_damping_musique.json`） | EM 32.0% vs 基线修复 33.0%，4 胜 5 负 | ❌ 证伪 |
| 6 | 生成侧 Harsanyi 协同（v2，`harsanyi_synergy_gate_v2.json`） | two_wiki AUROC 0.158 跨库符号翻转；P≥0.85 区间召回 0% | ❌ 证伪 |
| 7 | 桥接混合补召·纯检索（`bridge_hybrid_recall_retrieval_only.json`，46 题） | graph hit3/10/30 = 0.522/0.630/0.696，全面 ≥ dense/bm25/RRF；并集上限仅 +2 题（+4.3pp），26.1% 缺失 gold 三源 Top-30 全不可达 | ❌ 证伪（见 §4） |

另外两个**非证伪类的关键发现**（后续论文的核心资产）：

1. **EM 噪声幻觉**：hotpotqa 词面放行但 EM=0 的样本里 ~74–85% 是"证据全齐、推理正确、仅字符串别名/头衔差异"的假错题。三库**语义门控召回率**：two_wiki 88.6% / hotpotqa 66.7%（严格 EM 仅 41.3%）/ musique 78.1%；该 100 题切片门控 EM 精确率 100%（全量 1000 题 EM 口径 0.979–0.993、语义口径 0.767–0.888）。→ 原稿最大软肋（表 3 门控召回 0.325）可反转为亮点。
2. **MuSiQue 失败池 5 桶解剖**（触发 55 题、修复后 EM=0 共 46 题）：**桶 C（缺失 Gold 未进原生 Top-30）= 50.0%（23 题，绝对主出血点）**、桶 B（证据全齐但答错）21.7%、桶 A（EM 格式假错）19.6%、桶 D（Top-30 内但没进 Top-3）8.7%、桶 E 0。

## 4. 桥接混合补召实验：已定案（❌ 蓝图一证伪）

**目的**：检验"仅在桥接阶段按需触发 dense/BM25 混合补召"能否救桶 C（占 MuSiQue 失败 50%）。

**结果**（`bridge_hybrid_recall_retrieval_only.json`，46 题缺失-gold 子集，43.1s，10 线程）：

| 策略 | hit3 | hit10 | hit30 |
| :--- | :---: | :---: | :---: |
| graph（原生 HippoRAG2） | **0.522** | **0.630** | **0.696** |
| dense | 0.500 | 0.565 | 0.652 |
| bm25 | 0.435 | 0.522 | 0.587 |
| rrf_gd | 0.543 | 0.587 | 0.630 |
| rrf_gdb | 0.500 | 0.587 | 0.630 |
| union_gd（交错） | 0.522 | 0.609 | 0.674 |
| union_gdb（交错） | 0.543 | 0.609 | 0.696 |

**并集集合覆盖率（纯召回上限）**：graph∪dense = any 0.717 / all 0.283（+1 题 vs graph 0.696）；graph∪dense∪bm25 = any 0.739 / all 0.304（+2 题），但候选池要 55.8 段。
**逐题归因（46 题）**：graph top30 已覆盖 32 题；仅 dense 能救 1 题；仅 bm25 能救 1 题；**三源 top30 全不覆盖 12 题（26.1%，结构性不可达）**。

**裁定**：混合补召物理天花板 = +4.3pp 且需 11 倍注入槽位；有序注入 Top-3/10 时全部 ≤ 原生图检索。→ **蓝图一否决，转路径 C**。

**工程要点**：`extract_bridge_anchor` 结果已按 question sha1 缓存到 `llm_cache/bridge_anchor_{dataset}.json`；逐题候选/缺失 gold 落盘到 `bridge_hybrid_recall_per_question.json`。
**噪声底**：bridge query 由 LLM 生成，temperature=0 跨运行仍漂移，graph hit30 两次运行 0.652 vs 0.696（±2 题 = ±4.3pp）；小于该幅度的差异不要当信号。

## 5. 待办事项（按优先级）

0. **[已完成] 投稿前口径修正**：主表/摘要的"精确率 99.2%–100%"原是 **EM 口径**；终稿已改为双口径"严格 EM 97.9%–99.3% / 语义核验 76.7%–88.8%"（见报告 §11.3），并在 5.4 节说明这是 EM 噪声的对称污染。
   - **[已完成·2026-12-12] 表 4 / 表 7 口径零残差分解**：两表差异 **不是**索引/代码版本漂移，而是（a）样本不同（seed=42 vs seed=43，三库题号交集 **0/0/0**）+（b）上下文预算不同（Match $K_q$ 题均 7.35/8.01/9.06 段 vs 原生 Top-5 恒 5 段）。总 EM 差 −4.10/−8.80/−6.80 pp 可零残差分解为样本效应（−1.50/−1.10/−3.80 pp）+ 上下文预算效应（−2.60/−7.70/−3.00 pp）；门控 `egr_gate.decide`（单次提交 `2e65a9d` 冻结）与 EM 归一化函数两批逐字相同。正文/表注**禁用“版本漂移”表述**。
1. **[下一步·写稿] 路径 C 正刊重构**：以"极简机制 + 深度边界实证"成文，三大核心资产：
   - 语义门控召回反转表（strict EM 41.3% → semantic 66.7%，该切片门控 EM 精确率 100%；全量双口径 0.979–0.993 / 0.767–0.888）；
   - 桶 C 天花板分析（Bridge 阶段图检索 50% 天花板 + 三源不可达 26.1% 的结构性证据）；
   - 7 轮证伪 + 跨库符号翻转（Harsanyi two_wiki 0.158 vs hotpotqa 0.487）的失败教训。
2. **[可选] 补 MusiQue→三库外推**：若审稿需要，可把桥接并集口径在 two_wiki/hotpotqa 各跑一遍（脚本已泛化，`--dataset` 即可，需 LLM 服务在）。
3. **[已完成] 报告第十/十一节**：`docs/rag2026-falsification-report.md` 已写到 312 行；`docs/paper-new-sections-5.4-5.5.tex` 提供可直接粘贴的 LaTeX 表格（5.4-A/B/C、5.5-A/B/C）。
4. **[已完成] git 提交**：报告 + HANDOFF + 7 个脚本已在 2026-12-12 显式路径提交。**严禁提交**：数据集、索引、嵌入、结果 JSON、LLM 缓存、日志、编译产物、worktree。

## 6. 硬性约束（违反即返工）

- **Gold 隔离**：gold 字段只允许事后评测使用，绝不能进检索/运行时决策（`decide`/桥接/补召全部 gold-blind）。
- **先验真再全量**：任何新机制先 seed43 100 题小样本验真，不达标立刻止损，不许"再调调参看看"。
- **只读封存索引**：`02_indexs_seed43/*` 只读加载；加载时报 `StateConsistencyError: OpenIE provenance` 是脚本 config 与建库 config 不一致导致——对照 `verify_rag_2026_falsification.py` 里的 `BaseConfig` 对齐（response_format json_object、max_new_tokens=768、openie_* 参数、llm_cache_dir），QA 前再 `response_format=None`。
- **磁盘注意**：`/dev/sdb3`（old-2t 所在盘）历史上出过 emergency_ro / I/O error；若再遇到，先停写并报告用户，勿强行写。
- Python 一律 `conda run -n hippo-rag`；回复用中文；结果出来后要**主动汇报**，不要等用户问。

## 7. 踩坑记录（别再踩）

- 加载只读封存索引 preflight 需要 `02_indexs_ref/SEALED.json`（已建好）。
- `ModuleNotFoundError: hipporag` → 忘 export PYTHONPATH。
- 金标解析：`official_gold_evidence.jsonl` 的结构是 `row["gold_evidence"]["evidence"]`（list[dict]，取 `"title"`）。
- Harsanyi 脚本 v1 有 BPE 切片 bug（prefix 以 `"Answer: "` 结尾导致首 token 被丢），v2 已修：prefix 以 `"Answer:"` 结尾，`full_prompt = prefix + " " + answer`。`harsanyi_synergy_gate.json`(v1) 数据**作废**，以 `_v2` 为准。
- `verify_bridge_hybrid_recall.py`（端到端版）串行太慢，用户明确不耐烦；一切批量实验用 `ThreadPoolExecutor(max_workers=10)`。
- vLLM 起 bge-m3 时若 GPU0 剩余显存 <0.98GB 会直接启动失败——放 GPU1（`docker run --gpus '"device=1"' -p 12001:8000 ... --gpu-memory-utilization 0.15`，镜像 `vllm/vllm-openai:v0.32.0`，模型目录 `/home/kaibo/old-2t/model-service/models/bge-m3`）。
- 无害 SyntaxWarning（Harsanyi docstring 里 `\ ` 转义）未修，不影响运行。

## 8. 结果文件速查

`experiment/experiment_results/dense-egr/rag2026-falsification/` 下：
`summary.json`（机制一）、`summary_m2.json`（机制二）、`summary_alternatives.json`（reranker+frontier）、`anchor_adaptive_damping_musique.json`（配对消融）、`harsanyi_synergy_gate_v2.json`（生成侧，v1 作废）、`path_a_diagnostics.json`（语义召回+5 桶）、`bridge_hybrid_recall_retrieval_only.json`（桥接补召，待补并集口径）。

---
*交接生成时间：2026-12-11 23:15（+08:00）。生成者：上一任开发 Agent。*