# seed=42 主批构建断点（已冻结，可恢复）

按用户 2026-12-12 22:30 指示：**论文全部改用 seed=43 批，停止建索引**。
seed=42 进度全部保留、不删除，此文件记录精确恢复点。

## 1. 为什么会有这一批

论文原 §4.1 的主实验是 seed=42（1000 题/库，语料 9819/6375/11515）。
工作树里只保留了 seed=43 的封存索引（`experiment/shared/02_indexs_seed43`），
seed=42 的索引与历史主批结果目录都不在了，因此在 `experiment/shared42/` 下重建。
seed=42 与 seed=43 题号交集为 **0/0/0**，两批不可互相替代。

## 2. 已经建成的东西（全部保留）

| 资产 | 路径 | 状态 |
| --- | --- | --- |
| seed=42 题目 | `experiment/shared42/00_1000_query/{hotpotqa,musique,two_wiki}.jsonl` | 1000 题/库，来自 `dataset_paper/sample_results/seed42_dataset/` |
| seed=42 语料投影 | `experiment/shared42/01_corpora/<ds>/corpus.jsonl` | 9819 / 11515 / 6375 段（`title\ntext`，blake2b 身份去重） |
| 运行投影 | `experiment/shared42/01_corpora/<ds>/runtime.jsonl` | 仅 `id`+`question` |
| S(q) 子问题链 | `experiment/shared42/cache-source/<ds>.jsonl` | 1000/1000/1000，本地 Qwen 离线预生成，Gold-blind |
| **two_wiki 封存索引** | `experiment/shared42/02_indexs_seed42/two_wiki/` | **SEALED**，6375 chunk，521 MB |
| hotpotqa 索引 | `experiment/shared42/02_indexs_seed42/hotpotqa/` | **未封存**：OpenIE 9819/9819 完成（307 个 part），embedding 中途停止，graph 未建，736 MB |
| musique 索引 | — | 未开始 |

`two_wiki/SEALED.json` sha256 = `1634647face0c659dd4362b4d80194b2721c45267829fc18fd792cde5e7e30f9`
语料 sha256：hotpotqa `6bdca9dc…e8c0`、musique `bd96241b…3af9`、two_wiki `880b31e8…c966`

## 3. 已经跑完的 seed=42 结果（two_wiki，5 臂 × 1000 题，含评分）

运行根：`experiment/experiment_results/dense-egr/seed42-main/two_wiki/<arm>/full/`
评分：`experiment/experiment_results/dense-egr/scored/seed42-main/two_wiki/<arm>/`

| 条件 | EM | F1 | AR@Match |
| --- | --- | --- | --- |
| dense-egr（完整） | 65.00 | 73.41 | 82.70 |
| egr（纯图 Top-5 入口） | 65.00 | 72.80 | 80.70 |
| egr-no-retrieval（去桥接） | 60.30 | 68.26 | 71.80 |
| no-verifier（去闭环校验） | 63.80 | 71.67 | 82.60 |
| original-query（原问题等预算补检索） | 63.50 | 70.89 | 78.40 |

门控（完整臂）：接管 252 / 未接管 748；未接管早停 EM 78.21%，接管子集初始 EM 0.40% →
修复后 25.79%；校验器 252 次、采纳 70、改对 17 / 改错 5；题均 K_q=7.95，LLM 1.797 次/题。
分析：`experiment/experiment_results/dense-egr/analysis/seed42-main/two_wiki/`

## 4. 恢复命令（需要时按顺序执行）

```bash
cd /home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
export DEGR_SHARED=$PWD/experiment/shared42
export DEGR_OUTPUT=$PWD/experiment/experiment_results/dense-egr
export PYTHONPATH=$PWD/src:$PWD/experiment/experiment_script

# 1) 模型栈（若已停）
cd /home/kaibo/old-2t/model-service/model-start-scripts/model-server && \
  docker compose -f models-compose.no-cache.yaml up -d qwen35-cuda0 qwen35-cuda1 \
  bge-m3-embedding-cuda0 bge-reranker-cuda1 llm-pool && cd -

# 2) hotpotqa：从 checkpoint 续建（OpenIE 已完成，只会重跑 embedding/graph/smoke/seal）
conda run --no-capture-output -n hippo-rag python experiment/experiment_script/01_build_index_cost.py \
  --dataset hotpotqa --index-root experiment/shared42/02_indexs_seed42 \
  --reference-sealed experiment/shared42/02_indexs_ref/SEALED.json \
  --openie-workers 9 --run-id seed42-build-v1

# 3) musique 全新构建（约 3.5–4 h）
conda run --no-capture-output -n hippo-rag python experiment/experiment_script/01_build_index_cost.py \
  --dataset musique --index-root experiment/shared42/02_indexs_seed42 \
  --reference-sealed experiment/shared42/02_indexs_ref/SEALED.json \
  --openie-workers 9 --run-id seed42-build-v1

# 4) 剩余臂（hotpotqa / musique；锁保证同时只跑一个臂）
bash experiment/run/wait_and_run.sh hotpotqa dense-egr egr egr-no-retrieval no-verifier original-query
bash experiment/run/wait_and_run.sh musique  dense-egr egr egr-no-retrieval no-verifier original-query

# 5) 汇总
python experiment/experiment_script/09_analysis_tables.py --name seed42-main
python experiment/experiment_script/11_emit_paper_tables.py --name seed42-main
```

`01_build_index_cost.py` 按批 checkpoint：OpenIE 每 32 chunk 落一个 `checkpoints/openie/part-*.jsonl`，
`checkpoints/state.json` 记录 openie/embeddings/graph 三个阶段是否完成，重复执行同一命令即为断点续跑。

## 5. 停止时的现场（2026-12-12 22:30）

- `experiment/run/build_seed42_indices.sh`（two_wiki → hotpotqa → musique 串行驱动）已被终止。
- `experiment/run/wait_and_run.sh`（hotpotqa/musique 的 5 臂排队）已被终止，未消耗任何 GPU。
- 无 python 构建/运行进程残留；GPU 仅被 vLLM 服务占用。
- 磁盘：`/home/kaibo/old-2t` 曾因 USB 硬盘 I/O 错误进入 emergency_ro 并重启过一次，
  现挂载为 `rw,noatime`；构建均按批 checkpoint，崩溃最多损失一个批次。

## 6. 改用 seed=43 之后的去向

论文主批改为 seed=43（`experiment/shared/02_indexs_seed43`，已封存，无需重建）。
本目录（`shared42/`）与上述结果不建议删除：它们是与论文原 seed=42 口径唯一可核验的对照留证。
