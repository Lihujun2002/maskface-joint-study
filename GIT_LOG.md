# Git 提交记录快照（GIT_LOG）

- 仓库：https://github.com/Lihujun2002/maskface-joint-study
- 分支：`main`（本地导出分支 `master`，已推送至远程 `main`）
- 提交总数：5
- 本文件由 `git log` 自动导出，便于未安装 Git 的环境直接查看；完整版本历史保存在 `.git/` 目录，可在装有 Git 的环境运行 `git log --oneline` 复核。

## 提交一览

| # | 提交哈希 | 时间 | 作者 | 说明 | 变更规模 |
|---|---------|------|------|------|---------|
| 1 | `b22e6a4` | 2026-11-30 21:29:06 | Lihujun2002 | chore: 初始化仓库结构、忽略规则与依赖清单 | 6 个文件；6 files changed, 157 insertions(+) |
| 2 | `07cb7b7` | 2026-11-30 21:29:11 | Lihujun2002 | feat: 引入 maskface 源码（公共 CLI、数据构造、训练、评估与演示模块） | 92 个文件；92 files changed, 12632 insertions(+) |
| 3 | `2652e71` | 2026-11-30 21:29:15 | Lihujun2002 | feat: 引入实验配置、pytest 测试、第三方许可与数据资产清单 | 29 个文件；29 files changed, 7671 insertions(+) |
| 4 | `697942a` | 2026-11-30 21:29:21 | Lihujun2002 | data: 归档 5 变体 × 3 种子实验结果（评估记录、训练日志、汇总指标与统计结论） | 94 个文件；94 files changed, 32820 insertions(+) |
| 5 | `cc386f2` | 2026-11-30 21:29:24 | Lihujun2002 | docs: 补充环境配置、运行入口、随机种子与结果目录说明 | 3 个文件；3 files changed, 496 insertions(+) |

## 各提交变更文件

### 1. `b22e6a4` — chore: 初始化仓库结构、忽略规则与依赖清单

- 完整哈希：`b22e6a42585c072d4b40ad1bc58dac2208ade94e`
- 时间：2026-11-30 21:29:06
- 作者：Lihujun2002 <lihujun2002@users.noreply.github.com>
- 变更：6 files changed, 157 insertions(+)

变更文件：

- `.gitignore`
- `pyproject.toml`
- `requirements-delivery.txt`
- `requirements-local.lock.txt`
- `requirements-research.txt`
- `requirements.txt`

### 2. `07cb7b7` — feat: 引入 maskface 源码（公共 CLI、数据构造、训练、评估与演示模块）

- 完整哈希：`07cb7b78f3c82f6bd040e0e9bd381b6c4b6b3d88`
- 时间：2026-11-30 21:29:11
- 作者：Lihujun2002 <lihujun2002@users.noreply.github.com>
- 变更：92 files changed, 12632 insertions(+)

变更文件：

- `maskface/__init__.py`
- `maskface/__main__.py`
- `maskface/common.py`
- `maskface/data.py`
- `maskface/demo.py`
- `maskface/download.py`
- `maskface/evaluation.py`
- `maskface/joint/__init__.py`
- `maskface/joint/analysis.py`
- `maskface/joint/audit.py`
- `maskface/joint/benchmark.py`
- `maskface/joint/coverage.py`
- `maskface/joint/data.py`
- `maskface/joint/demo.py`
- `maskface/joint/demo_check.py`
- `maskface/joint/documents.py`
- `maskface/joint/engine.py`
- `maskface/joint/evaluate.py`
- `maskface/joint/external.py`
- `maskface/joint/face_cache.py`
- `maskface/joint/holdout.py`
- `maskface/joint/models.py`
- `maskface/joint/package.py`
- `maskface/joint/pdf_report.py`
- `maskface/joint/presentation.py`
- `maskface/joint/report_figures.py`
- `maskface/joint/revision_inventory.py`
- `maskface/joint/submission_report.py`
- `maskface/joint/verify_delivery.py`
- `maskface/metrics.py`
- `maskface/model.py`
- `maskface/packaging.py`
- `maskface/reporting.py`
- `maskface/research/__init__.py`
- `maskface/research/__main__.py`
- `maskface/research/assets.py`
- `maskface/research/cache.py`
- `maskface/research/checks.py`
- `maskface/research/config.py`
- `maskface/research/data.py`
- `maskface/research/delivery.py`
- `maskface/research/demo.py`
- `maskface/research/engine.py`
- `maskface/research/images.py`
- `maskface/research/local_data.py`
- `maskface/research/metrics.py`
- `maskface/research/models.py`
- `maskface/research/protocol.py`
- `maskface/research/reporting.py`
- `maskface/revision/__init__.py`
- `maskface/revision/attribution.py`
- `maskface/revision/bn_diagnostic.py`
- `maskface/revision/cache_queue.py`
- `maskface/revision/clean_pretrain.py`
- `maskface/revision/conservative_engine.py`
- `maskface/revision/data.py`
- `maskface/revision/delivery.py`
- `maskface/revision/demo.py`
- `maskface/revision/development_queue.py`
- `maskface/revision/development_review.py`
- `maskface/revision/diagnostics.py`
- `maskface/revision/document_render.py`
- `maskface/revision/engine.py`
- `maskface/revision/evaluation.py`
- `maskface/revision/fast_engine.py`
- `maskface/revision/fetch_real.py`
- `maskface/revision/figures.py`
- `maskface/revision/final_evaluation.py`
- `maskface/revision/final_protocol.py`
- `maskface/revision/final_statistics.py`
- `maskface/revision/finish_queue.py`
- `maskface/revision/formal_queue.py`
- `maskface/revision/geometry.py`
- `maskface/revision/input_audit.py`
- `maskface/revision/mixed.py`
- `maskface/revision/model_factory.py`
- `maskface/revision/models.py`
- `maskface/revision/paired_engine.py`
- `maskface/revision/paired_queue.py`
- `maskface/revision/paired_views.py`
- `maskface/revision/presentation.py`
- `maskface/revision/preview.py`
- `maskface/revision/quality.py`
- `maskface/revision/quality_v2.py`
- `maskface/revision/real_data.py`
- `maskface/revision/report_content.py`
- `maskface/revision/small_engine.py`
- `maskface/revision/tuned_engine.py`
- `maskface/revision/tuned_models.py`
- `maskface/revision/tuned_queue.py`
- `maskface/training.py`
- `maskface/vision.py`

### 3. `2652e71` — feat: 引入实验配置、pytest 测试、第三方许可与数据资产清单

- 完整哈希：`2652e71d825f84df9e5351e0999490db22de8170`
- 时间：2026-11-30 21:29:15
- 作者：Lihujun2002 <lihujun2002@users.noreply.github.com>
- 变更：29 files changed, 7671 insertions(+)

变更文件：

- `configs/a07_final_small.json`
- `configs/a07_final_speed.json`
- `configs/a07_revision_paired_v4.json`
- `configs/a07_revision_plan.json`
- `configs/a07_revision_small.json`
- `configs/a07_revision_small_v2.json`
- `configs/a07_revision_tuned_v3.json`
- `configs/cbam_local.yaml`
- `configs/cbam_local_stability_pilot.yaml`
- `configs/cbam_local_unstable_pilot.yaml`
- `configs/cbam_research.yaml`
- `configs/default.yaml`
- `configs/joint_completion.json`
- `configs/joint_diagnostics.json`
- `configs/rmfrd_geometry_decisions_v2.json`
- `configs/rmfrd_quality_decisions.json`
- `data/research/assets/MaskTheFace-LICENSE.txt`
- `data/research/assets/lfw_pairs.txt`
- `data/research/assets/sources.json`
- `"docs/A07\346\255\243\345\274\217\346\212\245\345\221\212\346\255\243\346\226\207\346\250\241\346\235\277.md"`
- `"docs/A07\347\254\254\344\270\211\346\226\271\346\235\245\346\272\220\344\270\216\345\244\215\347\224\250\350\257\264\346\230\216.md"`
- `docs/third_party_licenses/MaskTheFace-MIT.txt`
- `docs/third_party_licenses/facenet-pytorch-MIT.md`
- `docs/third_party_licenses/facenet-pytorch-MIT.txt`
- `docs/third_party_licenses/torchvision-BSD.txt`
- `tests/test_revision.py`
- `tests/test_revision_final.py`
- `tests/test_revision_paired.py`
- `tests/test_revision_tuned.py`

### 4. `697942a` — data: 归档 5 变体 × 3 种子实验结果（评估记录、训练日志、汇总指标与统计结论）

- 完整哈希：`697942ad263ee46fd7e350f215f9df14516cda26`
- 时间：2026-11-30 21:29:21
- 作者：Lihujun2002 <lihujun2002@users.noreply.github.com>
- 变更：94 files changed, 32820 insertions(+)

变更文件：

- `results/artifacts/a07_revision_v1/references_metadata_verified.json`
- `results/artifacts/joint_completion/standard_lfw/result.json`
- `results/attributes.json`
- `results/common_initialization_index.json`
- `results/common_seed_summary.csv`
- `results/conclusions.json`
- `results/configs/rmfrd_geometry_decisions_v2.json`
- `results/configs/rmfrd_quality_decisions.json`
- `results/construction_audits/06107cade244a2b1.json`
- `results/construction_audits/2e1819d1b1737f7f.json`
- `results/construction_audits/67ac2c46854f151c.json`
- `results/data/audit.json`
- `results/data/quality_audit.json`
- `results/data/quality_audit_v2.json`
- `results/data/selection.json`
- `results/data/source_audit.json`
- `results/design.json`
- `results/evaluation/ART_s2026.json`
- `results/evaluation/ART_s3407.json`
- `results/evaluation/ART_s42.json`
- `results/evaluation/AR_s2026.json`
- `results/evaluation/AR_s3407.json`
- `results/evaluation/AR_s42.json`
- `results/evaluation/AT_s2026.json`
- `results/evaluation/AT_s3407.json`
- `results/evaluation/AT_s42.json`
- `results/evaluation/A_s2026.json`
- `results/evaluation/A_s3407.json`
- `results/evaluation/A_s42.json`
- `results/evaluation/B_s2026.json`
- `results/evaluation/B_s3407.json`
- `results/evaluation/B_s42.json`
- `results/git_history.txt`
- `results/performance.csv`
- `results/restoration.csv`
- `results/results.csv`
- `results/sealed.json`
- `results/shared_preparation/common_restorer_v2/complete.json`
- `results/shared_preparation/common_restorer_v2/history.json`
- `results/shared_preparation/common_restorer_v2/specification.json`
- `results/shared_preparation/common_restorer_v3/complete.json`
- `results/shared_preparation/common_restorer_v3/history.json`
- `results/shared_preparation/common_restorer_v3/specification.json`
- `results/shared_preparation/r18_clean_refinement_s42_v2/complete.json`
- `results/shared_preparation/r18_clean_refinement_s42_v2/history.json`
- `results/shared_preparation/r18_clean_refinement_s42_v2/specification.json`
- `results/shared_preparation/r18_synthetic_warmup_s42/complete.json`
- `results/shared_preparation/r18_synthetic_warmup_s42/history.json`
- `results/shared_preparation/r18_synthetic_warmup_s42/specification.json`
- `results/training/final_fast_ART_s42/complete.json`
- `results/training/final_fast_ART_s42/history.json`
- `results/training/final_fast_ART_s42/specification.json`
- `results/training/final_fast_AR_s42/complete.json`
- `results/training/final_fast_AR_s42/history.json`
- `results/training/final_fast_AR_s42/specification.json`
- `results/training/final_fast_AT_s42/complete.json`
- `results/training/final_fast_AT_s42/history.json`
- `results/training/final_fast_AT_s42/specification.json`
- `results/training/final_fast_A_s42/complete.json`
- `results/training/final_fast_A_s42/history.json`
- `results/training/final_fast_A_s42/specification.json`
- `results/training/final_fast_B_s42/complete.json`
- `results/training/final_fast_B_s42/history.json`
- `results/training/final_fast_B_s42/specification.json`
- `results/training/formal_ART_s2026/complete.json`
- `results/training/formal_ART_s2026/history.json`
- `results/training/formal_ART_s2026/specification.json`
- `results/training/formal_ART_s3407/complete.json`
- `results/training/formal_ART_s3407/history.json`
- `results/training/formal_ART_s3407/specification.json`
- `results/training/formal_AR_s2026/complete.json`
- `results/training/formal_AR_s2026/history.json`
- `results/training/formal_AR_s2026/specification.json`
- `results/training/formal_AR_s3407/complete.json`
- `results/training/formal_AR_s3407/history.json`
- `results/training/formal_AR_s3407/specification.json`
- `results/training/formal_AT_s2026/complete.json`
- `results/training/formal_AT_s2026/history.json`
- `results/training/formal_AT_s2026/specification.json`
- `results/training/formal_AT_s3407/complete.json`
- `results/training/formal_AT_s3407/history.json`
- `results/training/formal_AT_s3407/specification.json`
- `results/training/formal_A_s2026/complete.json`
- `results/training/formal_A_s2026/history.json`
- `results/training/formal_A_s2026/specification.json`
- `results/training/formal_A_s3407/complete.json`
- `results/training/formal_A_s3407/history.json`
- `results/training/formal_A_s3407/specification.json`
- `results/training/formal_B_s2026/complete.json`
- `results/training/formal_B_s2026/history.json`
- `results/training/formal_B_s2026/specification.json`
- `results/training/formal_B_s3407/complete.json`
- `results/training/formal_B_s3407/history.json`
- `results/training/formal_B_s3407/specification.json`

### 5. `cc386f2` — docs: 补充环境配置、运行入口、随机种子与结果目录说明

- 完整哈希：`cc386f2c831f426be64413fce0ff883a5cc974c6`
- 时间：2026-11-30 21:29:24
- 作者：Lihujun2002 <lihujun2002@users.noreply.github.com>
- 变更：3 files changed, 496 insertions(+)

变更文件：

- `README.md`
- `bundle.json`
- `demo_samples.json`

