# Masked Face Recognition & Restoration Joint Study

课题 A07：**口罩遮挡条件下的人脸识别与恢复联合方法研究**。

在人脸识别基线之上引入 CBAM 区域注意力加权模块，并与人脸遮挡恢复分支、遮挡属性分支进行多任务联合训练；
在 LFW / RMFRD 划分上构造 0%–80% 共九档合成遮挡样本，辅以真实戴口罩样本验证。
本仓库包含完整源码、实验配置、训练与评估脚本，以及 3 组随机种子下的完整实验结果记录。

---

## 1. 环境配置

### 1.1 Python 与依赖
- Python 3.10 – 3.12。
- 核心依赖见 `requirements.txt`（CPU 推理与评估接口）；训练侧额外依赖见 `requirements-research.txt`；交付/报告侧依赖见 `requirements-delivery.txt`；`requirements-local.lock.txt` 为本机锁定版本快照。

```bash
# 建议虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt -r requirements-research.txt
```

### 1.2 硬件说明
- 演示与评估可在 CPU 上运行；研究线训练默认使用 CUDA，`--device` 可切换 `cpu` / `cuda`。
- 代码不依赖 dlib；人脸检测在预处理阶段完成，特征缓存可复用。

### 1.3 数据集与外部资产
仓库**不内置**原始人脸数据集与预训练骨干权重，需按对应许可自行获取：
- LFW 原图、RMFRD 真实口罩人脸；
- MaskTheFace 口罩模板（`data/research/assets/` 内附模板许可 `MaskTheFace-LICENSE.txt`）；
- 预训练 FaceNet / ResNet 骨干权重（首次运行时按配置下载或放入 `models/`）。

数据构造产物（身份划分、对齐人脸、遮挡样本、特征缓存）的生成方式见第 2.2 节；
数据构造审计与清单哈希记录在 `results/data/` 与 `results/construction_audits/`。

---

## 2. 运行入口

### 2.1 公共命令行（`maskface` 包）
```bash
python -m maskface doctor        # 环境自检：Python、torch、依赖版本、线程数
python -m maskface download      # 下载公开数据与预训练权重
python -m maskface prepare       # 身份划分、人脸对齐、生成遮挡图
python -m maskface extract       # 缓存人脸特征
python -m maskface train         # 训练轻量适配模块
python -m maskface evaluate      # 验证集选型与独立测试
python -m maskface report        # 生成结果报告与图表
python -m maskface package       # 打包代码、模型与实验成果
python -m maskface demo --port 7860   # 启动本地演示网页
```

### 2.2 数据构造脚本
| 脚本 | 职责 |
|------|------|
| `maskface/data.py` | 身份按比例划分、读取清单、合成遮挡、特征缓存、评测对生成 |
| `maskface/revision/data.py` | LFW 对齐预处理、评测对构造、训练数据集 `TrainingDataset` |
| `maskface/research/data.py` | 研究线数据准备、验证身份抽样、正负样本对构造、官方 LFW 对 |

### 2.3 训练与评估脚本
```bash
# 研究线：按配置训练单个变体与种子
python -m maskface.research --config configs/cbam_research.yaml train --variant cbam --seed 42

# 正式实验队列：按冻结 design 复用已完成任务 → 冻结模型与输入 → 最终评估 → 统计核验
python -m maskface.revision.formal_queue
python -m maskface.revision.final_statistics
python -m maskface.revision.delivery
```

各训练引擎位于 `maskface/revision/`：`small_engine.py`、`fast_engine.py`、
`paired_engine.py`、`tuned_engine.py`；评估与统计见
`maskface/revision/final_evaluation.py`、`maskface/revision/final_statistics.py`、
`maskface/revision/evaluation.py`。

### 2.4 本地演示
```bash
python -m maskface.revision.demo --bundle bundle.json
# 浏览器访问 http://127.0.0.1:7863
```

---

## 3. 随机种子与可复现性

### 3.1 种子清单
正式实验固定 **3 组独立随机种子**：`42`、`3407`、`2026`（`results/design.json` 中 `common_seeds`）。
种子覆盖以下随机环节：模型参数初始化、训练/验证/测试划分与打乱、口罩模板形变与位置扰动、训练随机增强。

### 3.2 随机性固定方式
- `maskface/common.py` 的 `seed_everything(seed, threads)` 同时固定 `random`、NumPy、PyTorch 随机状态并设定线程数；
- `stable_seed(text, seed)` 由 `seed:文本` 的 SHA-256 派生确定性子种子，用于身份级与样本级抽样；
- 数据清单、训练输入、源码文件均记录 SHA-256 哈希，冻结于 `results/design.json` 与 `results/sealed.json`。

### 3.3 统计口径
- 训练种子作为重复单元；图像对与遮挡档位不是独立重复样本。
- 配对 t 检验与区间假定种子级差值近似正态（3 个种子下该假定无法严格检验），同时报告精确符号秩检验敏感性 p 值；Holm 校正结果见 `results/conclusions.json`。

---

## 4. 仓库结构

```
masked-face-recognition/
├── README.md                     # 本文件
├── requirements*.txt             # 各侧依赖清单
├── pyproject.toml                # 包元数据与 pytest 配置
├── configs/                      # 实验配置（YAML / JSON）
├── maskface/
│   ├── common.py                 # 路径、哈希、随机种子、JSON 读写
│   ├── data.py                   # 数据构造与评测对
│   ├── training.py               # 轻量模块训练
│   ├── evaluation.py              # 验证选型与测试评估
│   ├── metrics.py / model.py / vision.py / reporting.py ...
│   ├── research/                  # ResNet50 + ArcFace / CBAM 研究线
│   ├── revision/                 # 正式实验协议、训练引擎、冻结、评估、统计
│   └── joint/                    # 联合模型本地演示
├── tests/                        # pytest 单元测试
├── docs/                         # 报告模板、第三方来源与许可
├── data/research/assets/         # 模板许可、LFW 对清单、来源记录（文本）
└── results/                      # 多种子实验结果记录（见第 5 节）
```

---

## 5. 实验结果记录（`results/`）

| 路径 | 内容 |
|------|------|
| `evaluation/` | 5 变体 × 3 种子，共 15 份单模型评估 JSON（各档位 TAR@FAR=1e-3、EER、AUC、阈值下 TAR/FAR、平衡准确率、混淆矩阵） |
| `training/` | 每个训练 run 的 `specification.json`（超参与参数溯源）、`history.json`（逐轮日志）、`complete.json`（完成标记） |
| `shared_preparation/` | 共同预训练 / 初始化 run 的规格、逐轮日志与完成记录 |
| `common_seed_summary.csv` | 3 种子在 real / synthetic 各档位下指标的均值与标准差 |
| `performance.csv` | 各变体各种子的推理耗时（中位 / P95 / 均值）、参数量、批大小与线程数 |
| `conclusions.json` | 确认性与探索性配对统计检验、需求达标判定、收敛分析、显著性结论 |
| `attributes.json` | 属性分支逐变体逐种子的准确率、平衡准确率、Macro-F1 与混淆矩阵 |
| `design.json` / `sealed.json` | 冻结实验协议、运行清单、输入与源码文件哈希 |
| `construction_audits/` | 数据构造过程审计记录 |
| `data/` | 数据划分审计、质量审计、来源审计与选型记录 |
| `git_history.txt` | 上一阶段开发的提交记录快照 |

### 5.1 变体说明
| 变体 | 注意力(CBAM) | 恢复分支 | 属性分支 |
|------|:---:|:---:|:---:|
| B    | ✗ | ✗ | ✗ |
| A    | ✓ | ✗ | ✗ |
| AT   | ✓ | ✗ | ✓ |
| AR   | ✓ | ✓ | ✗ |
| ART  | ✓ | ✓ | ✓ |

### 5.2 未纳入 Git 的资产
下列大体积或受许可约束的资产不随仓库分发，按本地归档保存：
- 模型权重 `*.pt` / `*.pth`；
- 逐对分数缓存 `*.npz`、特征缓存 `*.npy`；
- 逐图恢复属性明细（原始导出包 `recovery_per_image/`）；
- 演示样例图片与口罩模板位图。

权重与初始化的 SHA-256 校验索引见 `results/common_initialization_index.json`。

---

## 6. 复现声明

数据合成管道、模型结构、损失权重、训练超参与随机种子均在本仓库固定；
`results/` 下保存了对应实验的指标与过程记录。若 CUDA / cuDNN / 线程后端不同，
允许出现个位小数内的数值波动，但结论方向应保持一致。实验结论的适用边界
（真实域表现、样本相关性、3 种子统计检验效力）以 `results/conclusions.json` 为准。
