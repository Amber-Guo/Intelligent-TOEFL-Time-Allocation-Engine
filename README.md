# TOEFL 时间策略系统（toefl-time-strategy）

> 基于 AWS 机器学习基础设施的托福备考时间分配引擎：用大量备考学生的群体数据训练"基础模型"（模块级学习曲线），结合单个客户稀疏的个人备考数据形成"个人参数"，在剩余备考期内给出听力 / 口语 / 阅读 / 写作四个模块（各 0–30 分，总分 120）的最优小时分配、每周计划、预测提升与置信区间。

## 1. 核心思想（三行）

1. **群体基础模型**：用数千名学生各阶段各模块的（投入小时, 分数提升）记录，拟合分层学习曲线，学到每个模块的"渐近提升上限 A_m、半饱和小时数 B_m、水平敏感度 γ_m"以及学生的潜在学习效率分布 r_s ~ N(0, σ_r²)。
2. **个人参数**：用单个客户稀疏的个人备考记录，通过**部分池化（partial pooling）+ 拉普拉斯近似**估计其潜在学习效率 r̂ 与后验不确定性；个人数据越少，估计越收缩到群体均值。
3. **注水优化**：以"个人化 + 瓶颈调整"后的效率系数 w_m 为权重，把剩余备考期总小时数 T 分配到四个模块（可分离凹最大化，KKT 注水解），输出最优分配、周计划、预测提升与 90% 置信区间。

## 2. 架构总览

```mermaid
flowchart LR
    subgraph 输入
        C1[群体备考数据<br/>cohort CSV / 预收集] --> T[训练基础模型<br/>块坐标下降 + 经验贝叶斯]
        C2[客户个人稀疏数据<br/>personal_rows] --> P[个性化<br/>部分池化 + 拉普拉斯近似]
    end
    T --> P
    P --> O[注水优化<br/>KKT / 二分求 λ + cap 钳制]
    O --> R[推荐结果<br/>分配 / 周计划 / 置信区间]
    R --> API[FastAPI /v1/*]
    API --> UI[Web 演示界面 web/index.html]
```

本地运行链路：`训练（POST /v1/train）→ 个性化 + 优化（POST /v1/recommend）→ 结果渲染（Web 页面）`；AWS 部署链路：`S3 数据 → SageMaker 训练 → Lambda 加载模型 + DynamoDB 画像 → 推荐结果回写`（详见 [docs/architecture.md](docs/architecture.md)）。

## 3. 目录结构

```
托福时间策略项目/
├── README.md                      # 本文件：项目主页
├── pyproject.toml                 # 打包与依赖声明，命令入口 toefl-train / toefl-demo / toefl-serve
├── requirements.txt               # 基础运行依赖（numpy/scipy/pandas/pydantic/fastapi/uvicorn/pytest）
├── src/
│   └── toefl_ml/                  # 核心包（分层：data → models → optimize → api）
│       ├── config.py              # 全局配置：模块定义、字段名、默认上限（40h/周、各模块 cap 等）
│       ├── data/
│       │   ├── schema.py          # 数据 schema 定义与 CSV 读写、校验、个人数据规整
│       │   └── dataset.py         # 数据准备：预收集数据整理（REFERENCE_PARAMS、群体/个人两类数据）
│       ├── models/
│       │   ├── base.py            # 基础模型：分层学习曲线 + 块坐标下降拟合 + 经验贝叶斯
│       │   └── personalize.py     # 个性化：部分池化、拉普拉斯后验近似、r 后验抽样
│       ├── optimize/
│       │   └── allocator.py       # 最优时间分配：注水优化（KKT）、周计划、均分基线对比
│       ├── api/
│       │   ├── app.py             # FastAPI 应用（/v1/health、/v1/model、/v1/train、/v1/recommend）+ Web 挂载
│       │   ├── schemas.py         # pydantic 请求/响应 schema（TrainRequest / RecommendRequest）
│       │   └── service.py         # 业务编排：训练与推荐（本地与 AWS Lambda 共用）
│       └── scripts/
│           ├── train_local.py     # 本地训练脚本：准备/载入预收集数据 → 训练 → 保存 artifact 与评估报告
│           └── run_demo.py        # 端到端演示：数据 → 训练 → 个性化 → 多场景最优分配
├── aws/
│   ├── lambda/
│   │   ├── recommend.py           # Lambda：推荐处理器（读 S3 模型 + DynamoDB 画像 → 推荐 → 回写历史）
│   │   ├── train_trigger.py       # Lambda：训练触发器（API / S3 事件 / EventBridge 定时 → 启动 SageMaker）
│   │   └── requirements.txt       # Lambda 依赖（boto3 由运行时自带）
│   └── sagemaker/
│       ├── train.py               # SageMaker 脚本模式训练入口（读 SM_CHANNEL_TRAIN，写 SM_MODEL_DIR）
│       └── requirements.txt       # 训练容器依赖
├── web/
│   └── index.html                 # 单页演示界面：训练 → 填个人数据 → 获取推荐（调用 /v1/*）
├── data/
│   └── generated/                 # 预收集数据的整理产物（演示数据集，已被 .gitignore 忽略）
│       ├── cohort_demo.csv        # 群体数据（默认 3000 名学生）
│       ├── personal_demo.csv      # 演示客户个人数据（client，稀疏 6 行）
│       └── reference_params.json  # 基准规律参数（用于验证模型还原能力）
├── artifacts/
│   └── model.json                 # 训练好的基础模型 artifact（JSON，可被 API 加载）
└── tests/                         # pytest 测试（conftest 夹具 + 三个测试模块）
    ├── conftest.py
    ├── test_dataset.py            # 数据准备：schema、分数边界、提升一致性、饱和规律
    ├── test_model.py              # 基础模型拟合质量、参数还原、个性化收缩行为
    └── test_allocator.py          # 优化器：预算用尽、边际均衡、cap 钳制、周计划
```

## 4. 快速开始

以下命令均使用项目内虚拟环境 `.venv`（仓库中已包含）。

### 4.1 安装

环境无系统 pip 时，先用 `get-pip.py` 引导：

```bash
python3 -m venv --without-pip .venv
.venv/bin/python /tmp/get-pip.py
```

普通环境也可直接安装依赖：

```bash
pip install -r requirements.txt
```

然后安装项目本体（可编辑模式，同时安装 `toefl-train` / `toefl-demo` / `toefl-serve` 三个命令入口）：

```bash
.venv/bin/pip install -e .
```

> 提示：若在已有 `.venv` 上操作，可省略创建步骤，直接执行 `pip install -r requirements.txt` 与 `pip install -e .`。

### 4.2 运行测试

```bash
.venv/bin/python -m pytest tests/
```

### 4.3 训练基础模型

```bash
.venv/bin/python -m toefl_ml.scripts.train_local --n-students 3000
```

整理 3000 名学生的预收集群体数据并训练基础模型，模型保存到 `artifacts/model.json`，评估报告保存到 `artifacts/training_report.json`。也支持加载已有 CSV：

```bash
.venv/bin/python -m toefl_ml.scripts.train_local --cohort data/generated/cohort_demo.csv
```

### 4.4 运行端到端演示

```bash
.venv/bin/python -m toefl_ml.scripts.run_demo
# 可选参数：--n-students 5000 --weeks 4 --hours 20
```

演示依次打印：数据准备 → 基础模型拟合（R²/RMSE/各模块 A/B/γ）→ 个性化（r̂、σ_post、shrinkage）→ 最优分配表（当前分 / 分配小时 / 预测提升 / 边际收益 / 每周小时）→ 90% 置信区间。

### 4.5 启动 API 与 Web 演示界面

```bash
.venv/bin/python -m toefl_ml.api.app
```

启动后打开 **http://127.0.0.1:8000/**（FastAPI 文档见 http://127.0.0.1:8000/docs）。Web 界面使用流程：

1. **① 基础模型训练**：选择预收集数据或上传群体 CSV，点击"训练基础模型"；
2. **② 客户个性化与推荐**：填入水平（level 1-6）、剩余周数、每周小时数、各模块当前分数，可点"填入示例数据"载入演示个人记录，然后点击"获取最优分配"；
3. **③④ 结果展示**：各模块最优分配柱状图、周计划表、预测提升 90% 置信区间、个人参数（r̂ / σ_post / shrinkage）与提示信息。

## 5. API 说明

| 端点 | 方法 | 用途 | 说明 |
| --- | --- | --- | --- |
| `/v1/health` | GET | 健康检查 | 返回 `status`、`model_loaded`、`model_fingerprint`、`artifact` |
| `/v1/model` | GET | 查看基础模型 | 返回模型参数 JSON（模块 A/B/γ、σ_r、σ_Δ 等）；未训练时返回 404 |
| `/v1/train` | POST | 训练基础模型 | 请求体 `TrainRequest`；支持预收集数据 / 内联 rows / 本地 CSV；返回训练摘要，201（`s3_uri` 在本地 API 未实现，返回 501，AWS 上走 SageMaker 训练通道） |
| `/v1/recommend` | POST | 个性化推荐 | 请求体 `RecommendRequest`；返回分配、周计划、置信区间等 |

### 5.1 POST /v1/recommend 请求示例

```json
{
  "level": 4,
  "remaining_weeks": 6,
  "hours_per_week": 20,
  "max_hours_per_week": 40,
  "caps_per_week": null,
  "current_scores": {
    "listening": 27.98,
    "speaking": 18.0,
    "reading": 29.97,
    "writing": 20.33
  },
  "personal_rows": [
    {"module": "reading",   "stage": 1, "stage_weeks": 2, "hours": 14.34, "score_before": 19.0,  "score_after": 25.66},
    {"module": "listening", "stage": 1, "stage_weeks": 2, "hours": 16.49, "score_before": 18.36, "score_after": 25.45},
    {"module": "writing",   "stage": 1, "stage_weeks": 2, "hours": 9.38,  "score_before": 16.67, "score_after": 20.33},
    {"module": "reading",   "stage": 2, "stage_weeks": 2, "hours": 23.0,  "score_before": 25.66, "score_after": 29.19},
    {"module": "listening", "stage": 2, "stage_weeks": 2, "hours": 16.87, "score_before": 25.45, "score_after": 27.98},
    {"module": "reading",   "stage": 3, "stage_weeks": 3, "hours": 26.61, "score_before": 29.19, "score_after": 29.97}
  ],
  "seed": 0
}
```

### 5.2 POST /v1/recommend 响应示例

以下为对仓库自带模型 artifact（`artifacts/model.json`）与上方请求实际调用 `recommend_service` 得到的真实输出：

```json
{
  "personal_params": {
    "r_hat": 0.6091,
    "sigma_r_post": 0.02138,
    "shrinkage": 0.9963,
    "n_obs": 6,
    "level": 4.0,
    "a_effective": {
      "listening": 12.7282,
      "speaking": 9.2073,
      "reading": 12.9956,
      "writing": 11.3464
    }
  },
  "current_scores": {
    "listening": 27.98,
    "speaking": 18.0,
    "reading": 29.97,
    "writing": 20.33
  },
  "remaining_weeks": 6.0,
  "budget_hours": 120.0,
  "allocation": {
    "hours": {
      "listening": 9.11,
      "speaking": 55.43,
      "reading": 0.0,
      "writing": 55.46
    },
    "gains": {
      "listening": 0.81,
      "speaking": 7.4,
      "reading": 0.0,
      "writing": 7.53
    },
    "marginals": {
      "listening": 0.0575,
      "speaking": 0.0575,
      "reading": 0.003,
      "writing": 0.0575
    },
    "total_hours": 120.0,
    "total_gain": 15.73,
    "baseline_hours": {
      "listening": 30.0,
      "speaking": 30.0,
      "reading": 30.0,
      "writing": 30.0
    },
    "baseline_gain": 12.78,
    "improvement_vs_baseline": 2.96,
    "budget_unused": 0.0,
    "lambda_star": 0.057522
  },
  "schedule_per_week": {
    "listening": 1.52,
    "speaking": 9.24,
    "reading": 0.0,
    "writing": 9.24
  },
  "schedule_total_per_week": 20.0,
  "confidence": {
    "total_gain": {"p5": 15.24, "p50": 15.72, "p95": 16.27},
    "per_module": {
      "listening": {"p5": 0.78, "p50": 0.81, "p95": 0.84},
      "speaking": {"p5": 7.17, "p50": 7.39, "p95": 7.65},
      "reading": {"p5": 0.0, "p50": 0.0, "p95": 0.0},
      "writing": {"p5": 7.29, "p50": 7.52, "p95": 7.79}
    }
  },
  "model_fingerprint": "c524759ebb94",
  "warnings": [
    "模块 ['listening', 'reading'] 已接近满分（≥27），提升空间极小，不建议再投入大量时间。"
  ]
}
```

> 数值随当前模型 artifact 变化（模型重新训练后 `model_fingerprint` 会改变）；字段结构与代码一致（`service.py` 的 `recommend_service`）。

## 6. AWS 部署概述

`aws/` 目录包含完整的一键部署方案：

| 路径 | 内容 |
| --- | --- |
| `aws/cloudformation/infrastructure.yaml` | CloudFormation 模板（22 个资源：S3 数据湖/模型桶、DynamoDB 学生/推荐表、IAM 角色、2 个 Lambda、API Gateway、EventBridge 定时重训） |
| `aws/deploy/deploy.sh` | 一键部署脚本：打包 Lambda（依赖 + `src/toefl_ml` 业务包）→ 上传代码包 → `cloudformation deploy` → 上传示例数据 → 打印 API URL |
| `aws/lambda/recommend.py` | 推荐处理器（读 S3 模型 + DynamoDB 画像 → 复用本地同一套 `recommend_service` → 结果回写历史表） |
| `aws/lambda/train_trigger.py` | 训练触发器（S3 上传事件 / API / EventBridge 定时 → 启动 SageMaker Training Job） |
| `aws/sagemaker/train.py` | SageMaker 脚本模式训练入口（读 `SM_CHANNEL_TRAIN`，写 `SM_MODEL_DIR`） |
| `aws/scripts/upload_student.py` | 把学生画像（水平 + 个人备考记录）写入 DynamoDB |
| `aws/scripts/publish_model.py` | 把训练产物 `model.tar.gz` 解包发布为推荐 Lambda 可读的 `model/model.json` |

**训练 → 部署 → 调用流程**：

1. 部署：`bash aws/deploy/deploy.sh`（需已配置 AWS 凭证），脚本创建/更新栈并输出 API URL 与桶名；
2. 上传数据：把群体 CSV 上传到数据湖桶（默认键 `cohort/cohort.csv`）；用 `upload_student.py` 写入学生画像；
3. 触发训练：上传 cohort CSV 的 S3 事件（或 API `/v1/train`、EventBridge 月度定时）触发 `train_trigger`，以 `train` 通道启动 SageMaker Training Job（`ml.m5.large` × 1、网络隔离）；
4. 发布模型：训练结束 SageMaker 把 `model.json` 打包为 `model.tar.gz` 上传到 `model-output/`；运行 `aws/scripts/publish_model.py --bucket <模型桶>` 解包发布到 `model/model.json`；
5. 调用：客户端经 API Gateway `POST /v1/recommend`（body 含 `student_id`）→ Lambda 读画像、加载模型、执行个性化 + 注水分配 → 结果写入 `toefl_recommendations` 并返回。

## 7. 模型与算法简介

**学习曲线（基础模型）**——对模块 m、学生 s、阶段 k：

$$\Delta_{s,m,k} = A_m \cdot \exp\big(r_s + \gamma_m (\text{level}_s - \text{level\_center})\big) \cdot \ln\Big(1 + \frac{h_{s,m,k}}{B_m}\Big) \cdot \Big(1 - \frac{s_{s,m,k}}{C_m}\Big) + \varepsilon$$

一句话：单阶段分数提升 = 模块渐近上限 × 个人学习效率 × 水平敏感度 × 投入小时的对数收益 × 接近满分时的瓶颈折扣 + 噪声。拟合采用**块坐标下降**（学生步解析 OLS 过原点 + 模块步 L-BFGS-B）与**经验贝叶斯**估计 σ_r、σ_Δ。

**个性化（部分池化）**——客户后验众数与拉普拉斯近似：

$$r̂ = \arg\max_r \log P(r \mid \text{个人数据}, \text{模型}), \qquad \sigma_{\text{post}}^2 = \frac{1}{\sum_k \frac{(\partial \mu_k / \partial r)^2}{\sigma_\Delta^2} + \frac{1}{\sigma_r^2}}$$

个人数据越少，后验越被拉向群体均值（收缩）；数据越多，越接近个人数据的 MLE。

**最优分配（注水优化）**：

$$\max \sum_m w_m \ln\Big(1 + \frac{t_m}{B_m}\Big) \quad \text{s.t.} \quad \sum_m t_m \le T,\ t_m \ge 0,\ t_m \le cap_m$$

其中 $w_m = A'_m(1 - s_m / C_m)$ 为个人化 + 瓶颈调整后的单位效率系数；KKT 给出注水解 $t_m(\lambda) = \max(0, w_m/\lambda - B_m)$，用二分求水位 λ、带 cap 时迭代钳制。

详细推导与实现见 [docs/architecture.md](docs/architecture.md)。

## 8. 测试与演示输出说明

**测试**（`.venv/bin/python -m pytest tests/`，三个模块）：

| 测试文件 | 覆盖内容 |
| --- | --- |
| `test_dataset.py` | 预收集数据 schema 完整、分数在 [0,30]、`improvement = score_after − score_before`、投入小时越多提升越高且饱和、非法模块被拒绝、个人数据稀疏性 |
| `test_model.py` | 拟合可运行且指标合理（RMSE < 1.5、R² > 0.5、σ_r ∈ (0.1, 0.8)）、拟合参数接近 `REFERENCE_PARAMS`（对数容差）、模块难度排序（阅读易提分）、满分附近预测趋零、无个人数据时 r̂=0 且后验=先验、数据充足时 r̂ 收敛到真实 r=0.6、模型 JSON 存取往返一致 |
| `test_allocator.py` | 预算全部用尽（无 cap 时）、最优点边际收益均衡、cap 被尊重且剩余预算记为 `budget_unused`、零预算、小预算全投最优模块、收益随预算单调、优于均分基线、周计划与压缩逻辑、结果确定性 |

**演示输出**（`run_demo`）依次打印四个步骤：

1. `[1/4] 数据`：群体学生数与行数、个人记录行数与覆盖模块数；
2. `[2/4] 基础模型`：R²、RMSE、σ_r，以及各模块 A（渐近上限）、B（半饱和小时）、γ（水平敏感度）；
3. `[3/4] 个性化`：客户 r̂、后验标准差 σ_post、shrinkage、观测数；r̂ 相对群体均值 0 的倍数（exp(r̂)）；
4. `[4/4] 最优分配`：各模块当前分 / 分配小时 / 预测提升 / 边际收益 / 每周小时，合计预测总分提升、均分基线对比、优化收益，以及基于 2000 次后验抽样的总分提升 90% 区间（p5/p50/p95）。

## 9. 扩展路线

- **真实数据接入**：当前使用提前收集的数据（`data/dataset.py` 的 `REFERENCE_PARAMS` 基准规律）验证全链路；接入更多真实备考记录时，保持 `COHORT_COLUMNS` 同构 CSV 即可无缝替换训练输入（本地 `--cohort` / API `rows` / AWS S3 + SageMaker）。
- **XGBoost 基线对比**：以梯度提升树作为非线性基线，与分层学习曲线模型对比 RMSE/R² 与推荐收益，评估公式化先验结构带来的样本效率优势。
- **MCMC 完整贝叶斯**：当前个性化用拉普拉斯近似（高斯后验）；可替换为 NUTS/HMC 完整后验抽样，获得更准确的置信区间（代价是计算量）。
- **A/B 验证**：以"均分法"（`allocation.baseline_hours`）为对照组，验证注水推荐在真实备考中的总分提升收益（`improvement_vs_baseline`）。
- 其他方向：多水平特征扩展、模型版本管理与在线更新、按周滚动重训、异常个人数据鲁棒性、多语言与移动端接入等。

## 参考文档

- [docs/architecture.md](docs/architecture.md) —— 架构与算法详细设计（数学建模、AWS 组件、数据流）
- [docs/data_schema.md](docs/data_schema.md) —— 数据字段说明（CSV schema、预收集数据整理、群体 vs 个人数据）
