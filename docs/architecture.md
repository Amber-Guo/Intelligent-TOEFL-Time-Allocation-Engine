# TOEFL 时间策略系统 —— 架构与算法详细设计

本文档详述系统的整体架构、数据流、数学建模（学习曲线 / 个性化 / 最优分配）与 AWS 组件设计。所有细节均以 `src/toefl_ml/` 与 `aws/` 代码为准。

## 1. 系统架构

### 1.1 本地开发 / 演示态

```mermaid
flowchart LR
    subgraph D[数据层 data]
        PREP[预收集数据整理<br/>data/dataset.py] --> CSV[(data/generated/<br/>cohort_demo.csv)]
        CSV --> VAL[schema.validate_df<br/>字段/取值校验]
    end

    subgraph M[模型层 models]
        VAL --> FIT[fit_base_model<br/>块坐标下降 + 经验贝叶斯]
        FIT --> ART[(artifacts/model.json)]
        ART --> LOAD[ModelParams.load]
    end

    subgraph S[服务层 api]
        LOAD --> SVC[api.service<br/>train_service / recommend_service]
        SVC --> P[fit_personal_params<br/>部分池化 + 拉普拉斯近似]
        P --> OPT[optimal_allocation<br/>注水优化 KKT]
        OPT --> PLAN[weekly_plan 周计划]
        PLAN --> CI[对后验 r 抽样<br/>p5/p50/p95 置信区间]
    end

    subgraph I[接口]
        APP[FastAPI app.py<br/>/v1/health /v1/model /v1/train /v1/recommend] --> SVC
        APP --> UI[web/index.html 单页演示]
        CLI[train_local / run_demo 脚本] --> FIT
    end
```

本地链路要点：

- **训练**：`scripts/train_local.py` 或 API `POST /v1/train` → 准备/载入预收集群体 CSV → `fit_base_model` → 模型 JSON 落盘 `artifacts/model.json`（API 训练后同时更新进程内单例 `MODEL["instance"]`）；
- **推荐**：`POST /v1/recommend` → 个人数据行规整（`rows_to_frame`）→ 个性化 → 注水分配 → 周计划 → 置信区间 → JSON 响应；
- **Web**：`app.py` 把 `web/index.html` 挂载在根路径 `/`（静态文件服务），页面直接调用 `/v1/*`。

### 1.2 AWS 部署态

```mermaid
flowchart LR
    subgraph IN[数据接入]
        U[运营上传群体 CSV] --> B1[(S3 DATA_BUCKET<br/>cohort/cohort.csv)]
    end

    subgraph TR[训练链路]
        B1 --> TRIG[Lambda train_trigger<br/>S3 事件 / API / EventBridge 定时]
        EB[EventBridge 定时规则<br/>月度重训] --> TRIG
        TRIG --> SM[SageMaker Training Job<br/>ml.m5.large × 1<br/>EnableNetworkIsolation]
        SM --> B2[(S3 MODEL_BUCKET<br/>model/model.json)]
    end

    subgraph INF[推理链路]
        B2 --> LAM[Lambda recommend<br/>容器内缓存模型]
        D1[(DynamoDB STUDENTS_TABLE<br/>学生画像)] --> LAM
        LAM --> D2[(DynamoDB RECOMMENDATIONS_TABLE<br/>推荐历史)]
        AGW[API Gateway<br/>POST /v1/recommend] --> LAM
        LAM --> R[推荐结果 JSON]
    end

    U --> D1
```

说明：`train_trigger` 与 `recommend` 两个 Lambda 与本地复用同一套业务逻辑（`toefl_ml.api.service`），因此本地验证过的行为在 AWS 上保持一致。

## 2. 数据流

1. **群体数据入库**：把与本地同 schema 的群体 CSV（`COHORT_COLUMNS` 九列，见 [data_schema.md](data_schema.md)）上传到 `DATA_BUCKET`（默认键 `cohort/cohort.csv`）；
2. **触发训练**：三种方式之一 —— cohort CSV 上传的 S3 事件、API 调用（body `{"trigger": "api"}`）、EventBridge 定时规则（`{"trigger": "schedule"}`，月度重训）触发 `train_trigger`；
3. **SageMaker 训练**：`train_trigger` 以 `train` 通道（`s3://DATA_BUCKET/cohort/cohort.csv`）启动脚本模式训练任务，入口 `aws/sagemaker/train.py` 从 `SM_CHANNEL_TRAIN` 读取 CSV 并执行 `fit_base_model`；
4. **模型 artifact**：训练结束，SageMaker 把 `SM_MODEL_DIR`（`/opt/ml/model/`）下的 `model.json`（与 `training_report.json`）打包为 `model.tar.gz` 上传到 `MODEL_BUCKET/model-output/<任务名>/output/`；随后用 `aws/scripts/publish_model.py` 解包并发布到 `MODEL_BUCKET` 的 `model/model.json`（`MODEL_KEY`，推荐 Lambda 读取的位置）；
5. **Lambda 加载模型**：`recommend` 首次调用时从 S3 下载 `model.json` 到临时文件、`ModelParams.load` 后缓存于进程内（`_model_cache`，容器复用期间不重复下载）；
6. **DynamoDB 画像**：请求体携带 `student_id`，`recommend` 从 `STUDENTS_TABLE` 读取画像（`level` + `personal_rows` 个人备考记录数组）；
7. **推荐与回写**：构造 `RecommendRequest` → 复用 `recommend_service` → 把结果（`payload` 字符串）与 `student_id`、`ts`（UTC ISO 时间）写入 `RECOMMENDATIONS_TABLE` → 响应附带 `_meta`（`student_id`、`ts`）返回给 API Gateway。

## 3. 数学建模

### 3.1 学习曲线（基础模型）

对模块 $m$、学生 $s$、阶段 $k$，单阶段分数提升建模为：

$$
\Delta_{s,m,k} = A_m \cdot \exp\!\big(r_s + \gamma_m(\text{level}_s - \text{level\_center})\big)
\cdot \ln\!\Big(1 + \frac{h_{s,m,k}}{B_m}\Big)
\cdot \Big(1 - \frac{s_{s,m,k}}{C_m}\Big) + \varepsilon
$$

$$\varepsilon \sim N(0, \sigma_\Delta^2)$$

| 符号 | 含义 | 取值 / 约束（见代码） |
| --- | --- | --- |
| $A_m$ | 模块 $m$ 的**渐近提升上限**（"平均学生"在 0 分起步时单阶段的最大提升） | 拟合边界 $A \in [0.22, 33]$（对数边界 $[-1.5, 3.5]$） |
| $B_m$ | **半饱和小时数**：投入 $B_m$ 小时可获得约 69% 的渐近提升（$\ln 2 \approx 0.693$），决定边际收益衰减速度 | 拟合边界 $B \in [0.6, 33]$（对数边界 $[-0.5, 3.5]$） |
| $\gamma_m$ | 模块对英语基础水平的**敏感度**（水平越高，单位时间收益越高） | 拟合边界 $\gamma \in [-0.3, 0.3]$ |
| $r_s$ | 学生 $s$ 的**潜在学习效率**（隐藏变量，分层先验 $r_s \sim N(0, \sigma_r^2)$） | 取值钳制在 $[-3, 3]$；中心化后均值归零 |
| $h_{s,m,k}$ | 该阶段在该模块投入的小时数 | $\ge 0$（预收集数据整理时裁剪到 $[0.5, 80]$） |
| $s_{s,m,k}$ | 阶段开始时该模块分数 | $[0, 30]$ |
| $C_m$ | 模块满分，$C_m = 30$（四模块同分，`max_score = 30`） | 常量 |
| $\text{level\_center}$ | 水平居中值 $3.5$，用于 $\gamma_m$ 与 $r_s$ 的可辨识性 | 常量（`LEVEL_CENTER`） |
| $\sigma_\Delta$ | 分数提升观测噪声标准差（经验贝叶斯估计） | 先验默认 0.9，训练后用残差 RMSE 估计 |
| $\sigma_r$ | 学生随机效应先验标准差（经验贝叶斯估计） | 先验默认 0.35，训练后用 $r$ 的样本标准差（ddof=1）估计 |

预测函数（`models/base.py::predict_delta`）对"接近满分"用瓶颈因子 $\max\big(10^{-6}, (30 - s)/30\big)$ 防止除零与负提升。

### 3.2 拟合：块坐标下降 + 经验贝叶斯

`fit_base_model` 在剔除个人数据行（`student_id == "client"`）后、学生数 $\ge 5$ 的前提下迭代 $n\_iter$（默认 5）轮：

1. **学生步（解析 OLS 过原点）**：固定全局参数，对每个学生求解 $z_s = \exp(r_s)$ 的最小二乘解
   $$z_s^* = \frac{\sum_k \Delta_{s,k}\, c_{s,k}}{\sum_k c_{s,k}^2}, \qquad r_s = \operatorname{clip}\big(\ln\max(z_s^*, 10^{-6}),\ -3,\ 3\big)$$
   其中 $c_{s,k} = A_m \ln(1 + h/B_m)(1 - s/C_m)\exp(\gamma_m(\text{level} - \text{center}))$ 为不含 $r$ 的成分（`_module_components`）。
2. **中心化（recenter）**：把 $r_s$ 均值归零，并把均值吸收进 $A_m$（$A_m \leftarrow A_m e^{\bar r}$），保证预测不变且 $A_m$ 可解释为"平均学生"的渐近上限。
3. **模块步（L-BFGS-B）**：固定 $r_s$，对每个模块在 $\log A_m, \log B_m, \gamma_m$ 上最小化均方误差（`scipy.optimize.minimize`，maxiter 200，带上述边界）。
4. **经验贝叶斯**：$\hat\sigma_r = \operatorname{std}(r_s, \text{ddof}=1)$；$\hat\sigma_\Delta = \sqrt{\operatorname{mean}(\text{resid}^2)} = \text{RMSE}$；$R^2 = 1 - SS_{res}/SS_{tot}$。

### 3.3 个性化：部分池化 + 拉普拉斯近似

目标：把群体基础模型适配到单个客户。客户的潜在学习效率 $r$ 的后验由**似然（个人观测）**与**先验（群体）**共同决定：

$$
\log P(r \mid \text{数据}, \text{模型}) \propto -\frac{1}{2}\sum_i \Big(\frac{\Delta_i - \mu_i(r)}{\sigma_\Delta}\Big)^2 - \frac{1}{2}\Big(\frac{r}{\sigma_r}\Big)^2
$$

其中 $\mu_i(r) = \underbrace{A_m \ln(1 + h_i/B_m)(1 - s_i/C_m)\exp(\gamma_m(\text{level} - \text{center}))}_{\text{base}_i} \cdot e^{r}$。

- **后验众数**：$r̂ = \arg\max_r \log P(r \mid \text{数据}, \text{模型})$，用 `scipy.optimize.minimize_scalar`（bounded $[-3, 3]$）求解；初值取无先验 MLE $r_0 = \ln\max\big(\sum_i \Delta_i \text{base}_i / \sum_i \text{base}_i^2,\ 10^{-6}\big)$ 以加速收敛。
- **拉普拉斯近似（后验方差）**：在 $r̂$ 处对负对数后验做二阶展开，观测 Fisher 信息
  $$
  H = \sum_i \frac{(\partial \mu_i / \partial r)^2}{\sigma_\Delta^2} + \frac{1}{\sigma_r^2}, \qquad
  \frac{\partial \mu_i}{\partial r} = \mu_i
  $$
  $$\sigma_{\text{post}}^2 = \frac{1}{H} = \frac{1}{\sum_i (\mu_i / \sigma_\Delta)^2 + 1/\sigma_r^2}$$
- **收缩系数**：$\text{shrinkage} = 1 - \sigma_{\text{post}}^2 / \sigma_r^2$（裁剪到 $[0, 0.9999]$），衡量后验方差相对先验的缩减程度。个人数据越少，$\sigma_{\text{post}}^2$ 越接近先验方差 $\sigma_r^2$，shrinkage 越小，后验众数 $r̂$ 越贴近群体均值 0（收缩到群体）；个人数据越多，$\sigma_{\text{post}}^2$ 越小，shrinkage 越大，后验越集中、$r̂$ 越贴近个人数据 MLE。无个人数据时（$n\_obs=0$）直接退化：$r̂=0,\ \sigma_{\text{post}}=\sigma_r,\ \text{shrinkage}=0$。
- **个人化渐近参数**：$A'_m = A_m \exp\big(r̂ + \gamma_m(\text{level} - \text{level\_center})\big)$（`a_effective`），即把客户效率与水平差异吸收进模块上限。
- **置信区间**：从后验 $r \sim N(r̂, \sigma_{\text{post}}^2)$ 抽样（API 400 次 / 演示 2000 次），对每个样本按分配小时计算各模块与总分提升，取 5% / 50% / 95% 分位。

### 3.4 最优分配：注水优化（KKT）

对客户剩余备考期（总预算 $T = \text{remaining\_weeks} \times \text{hours\_per\_week}$）：

$$
\max_{t} \ \sum_m G_m(t_m) = \sum_m w_m \ln\Big(1 + \frac{t_m}{B_m}\Big)
\quad \text{s.t.} \quad \sum_m t_m \le T,\ t_m \ge 0,\ t_m \le cap_m
$$

其中个人化 + 瓶颈调整的效率系数 $w_m = A'_m \big(1 - s_m / C_m\big)$，$s_m$ 为客户当前分数，$B_m$ 取群体模型的半饱和小时数。

- **可分离凹最大化**：$G_m$ 关于 $t_m$ 凹（$G_m'' = -w_m/(B_m + t_m)^2 < 0$），KKT 条件给出**注水解**：存在水位 $\lambda$ 使
  $$t_m(\lambda) = \max\Big(0,\ \frac{w_m}{\lambda} - B_m\Big), \qquad \lambda\ \text{使}\ \sum_m t_m(\lambda) = T$$
  语义：把每一小时投给当前边际收益 $w_m/(B_m + t_m)$ 最高的模块，直到所有活跃模块边际收益相等（最优时 $\lambda = w_m/(B_m + t_m)$）。
- **实现（`allocator.py::_solve_water_filling`）**：
  1. 活跃模块 = $w_m > \epsilon$ 且 $cap_m > \epsilon$ 的模块；预算 $\le 0$ 或无数活跃模块时全为 0；
  2. 若剩余预算 $\ge \sum cap_m$：全部钳到 cap，剩余记入 `budget_unused`；
  3. 否则对 $\lambda$ 做二分（200 次迭代，初始上界 $=\max_m w_m/B_m$），求 $\sum \max(0, w_m/\lambda - B_m) = \text{remaining}$；
  4. **cap 迭代钳制**：每轮把超 cap 的模块钳到 cap 并从活跃集移除、扣减剩余预算后重新二分，最多 $\text{len(active)} + 1$ 轮；
- **输出**：每模块分配 `hours`、预测提升 `gains = w_m \ln(1 + t_m/B_m)`、末小时边际收益 `marginals = w_m/(B_m + t_m)`、总量与合计提升，以及**均分基线**（所有正效率模块均分预算）与相对基线的优化收益 `improvement_vs_baseline`；
- **周计划**（`weekly_plan`）：`hours / weeks_left` 摊到每周；若每周总和超过 `max_hours_per_week`（默认 40，请求可覆盖），按比例整体压缩；
- **默认每模块每周上限**（`config.DEFAULT_CAP_HOURS_PER_WEEK`）：听力 14、口语 12、阅读 14、写作 12；请求可用 `caps_per_week` 覆盖，总预算 cap 按 `cap_m \times \text{remaining\_weeks}` 计算。

### 3.5 端到端推荐编排（`service.py::recommend_service`）

1. `rows_to_frame` 规整个人数据行（自动补 `student_id="client"`、缺失 `level=3.5`、`stage_weeks=2`、`improvement = score_after − score_before`）；
2. `fit_personal_params` 得个人参数（$r̂, \sigma_{post}, \text{shrinkage}, a\_effective$）；
3. 当前分数：`current_scores` 显式传入优先；否则取个人记录最后一阶段各模块 `score_after`；仍缺失的模块报错；
4. 计算 $w_m$、预算与 cap，调用 `optimal_allocation`、`weekly_plan`、置信区间抽样；
5. 组装响应（`personal_params`、`allocation`、`schedule_per_week`、`confidence`、`warnings` 等）与 `model_fingerprint`（`model.to_dict()` 的 SHA-1 前 12 位，用于 artifact 追踪）。

## 4. AWS 组件详解

> `aws/` 目录包含 CloudFormation 模板（`aws/cloudformation/infrastructure.yaml`）、一键部署脚本（`aws/deploy/deploy.sh`）、Lambda 函数（`aws/lambda/`）、SageMaker 训练脚本（`aws/sagemaker/`）与辅助脚本（`aws/scripts/upload_student.py`、`aws/scripts/publish_model.py`）。下表为资源清单与数据流，作为部署契约。

### 4.1 资源清单

| 资源 | 代码依据 | 用途 |
| --- | --- | --- |
| S3 `DATA_BUCKET` | `train_trigger.py` | 群体数据数据湖，默认对象键 `cohort/cohort.csv`；训练输入通道来源 |
| S3 `MODEL_BUCKET` | `train_trigger.py` / `recommend.py` | 模型 artifact 存储：训练输出前缀 `model-output/`（`MODEL_OUTPUT_KEY`），推理读取键 `model/model.json`（`MODEL_KEY`） |
| DynamoDB `STUDENTS_TABLE` | `recommend.py` | 学生画像：`student_id`（分区键）→ `level`、`personal_rows`（个人备考记录数组） |
| DynamoDB `RECOMMENDATIONS_TABLE` | `recommend.py` | 推荐历史：`student_id` + `ts`（UTC ISO 时间）+ `payload`（推荐结果 JSON 字符串） |
| Lambda `recommend` | `aws/lambda/recommend.py` | 推荐处理器：S3 下载模型（进程内缓存）→ DynamoDB 读画像 → `recommend_service` → 历史回写 → 返回 |
| Lambda `train_trigger` | `aws/lambda/train_trigger.py` | 训练触发器：S3 事件 / API / EventBridge 定时 → `sagemaker.create_training_job` |
| API Gateway | Lambda 响应格式（`statusCode`/`headers`/`body`） | `/v1/recommend` 等 API 入口（CORS 允许所有来源） |
| EventBridge | `train_trigger.py` 触发方式说明 | 定时重训（body `{"trigger": "schedule"}`） |
| SageMaker | `aws/sagemaker/train.py` | 脚本模式训练：`ml.m5.large` × 1、20 GB 卷、`MaxRuntimeInSeconds=1800`、`EnableNetworkIsolation=True`；内置 scikit-learn 镜像 `1.2-1-cpu-py3` |

### 4.2 Lambda 环境变量

`aws/lambda/recommend.py`：

| 环境变量 | 必填 | 默认值 | 用途 |
| --- | --- | --- | --- |
| `MODEL_BUCKET` | 是 | — | 模型 artifact 所在 S3 桶 |
| `MODEL_KEY` | 否 | `model/model.json` | 模型对象键 |
| `STUDENTS_TABLE` | 是 | — | 学生画像 DynamoDB 表 |
| `RECOMMENDATIONS_TABLE` | 是 | — | 推荐历史 DynamoDB 表 |
| `REGION` | 否 | `us-east-1` | AWS 区域 |

`aws/lambda/train_trigger.py`：

| 环境变量 | 必填 | 默认值 | 用途 |
| --- | --- | --- | --- |
| `DATA_BUCKET` | 是 | — | 群体数据所在 S3 桶 |
| `COHORT_KEY` | 否 | `cohort/cohort.csv` | 默认群体数据对象键（S3 事件时取事件中的对象键） |
| `MODEL_BUCKET` | 是 | — | 训练产物输出桶 |
| `MODEL_OUTPUT_KEY` | 否 | `model-output/` | 训练输出前缀 |
| `SAGEMAKER_ROLE_ARN` | 是 | — | SageMaker 执行角色 ARN |
| `TRAINING_JOB_NAME_PREFIX` | 否 | `toefl-train` | 训练任务名前缀（实际任务名 `{前缀}-{UTC 时间戳}`） |
| `REGION` | 否 | `us-east-1` | AWS 区域 |

`aws/sagemaker/train.py`（SageMaker 注入）：

| 环境变量 | 用途 |
| --- | --- |
| `SM_CHANNEL_TRAIN` | 训练数据通道目录（默认 `/opt/ml/input/data/train`，读取其中第一个 `*.csv`） |
| `SM_MODEL_DIR` | 模型输出目录（默认 `/opt/ml/model`，写 `model.json` 与 `training_report.json`，训练结束自动上传 S3） |

### 4.3 部署与运维要点

- **训练触发**：仅接受 CSV（非 `.csv` 键返回 400）；训练任务名含 UTC 时间戳避免冲突；输出路径为 `s3://MODEL_BUCKET/model-output/`，训练完成后需把 `model.json` 放到 `MODEL_KEY` 位置供推理使用（`train_trigger` 返回的 `note` 字段有说明）。
- **模型缓存**：`recommend` 的 Lambda 容器复用期间 `_model_cache` 持有模型，避免每次调用下载 S3；模型更新后依赖容器回收或部署新版本。
- **重训策略**：EventBridge 定时（月度）+ cohort CSV 上传的 S3 事件触发 `train_trigger`（API 触发仅用于显式 `{"trigger": "api"}` 调用）。

## 5. 安全与扩展

### 5.1 安全

- **网络隔离**：SageMaker 训练任务开启 `EnableNetworkIsolation=True`，训练容器无外网访问，仅通过训练通道读数据、经 S3 输出产物；
- **IAM 最小权限**（代码中未包含策略文件，部署时应按此约定配置）：
  - `recommend` Lambda 执行角色：`s3:GetObject`（`MODEL_BUCKET`/`MODEL_KEY`）、`dynamodb:GetItem`（`STUDENTS_TABLE`）、`dynamodb:PutItem`（`RECOMMENDATIONS_TABLE`）；
  - `train_trigger` Lambda 执行角色：`sagemaker:CreateTrainingJob`、`iam:PassRole`（`SAGEMAKER_ROLE_ARN`）、（S3 事件源时）`s3:GetObject` 权限由事件配置；
  - `SAGEMAKER_ROLE_ARN`：`s3:GetObject`（`DATA_BUCKET`）、`s3:PutObject`（`MODEL_BUCKET`）。
- **数据边界**：个人数据与群体数据共用同一套 schema 与校验（`schema.validate_df`：模块取值、分数 $[0,30]$、小时非负），从入口拦截非法数据。

### 5.2 扩展路线

- **真实数据接入**：保持 `COHORT_COLUMNS` 同构 CSV，本地 `--cohort`、API `rows`、AWS `DATA_BUCKET` 三路无缝切换；
- **XGBoost 基线对比**：非线性基线对照，验证公式化先验结构在小样本下的优势；
- **MCMC 完整贝叶斯**：以 NUTS/HMC 替代拉普拉斯近似，获得更准的后验与置信区间；
- **A/B 验证**：以均分基线为对照组，评估注水推荐的实测收益；
- 其他：模型版本化与回滚、按周滚动重训、多特征扩展（模考频次、每日时长分布等）、在线增量更新。

## 6. 已知简化与假设

1. **数据验证**：当前全链路在预收集的数据集（`data/dataset.py`，基准规律参数 `REFERENCE_PARAMS` 已知）上验证——测试断言拟合参数可还原数据规律、个人化可恢复已知学习效率 $r$；更大规模的真实备考数据分布与噪声形态待验证。
2. **噪声同方差假设**：模型假设 $\varepsilon \sim N(0, \sigma_\Delta^2)$ 同方差，且 $\sigma_\Delta$ 由训练残差经验估计；而预收集数据的观测噪声随接近满分缩小（瓶颈效应，$\sigma = \sigma_\Delta \max(0.15, (30-s)/30)$），两者存在近似误差。
3. **拉普拉斯近似**：个性化后验被近似为高斯（$r̂, \sigma_{post}$），个人数据量极少（如演示客户仅 6 行）时置信区间的校准性有限——区间未覆盖后验偏态；如需更严格区间应改用完整贝叶斯（MCMC）。
4. **学习曲线单调凹**：模型假设提升随投入单调饱和，忽略过度投入导致的疲劳、负收益与边际递减之外的形态；每模块每周 cap（听力/阅读 14、口语/写作 12）作为软约束防止无效投入，超 cap 预算记入 `budget_unused` 并给出警告。
5. **可分离假设**：四模块目标可加、互不影响（总分提升 = 各模块提升之和），未建模模块间资源挤占之外的交互。
6. **周计划线性摊分**：`weekly_plan` 按剩余周数线性摊分，超 `max_hours_per_week`（默认 40）时整体比例压缩；未建模周间进度衰减与波动。
7. **schema 默认补齐**：个人数据行缺 `level` / `stage_weeks` / `improvement` 时自动补齐（`level=3.5`、`stage_weeks=2`、`improvement = score_after − score_before`），调用方应注意显式传 `level` 与 `current_scores` 以保证个性化与分配准确性。
8. **水平与分数口径**：`level` 为 1–6 档（预收集数据按 `_LEVEL_WEIGHTS` 加权整理）；`score_before/after` 为模块原始分（0–30），总分 120 为四模块之和；优化以"分"为单位，未折算百分位或加权总分。
