# TOEFL 时间策略系统 —— 数据字段说明

本文档说明项目统一的数据 schema（群体数据与个人数据共用同一套字段）、预收集数据的整理过程、示例行与 CSV 对接方式。所有字段名与约束以 `src/toefl_ml/config.py`、`src/toefl_ml/data/schema.py`、`src/toefl_ml/data/dataset.py` 为准。

## 1. 字段表

| 字段 | 类型 | 含义 | 范围 / 约束 | 备注 |
| --- | --- | --- | --- | --- |
| `student_id` | str | 学生标识 | 任意字符串 | 群体数据中唯一（预收集数据形如 `S00001`）；个人数据固定为 `"client"`（`PERSONAL_STUDENT_ID`） |
| `level` | int / float | 英语基础水平档位 | 1–6（近似 CEFR A1–C2 六档） | 缺失时个人数据自动补 `3.5`；API `RecommendRequest.level` 校验 $[1, 6]$ |
| `stage` | int | 备考阶段序号 | $\ge 1$ | 预收集数据每名学生 4–8 个阶段 |
| `stage_weeks` | int | 该阶段持续周数 | 1–12 | 预收集数据取 2–3；个人数据缺失时自动补 `2`；API 校验 $[1, 12]$ |
| `module` | str | 托福模块 | `listening` / `speaking` / `reading` / `writing` | 四个模块各满分 30（`MODULE_IDS`） |
| `hours` | float | 该阶段在该模块投入的小时数 | $\ge 0$ | 预收集数据的投入小时整理后裁剪到 $[0.5, 80]$；schema 校验非负 |
| `score_before` | float | 阶段开始时的模块分数 | $[0, 30]$ | 与 `level` 相关的起步分 + 噪声（见第 2 节） |
| `score_after` | float | 阶段结束时的模块分数 | $[0, 30]$ | 期望提升 + 噪声后裁剪 |
| `improvement` | float | 分数提升 | $= \text{score\_after} - \text{score\_before}$ | 缺失时自动按此公式补齐；CSV 校验一致 |

字段顺序与 `config.COHORT_COLUMNS` 一致：

```text
student_id, level, stage, stage_weeks, module, hours, score_before, score_after, improvement
```

**校验规则**（`schema.validate_df`）：九个字段全部存在；`module` 必须属于四模块集合；`score_before` / `score_after` 在 $[0, 30]$；`hours \ge 0`；违规抛出 `SchemaError`。

## 2. 数据准备过程（预收集数据）

本项目使用的原始数据是提前收集的托福备考数据（数千名学生在各备考阶段对各模块的投入小时与分数提升记录）。`data/dataset.py` 负责把这些预收集数据整理为统一 schema 的训练集与个人记录集；`REFERENCE_PARAMS` 为基于预收集数据整理的基准规律参数，测试用其验证模型能否还原数据中的规律。

**期望提升公式**：

$$
\Delta = A_m \cdot \exp\big(r_s + \gamma_m(\text{level} - 3.5)\big) \cdot \ln\Big(1 + \frac{h}{B_m}\Big) \cdot \Big(1 - \frac{s}{C_m}\Big)
$$

**基准规律参数（`REFERENCE_PARAMS`）**：

| 模块 | $A_m$（渐近上限） | $B_m$（半饱和小时） | $\gamma_m$（水平敏感度） |
| --- | --- | --- | --- |
| reading（阅读） | 7.5 | 5.0 | 0.05 |
| listening（听力） | 7.0 | 6.0 | 0.04 |
| writing（写作） | 6.0 | 8.0 | 0.06 |
| speaking（口语） | 5.0 | 9.0 | 0.08 |

另：$\sigma_r = 0.35$（学生随机效应标准差）、$\sigma_\Delta = 0.8$（噪声基准标准差）。

**数据整理要点**（每名学生）：

1. **水平采样**：按权重 $[0.5, 1.5, 2.5, 2.5, 1.5, 0.5]$ 从 1–6 中取 `level`（中间水平学生更多）；
2. **学习效率**：$r_s \sim N(0, 0.35)$（隐藏变量，不直接观测）；
3. **起步分数**：各模块 `base = 11 + 2 × (level − 1) + offset`，其中模块偏移为 reading +2、listening +1、writing 0、speaking −2；加 $N(0, 1.2)$ 噪声后裁剪到 $[8, 26]$；
4. **阶段推进**：每名学生 4–8 个阶段，每阶段 `stage_weeks` 取 2–3；分数在阶段间滚动更新（上一阶段 `score_after` 成为下一阶段 `score_before`）；
5. **投入小时（对数正态）**：$h \sim \text{LogNormal}(\ln(\text{avg}_m \times \text{stage\_weeks}), 0.55)$，裁剪到 $[0.5, 80]$；各模块阶段平均投入为 reading 9、listening 8、speaking 5、writing 6 小时；
6. **瓶颈效应噪声**：$\sigma = \sigma_\Delta \times \max(0.15, (30 - s)/30)$——越接近满分噪声越小；
7. **观测分数**：$\Delta_{\text{obs}} = \mu + N(0, \sigma)$，`score_after = clip(score_before + Δ_obs, 0, 30)`，`improvement = score_after − score_before`（保留两位小数）。

个人演示数据（`prepare_personal_data`，seed=7）：客户 `level=4`、学习效率 $r=0.6$（比平均水平快约 $e^{0.6} \approx 1.82$ 倍），已备考 3 个阶段但只有部分模块有记录（阅读 3 期、听力 2 期、写作 1 期、口语未开始），体现"个人数据稀少且不完整"的真实场景。

## 3. 群体数据 vs 个人数据

| 维度 | 群体数据（cohort） | 个人数据（personal） |
| --- | --- | --- |
| 整理函数 | `prepare_cohort_data(n_students=3000, seed=42)` | `prepare_personal_data(seed=7)` |
| 规模 | 数千名学生 × 4–8 阶段 × 4 模块（数万行） | 单个客户、稀疏记录（演示为 6 行、3 个模块） |
| `student_id` | 每名学生唯一（`S00001`…） | 固定 `"client"` |
| 覆盖模块 | 四个模块全覆盖 | 可能缺失模块（如演示缺 speaking） |
| 用途 | 训练基础模型（`fit_base_model`） | 个性化参数估计（`fit_personal_params`） |
| 数据流向 | 本地 CSV / API `rows` / AWS `DATA_BUCKET` → SageMaker | API `personal_rows` / DynamoDB `STUDENTS_TABLE` 画像 |
| 处理差异 | 训练前剔除 `student_id == "client"` 的行 | 缺失字段自动补齐（`rows_to_frame`：`level=3.5`、`stage_weeks=2`、`improvement = score_after − score_before`） |

## 4. 示例行

**群体数据**（`data/generated/cohort_demo.csv` 前 3 行，3000 名学生、seed=42）：

```text
student_id,level,stage,stage_weeks,module,hours,score_before,score_after,improvement
S00001,4,1,3,listening,20.17,18.9,21.6,2.7
S00001,4,1,3,speaking,9.38,16.13,17.65,1.52
S00001,4,1,3,reading,41.41,16.66,21.98,5.32
```

**个人数据**（`data/generated/personal_demo.csv`，演示客户，共 6 行）：

```text
student_id,level,stage,stage_weeks,module,hours,score_before,score_after,improvement
client,4,1,2,reading,14.34,19.0,25.66,6.66
client,4,1,2,listening,16.49,18.36,25.45,7.09
client,4,1,2,writing,9.38,16.67,20.33,3.66
client,4,2,2,reading,23.0,25.66,29.19,3.53
client,4,2,2,listening,16.87,25.45,27.98,2.53
client,4,3,3,reading,26.61,29.19,29.97,0.78
```

个人数据第 1 行可读作："客户（level=4）在第 1 阶段（2 周）为阅读投入 14.34 小时，分数从 19.0 提升到 25.66（+6.66 分）"。

## 5. CSV 格式说明与 AWS 对接

- **列**：严格按 `COHORT_COLUMNS` 顺序的 9 列表头，一行一条记录（某学生某阶段某模块）；`to_csv(..., index=False)` 不写索引列；
- **编码**：UTF-8；数值保留两位小数；
- **读写入口**：`schema.read_cohort_csv`（读取并校验）、`schema.write_cohort_csv`（校验后落盘）、`dataset.save_prepared_datasets`（整理演示三件套：`cohort_demo.csv` / `personal_demo.csv` / `reference_params.json`）；
- **本地训练对接**：`train_local.py --cohort data/generated/cohort_demo.csv`；
- **Web 端对接**：`web/index.html` 上传 CSV 后在前端把行转换为对象数组，经 `POST /v1/train` 的 `rows` 字段提交（后端 `train_service` 对缺失 `student_id` / `improvement` 的行自动补齐并校验）；
- **AWS S3 对接**：把群体 CSV 上传到 `DATA_BUCKET`（默认键 `cohort/cohort.csv`）——`train_trigger` 仅接受 `.csv` 对象（否则返回 400），并以 `train` 通道（`S3DataSource: S3Prefix`）传给 SageMaker；`aws/sagemaker/train.py` 从 `SM_CHANNEL_TRAIN` 目录读取**第一个** `*.csv` 文件进行训练，因此上传到数据湖的 CSV 与本地 schema 必须一致；
- **校验兜底**：所有读取路径（本地 CSV、API rows、SageMaker 通道）都会经过 `validate_df`（字段齐全、模块合法、分数 $[0,30]$、小时非负），非法数据在训练/推荐前被拦截。
