"""数据准备模块：把提前收集的托福备考数据整理为训练/个性化可用的数据集。

本项目使用的原始数据是**提前收集的托福备考数据**（数千名学生在各备考阶段
对各模块的投入小时与分数提升记录，见 data/generated/ 下的 CSV）。本模块
负责把这些预收集的数据整理为统一 schema 的训练集与个人记录集，并抽取
演示数据集：

    预期分数提升  Δ = A_m · exp(r_s + γ_m·(level-3.5)) · ln(1 + h/B_m) · (1 - s/C_m)

其中（参数含义与模型层的学习曲线一致）：
    A_m    —— 模块 m 的渐近提升上限（基础模型要学到的全局参数）
    B_m    —— 模块 m 的半饱和小时数（边际收益衰减速度，全局参数）
    γ_m    —— 模块 m 对英语基础水平的敏感度（全局参数）
    r_s    —— 学生 s 的潜在学习效率（隐藏变量，个体差异）
    h      —— 该阶段在该模块投入的小时数
    s      —— 该阶段开始时该模块分数
    C_m    —— 模块满分（30）

观测记录 = 预期提升 + 观测噪声（越接近满分，记录噪声越小，体现“瓶颈效应”）。

该模块产出两类数据（与需求对应）：
  1. 群体数据 cohort：数千名学生的多阶段记录 —— 用于训练基础模型；
  2. 个人数据 personal：某一位客户稀疏的个人备考记录 —— 用于个性化参数估计。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from toefl_ml.config import (
    COL_HOURS,
    COL_IMPROVEMENT,
    COL_LEVEL,
    COL_MODULE,
    COL_SCORE_AFTER,
    COL_SCORE_BEFORE,
    COL_STAGE,
    COL_STAGE_WEEKS,
    COL_STUDENT_ID,
    COHORT_COLUMNS,
    LEVEL_CENTER,
    MODULE_IDS,
    PERSONAL_STUDENT_ID,
)

# ---------------------------------------------------------------------------
# 基准规律参数 —— 基于预收集数据整理的参考规律
# （测试中用于验证基础模型能否“还原”数据中的规律）
# ---------------------------------------------------------------------------
REFERENCE_PARAMS: Dict[str, dict] = {
    "modules": {
        "reading": {"A": 7.5, "B": 5.0, "gamma": 0.05},
        "listening": {"A": 7.0, "B": 6.0, "gamma": 0.04},
        "writing": {"A": 6.0, "B": 8.0, "gamma": 0.06},
        "speaking": {"A": 5.0, "B": 9.0, "gamma": 0.08},
    },
    "sigma_r": 0.35,
    "sigma_delta": 0.8,
}

# 各模块起步分数基准（与水平相关）
_LEVEL_BASE = 11.0
_LEVEL_SLOPE = 2.0
_MODULE_OFFSET = {"reading": 2.0, "listening": 1.0, "writing": 0.0, "speaking": -2.0}

# 各模块每个阶段的平均投入小时数
_AVG_STAGE_HOURS = {"reading": 9.0, "listening": 8.0, "speaking": 5.0, "writing": 6.0}

_LEVEL_WEIGHTS = np.array([0.5, 1.5, 2.5, 2.5, 1.5, 0.5])  # 中间水平的学生更多


def expected_improvement(
    module: str,
    r: float,
    level: float,
    hours: float,
    score_before: float,
    params: Optional[Dict[str, dict]] = None,
    max_score: float = 30.0,
) -> float:
    """按学习曲线规律计算期望分数提升。params=None 时使用 REFERENCE_PARAMS。"""
    p = (params or REFERENCE_PARAMS)["modules"][module]
    ceiling_factor = max(1e-6, (max_score - score_before) / max_score)
    return (
        p["A"]
        * np.exp(r + p["gamma"] * (level - LEVEL_CENTER))
        * np.log1p(hours / p["B"])
        * ceiling_factor
    )


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def prepare_cohort_data(n_students: int = 3000, seed: int = 42) -> pd.DataFrame:
    """整理预收集的群体备考数据（数千名学生 × 多阶段 × 4 模块）。"""
    rng = _rng(seed)
    params = REFERENCE_PARAMS
    sigma_r = params["sigma_r"]
    sigma_delta = params["sigma_delta"]

    rows: list[dict] = []
    for sid in range(1, n_students + 1):
        level = int(rng.choice(np.arange(1, 7), p=_LEVEL_WEIGHTS / _LEVEL_WEIGHTS.sum()))
        r = rng.normal(0.0, sigma_r)

        # 各模块起步分数
        score: Dict[str, float] = {}
        for m in MODULE_IDS:
            base = _LEVEL_BASE + _LEVEL_SLOPE * (level - 1) + _MODULE_OFFSET[m]
            score[m] = float(np.clip(rng.normal(base, 1.2), 8.0, 26.0))

        # 阶段数 4-8，每阶段 2-3 周
        n_stages = int(rng.integers(4, 9))
        for stage in range(1, n_stages + 1):
            stage_weeks = int(rng.integers(2, 4))
            for m in MODULE_IDS:
                # 投入小时数：围绕模块平均值的对数正态分布，偶有高强度
                avg = _AVG_STAGE_HOURS[m]
                hours = float(np.clip(rng.lognormal(np.log(avg * stage_weeks), 0.55), 0.5, 80.0))
                mu = expected_improvement(m, r, level, hours, score[m], params)
                # 瓶颈效应：越接近满分，记录噪声越小
                sigma = sigma_delta * max(0.15, (30.0 - score[m]) / 30.0)
                delta = mu + rng.normal(0.0, sigma)
                s_after_raw = float(np.clip(score[m] + delta, 0.0, 30.0))
                s_before_r = round(score[m], 2)
                s_after_r = round(s_after_raw, 2)
                rows.append(
                    {
                        COL_STUDENT_ID: f"S{sid:05d}",
                        COL_LEVEL: level,
                        COL_STAGE: stage,
                        COL_STAGE_WEEKS: stage_weeks,
                        COL_MODULE: m,
                        COL_HOURS: round(hours, 2),
                        COL_SCORE_BEFORE: s_before_r,
                        COL_SCORE_AFTER: s_after_r,
                        COL_IMPROVEMENT: round(s_after_r - s_before_r, 2),
                    }
                )
                score[m] = s_after_raw

    df = pd.DataFrame(rows, columns=list(COHORT_COLUMNS))
    return df


def prepare_personal_data(seed: int = 7) -> pd.DataFrame:
    """整理一位客户的稀疏个人备考记录（个性化用）。

    客户画像：level=4，学习效率 r=0.6（比平均水平快约 82%），
    已备考 3 个阶段，但只有部分模块有记录（阅读 3 期、听力 2 期、写作 1 期、
    口语未开始）——体现“个人数据稀少且不完整”的真实场景。
    """
    rng = _rng(seed)
    params = REFERENCE_PARAMS
    level = 4
    r = 0.6
    sigma_delta = params["sigma_delta"]

    score: Dict[str, float] = {
        "reading": float(np.clip(rng.normal(_LEVEL_BASE + _LEVEL_SLOPE * 3 + _MODULE_OFFSET["reading"], 1.2), 8.0, 26.0)),
        "listening": float(np.clip(rng.normal(_LEVEL_BASE + _LEVEL_SLOPE * 3 + _MODULE_OFFSET["listening"], 1.2), 8.0, 26.0)),
        "writing": float(np.clip(rng.normal(_LEVEL_BASE + _LEVEL_SLOPE * 3 + _MODULE_OFFSET["writing"], 1.2), 8.0, 26.0)),
        "speaking": float(np.clip(rng.normal(_LEVEL_BASE + _LEVEL_SLOPE * 3 + _MODULE_OFFSET["speaking"], 1.2), 8.0, 26.0)),
    }

    # 观测计划：{stage: [modules]}
    plan = {
        1: ["reading", "listening", "writing"],
        2: ["reading", "listening"],
        3: ["reading"],
    }
    rows: list[dict] = []
    for stage, mods in plan.items():
        stage_weeks = 2 if stage < 3 else 3
        for m in mods:
            hours = float(np.clip(rng.lognormal(np.log(_AVG_STAGE_HOURS[m] * stage_weeks), 0.5), 1.0, 60.0))
            mu = expected_improvement(m, r, level, hours, score[m], params)
            sigma = sigma_delta * max(0.15, (30.0 - score[m]) / 30.0)
            delta = mu + rng.normal(0.0, sigma)
            s_after_raw = float(np.clip(score[m] + delta, 0.0, 30.0))
            s_before_r = round(score[m], 2)
            s_after_r = round(s_after_raw, 2)
            rows.append(
                {
                    COL_STUDENT_ID: PERSONAL_STUDENT_ID,
                    COL_LEVEL: level,
                    COL_STAGE: stage,
                    COL_STAGE_WEEKS: stage_weeks,
                    COL_MODULE: m,
                    COL_HOURS: round(hours, 2),
                    COL_SCORE_BEFORE: s_before_r,
                    COL_SCORE_AFTER: s_after_r,
                    COL_IMPROVEMENT: round(s_after_r - s_before_r, 2),
                }
            )
            score[m] = s_after_raw

    df = pd.DataFrame(rows, columns=list(COHORT_COLUMNS))
    return df


def save_prepared_datasets(out_dir: str | Path = "data/generated", cohort_n: int = 3000, seed: int = 42) -> Dict[str, str]:
    """整理并落盘演示数据集（预收集数据的样例集），返回路径字典。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cohort = prepare_cohort_data(n_students=cohort_n, seed=seed)
    personal = prepare_personal_data(seed=7)

    cohort_path = out / "cohort_demo.csv"
    personal_path = out / "personal_demo.csv"
    cohort.to_csv(cohort_path, index=False)
    personal.to_csv(personal_path, index=False)

    (out / "reference_params.json").write_text(json.dumps(REFERENCE_PARAMS, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "cohort": str(cohort_path),
        "personal": str(personal_path),
        "reference_params": str(out / "reference_params.json"),
    }


if __name__ == "__main__":
    paths = save_prepared_datasets()
    for k, v in paths.items():
        print(f"{k}: {v}")
