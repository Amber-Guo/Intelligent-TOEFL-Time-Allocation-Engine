"""基础模型：模块级学习曲线（分层模型）。

模型形式（对每个模块 m、学生 s、阶段 k）：

    Δ_{s,m,k} = A_m · exp(r_s + γ_m·(level_s − level_center))
                · ln(1 + h_{s,m,k} / B_m) · (1 − s_{s,m,k} / C_m) + ε

    ε ~ N(0, σ_Δ²)

参数含义：
    A_m    模块 m 的渐近提升上限（“平均学生”在 0 分起步时的单阶段最大提升）
    B_m    半饱和小时数：投入 B_m 小时可获得约 69% 的渐近提升（边际收益衰减速度）
    γ_m    对英语基础水平的敏感度（水平越高，单位时间收益越高）
    r_s    学生 s 的潜在学习效率（隐藏变量，N(0, σ_r²) 分层先验）
    C_m    模块满分（30）

拟合方法 —— 块坐标下降 + 经验贝叶斯：
    1. 学生步：固定全局参数，对每个学生做“过原点 OLS”（解析解）估计 r_s；
    2. 中心化：把 r_s 均值归零并相应缩放 A_m（保证 A_m 可解释为平均学生）；
    3. 模块步：固定 r_s，对每个模块用 L-BFGS-B 拟合 (A_m, B_m, γ_m)；
    4. 迭代若干轮收敛；σ_r、σ_Δ 由残差/随机效应经验估计。

该“群体基础模型 + 个体参数”的两级结构正是本项目分层个性化的核心。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import nan
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from toefl_ml.config import (
    DEFAULT_MAX_SCORE,
    LEVEL_CENTER,
    MODULE_IDS,
    PERSONAL_STUDENT_ID,
)
from toefl_ml.data.schema import validate_df

R_CLAMP = 3.0  # r 的取值边界（对数尺度）
_LOGA_BOUNDS = (-1.5, 3.5)  # A ∈ [0.22, 33]
_LOGB_BOUNDS = (-0.5, 3.5)  # B ∈ [0.6, 33]
_GAMMA_BOUNDS = (-0.3, 0.3)


@dataclass
class ModuleParams:
    A: float
    B: float
    gamma: float

    def to_dict(self) -> dict:
        return {"A": round(self.A, 4), "B": round(self.B, 4), "gamma": round(self.gamma, 4)}


@dataclass
class ModelParams:
    """基础模型参数（群体层面）。"""

    modules: Dict[str, ModuleParams]
    sigma_r: float = 0.35
    sigma_delta: float = 0.9
    level_center: float = LEVEL_CENTER
    max_score: float = DEFAULT_MAX_SCORE
    n_students: int = 0
    n_rows: int = 0
    rmse: float = nan
    r2: float = nan
    n_iter: int = 0
    converged: bool = True

    def to_dict(self) -> dict:
        return {
            "modules": {m: p.to_dict() for m, p in self.modules.items()},
            "sigma_r": round(self.sigma_r, 5),
            "sigma_delta": round(self.sigma_delta, 5),
            "level_center": self.level_center,
            "max_score": self.max_score,
            "n_students": self.n_students,
            "n_rows": self.n_rows,
            "rmse": round(self.rmse, 5) if self.rmse == self.rmse else None,
            "r2": round(self.r2, 5) if self.r2 == self.r2 else None,
            "n_iter": self.n_iter,
            "converged": self.converged,
            "model_type": "hierarchical_learning_curve_v1",
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ModelParams":
        return cls(
            modules={m: ModuleParams(**p) for m, p in d["modules"].items()},
            sigma_r=d.get("sigma_r", 0.35),
            sigma_delta=d.get("sigma_delta", 0.9),
            level_center=d.get("level_center", LEVEL_CENTER),
            max_score=d.get("max_score", DEFAULT_MAX_SCORE),
            n_students=d.get("n_students", 0),
            n_rows=d.get("n_rows", 0),
            rmse=d.get("rmse") or nan,
            r2=d.get("r2") or nan,
            n_iter=d.get("n_iter", 0),
            converged=d.get("converged", True),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelParams":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(d)


# ---------------------------------------------------------------------------
# 预测
# ---------------------------------------------------------------------------
def predict_delta(
    model: ModelParams,
    module: str,
    r: float,
    level: float,
    hours: float,
    score_before: float,
) -> float:
    """按模型计算期望分数提升。"""
    p = model.modules[module]
    ceiling = max(1e-6, (model.max_score - score_before) / model.max_score)
    return (
        p.A
        * np.exp(r + p.gamma * (level - model.level_center))
        * np.log1p(hours / p.B)
        * ceiling
    )


def _module_components(model: ModelParams, df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """预计算每个模块行的成分 c_i = A·ln(1+h/B)·(1-s/C)·exp(γ(level-center))。"""
    comps: Dict[str, np.ndarray] = {}
    for m in MODULE_IDS:
        sub = df[df["module"] == m]
        p = model.modules[m]
        c = (
            p.A
            * np.log1p(sub["hours"].to_numpy(float) / p.B)
            * np.maximum(1e-6, (model.max_score - sub["score_before"].to_numpy(float)) / model.max_score)
            * np.exp(p.gamma * (sub["level"].to_numpy(float) - model.level_center))
        )
        comps[m] = c
    return comps


# ---------------------------------------------------------------------------
# 拟合
# ---------------------------------------------------------------------------
def fit_base_model(
    df: pd.DataFrame,
    n_iter: int = 5,
    init: Optional[Dict[str, ModuleParams]] = None,
    verbose: bool = False,
) -> Tuple[ModelParams, Dict[str, float]]:
    """拟合基础模型。

    返回 (ModelParams, 学生随机效应 {student_id: r})。
    """
    df = validate_df(df)
    df = df[df["student_id"] != PERSONAL_STUDENT_ID]  # 个人数据不应进入群体训练
    n_students = df["student_id"].nunique()
    if n_students < 5:
        raise ValueError(f"群体数据学生数过少: {n_students}（至少 5 人）")

    # 初始化
    modules: Dict[str, ModuleParams] = {}
    if init is not None:
        modules = {m: ModuleParams(**init[m].__dict__) for m in MODULE_IDS}
    else:
        modules = {m: ModuleParams(A=4.0, B=6.0, gamma=0.0) for m in MODULE_IDS}

    model = ModelParams(modules=modules, n_students=n_students, n_rows=len(df))

    # 学生 id -> 索引
    student_ids = df["student_id"].unique()
    sid_to_idx = {sid: i for i, sid in enumerate(student_ids)}
    sidx = df["student_id"].map(sid_to_idx).to_numpy(int)

    # 每个模块的拟合数据
    module_data = {}
    for m in MODULE_IDS:
        sub = df[df["module"] == m]
        module_data[m] = {
            "h": sub["hours"].to_numpy(float),
            "s": sub["score_before"].to_numpy(float),
            "delta": sub["improvement"].to_numpy(float),
            "level": sub["level"].to_numpy(float),
            "sidx": sub["student_id"].map(sid_to_idx).to_numpy(int),
        }

    r = np.zeros(n_students)

    def student_step() -> None:
        """学生步：对每个学生做解析 OLS（过原点）估计 r_s。"""
        comps = _module_components(model, df)
        # 每行成分 c 与其学生索引对齐
        c_all = np.concatenate([comps[m] for m in MODULE_IDS])
        sidx_all = np.concatenate([module_data[m]["sidx"] for m in MODULE_IDS])
        delta_all = np.concatenate([module_data[m]["delta"] for m in MODULE_IDS])

        # z* = Σ Δc / Σ c²
        num = np.zeros(n_students)
        den = np.zeros(n_students)
        np.add.at(num, sidx_all, delta_all * c_all)
        np.add.at(den, sidx_all, c_all * c_all)
        z = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 1.0)
        r_new = np.clip(np.log(np.maximum(z, 1e-6)), -R_CLAMP, R_CLAMP)
        r[:] = r_new

    def recenter() -> None:
        """把 r 均值归零，并把缩放吸收进 A_m（保持预测不变、参数可解释）。"""
        c = float(np.mean(r))
        if abs(c) > 1e-9:
            r[:] = r - c  # 就地更新，避免局部变量遮蔽
            for m in MODULE_IDS:
                model.modules[m].A *= float(np.exp(c))

    def module_step() -> None:
        """模块步：对每个模块拟合 (A, B, γ)。"""
        for m in MODULE_IDS:
            d = module_data[m]
            p = model.modules[m]
            x0 = np.array([np.log(max(p.A, 1e-3)), np.log(max(p.B, 1e-3)), p.gamma])

            def loss(x: np.ndarray) -> float:
                A, B, gamma = np.exp(x[0]), np.exp(x[1]), x[2]
                mu = A * np.exp(r[d["sidx"]] + gamma * (d["level"] - model.level_center)) * np.log1p(d["h"] / B) * np.maximum(
                    1e-6, (model.max_score - d["s"]) / model.max_score
                )
                return float(np.mean((d["delta"] - mu) ** 2))

            res = minimize(
                loss,
                x0,
                method="L-BFGS-B",
                bounds=[_LOGA_BOUNDS, _LOGB_BOUNDS, _GAMMA_BOUNDS],
                options={"maxiter": 200},
            )
            if res.success or np.isfinite(res.fun):
                model.modules[m] = ModuleParams(
                    A=float(np.exp(res.x[0])),
                    B=float(np.exp(res.x[1])),
                    gamma=float(res.x[2]),
                )
            else:
                raise RuntimeError(f"模块 {m} 拟合失败: {res.message}")

    for it in range(n_iter):
        student_step()
        recenter()
        module_step()
        if verbose:
            rmse = _rmse(model, df)
            print(f"  iter {it + 1}/{n_iter}  rmse={rmse:.4f}")

    # 经验贝叶斯：σ_r、σ_Δ
    model.n_iter = n_iter
    if n_students > 1:
        model.sigma_r = float(np.std(r, ddof=1))
    resid = _residuals(model, df)
    model.sigma_delta = float(np.sqrt(np.mean(resid**2)))
    model.rmse = float(model.sigma_delta)
    model.r2 = _r2(model, df)

    r_dict = {sid: float(r[idx]) for sid, idx in sid_to_idx.items()}
    return model, r_dict


# ---------------------------------------------------------------------------
# 评估辅助
# ---------------------------------------------------------------------------
def _residuals(model: ModelParams, df: pd.DataFrame) -> np.ndarray:
    comps = _module_components(model, df)
    r_lookup = _r_from_df(model, df)
    mu = np.empty(len(df))
    for m in MODULE_IDS:
        mask = (df["module"] == m).to_numpy()
        p = model.modules[m]
        sub = df[mask]
        mu[mask] = (
            p.A
            * np.exp(r_lookup[mask] + p.gamma * (sub["level"].to_numpy(float) - model.level_center))
            * np.log1p(sub["hours"].to_numpy(float) / p.B)
            * np.maximum(1e-6, (model.max_score - sub["score_before"].to_numpy(float)) / model.max_score)
        )
    return df["improvement"].to_numpy(float) - mu


def _r_from_df(model: ModelParams, df: pd.DataFrame) -> np.ndarray:
    """按拟合目标（学生步的解析 OLS）计算每行对应的 r 值。"""
    comps = _module_components(model, df)
    c_all = comps  # dict per module; need per-row
    row_c = np.empty(len(df))
    for m in MODULE_IDS:
        mask = (df["module"] == m).to_numpy()
        row_c[mask] = comps[m]
    delta = df["improvement"].to_numpy(float)
    # 按学生聚合
    sids = df["student_id"].to_numpy()
    out = np.zeros(len(df))
    for sid in np.unique(sids):
        msk = sids == sid
        c = row_c[msk]
        z = np.sum(delta[msk] * c) / max(np.sum(c * c), 1e-12)
        out[msk] = np.clip(np.log(max(z, 1e-6)), -R_CLAMP, R_CLAMP)
    return out


def _rmse(model: ModelParams, df: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean(_residuals(model, df) ** 2)))


def _r2(model: ModelParams, df: pd.DataFrame) -> float:
    y = df["improvement"].to_numpy(float)
    ss_res = float(np.sum(_residuals(model, df) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else nan
