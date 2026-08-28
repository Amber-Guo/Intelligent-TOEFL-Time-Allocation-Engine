"""个性化：把“群体基础模型”适配到单个客户。

核心思想 —— 部分池化（partial pooling）：
    客户的潜在学习效率 r 的后验由两部分决定：
        似然（个人观测数据：各模块的投入与提升）
        先验（群体基础模型学到的 r ~ N(0, σ_r²)）
    个人数据越少，估计越被拉向群体均值（收缩，shrinkage）；
    个人数据越多，估计越接近个人数据的 MLE。
    这正好匹配需求：“大量群体数据建基础模型 + 少量个人数据形成个人参数”。

后验采用拉普拉斯近似（Laplace approximation）：
    r̂ = argmax_r log P(r | 个人数据, 模型)
    σ_post² = 1 / (Σ_k (∂μ_k/∂r)²/σ_Δ² + 1/σ_r²)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from toefl_ml.config import LEVEL_CENTER, MODULE_IDS
from toefl_ml.data.schema import validate_df
from toefl_ml.models.base import ModelParams, predict_delta

R_BOUND = 3.0


@dataclass
class PersonalParams:
    """客户个人参数。"""

    r_hat: float                 # 客户潜在学习效率的后验众数
    sigma_r_post: float          # 后验标准差（不确定性）
    shrinkage: float             # 后验方差缩减比 ∈ [0,1)：=1-σ_post²/σ_r²。
                                 # 个人数据越少 → σ_post²≈σ_r² → shrinkage≈0（无信息，r̂ 退回群体均值 0）；
                                 # 个人数据越多 → σ_post²→0 → shrinkage→1（后验集中，r̂≈个人 MLE）
    n_obs: int                   # 个人观测行数
    level: float
    a_effective: Dict[str, float]  # 各模块个人化渐近参数 A_m·exp(r̂+γ_m(level-center))
    model_fingerprint: str = ""

    def to_dict(self) -> dict:
        return {
            "r_hat": round(self.r_hat, 4),
            "sigma_r_post": round(self.sigma_r_post, 5),
            "shrinkage": round(self.shrinkage, 4),
            "n_obs": self.n_obs,
            "level": self.level,
            "a_effective": {m: round(v, 4) for m, v in self.a_effective.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PersonalParams":
        return cls(
            r_hat=d["r_hat"],
            sigma_r_post=d.get("sigma_r_post", 0.0),
            shrinkage=d.get("shrinkage", 0.0),
            n_obs=d.get("n_obs", 0),
            level=d.get("level", LEVEL_CENTER),
            a_effective=d.get("a_effective", {}),
            model_fingerprint=d.get("model_fingerprint", ""),
        )


def fit_personal_params(
    model: ModelParams,
    personal_df: pd.DataFrame,
    level: Optional[float] = None,
    r0: Optional[float] = None,
) -> PersonalParams:
    """基于基础模型与个人观测数据估计客户个人参数。

    参数:
        model:       群体基础模型
        personal_df: 客户个人的备考记录（schema 与群体数据一致）
        level:       客户英语基础水平（1-6）；默认取数据众数，缺失时用 3.5
        r0:          优化初值；默认取 MLE（无个人数据时退化为 0）
    """
    personal_df = validate_df(personal_df)
    if level is None:
        if not personal_df.empty and personal_df["level"].notna().any():
            level = float(personal_df["level"].mode().iloc[0])
        else:
            level = LEVEL_CENTER

    n_obs = len(personal_df)
    if n_obs == 0:
        # 无个人数据：退化为群体平均 + 完整先验不确定性
        return PersonalParams(
            r_hat=0.0,
            sigma_r_post=model.sigma_r,
            shrinkage=0.0,
            n_obs=0,
            level=level,
            a_effective={
                m: model.modules[m].A * np.exp(model.modules[m].gamma * (level - model.level_center))
                for m in MODULE_IDS
            },
        )

    modules = personal_df["module"].to_numpy()
    hours = personal_df["hours"].to_numpy(float)
    score = personal_df["score_before"].to_numpy(float)
    delta = personal_df["improvement"].to_numpy(float)
    sigma_d = model.sigma_delta

    # 每行在 r 下的均值（仅 r 相关的部分是 A_m·exp(γ(level-center))·ln·ceil 的乘积）
    base = np.empty(n_obs)
    for i in range(n_obs):
        p = model.modules[modules[i]]
        ceiling = max(1e-6, (model.max_score - score[i]) / model.max_score)
        base[i] = p.A * np.log1p(hours[i] / p.B) * ceiling
    base *= np.exp(
        np.array([model.modules[m].gamma for m in modules]) * (level - model.level_center)
    )

    def neg_log_post(r: float) -> float:
        mu = base * np.exp(r)
        return 0.5 * float(np.sum(((delta - mu) / sigma_d) ** 2)) + 0.5 * (r / model.sigma_r) ** 2

    if r0 is None:
        # MLE（无先验）：r_ml = ln(ΣΔ·base / Σ base²)，更接近真值，便于快速收敛
        r0 = float(np.log(max(np.sum(delta * base) / max(np.sum(base * base), 1e-12), 1e-6)))

    res = minimize_scalar(neg_log_post, bounds=(-R_BOUND, R_BOUND), method="bounded",
                          options={"xatol": 1e-6})
    r_hat = float(res.x) if np.isfinite(res.fun) else float(np.clip(r0, -R_BOUND, R_BOUND))

    # 拉普拉斯后验方差：H = Σ (∂μ/∂r)²/σ_Δ² + 1/σ_r²，∂μ/∂r = μ
    mu = base * np.exp(r_hat)
    fisher = float(np.sum((mu / sigma_d) ** 2)) + 1.0 / (model.sigma_r**2)
    sigma_post = float(np.sqrt(1.0 / fisher))

    shrinkage = 1.0 - (sigma_post**2) / (model.sigma_r**2)
    a_eff = {
        m: model.modules[m].A * float(np.exp(r_hat + model.modules[m].gamma * (level - model.level_center)))
        for m in MODULE_IDS
    }
    return PersonalParams(
        r_hat=r_hat,
        sigma_r_post=sigma_post,
        shrinkage=float(np.clip(shrinkage, 0.0, 0.9999)),
        n_obs=n_obs,
        level=level,
        a_effective=a_eff,
    )


def sample_personal_r(params: PersonalParams, n: int = 500, seed: int = 0) -> np.ndarray:
    """从后验 r ~ N(r̂, σ_post²) 抽样（用于置信区间）。"""
    rng = np.random.default_rng(seed)
    return rng.normal(params.r_hat, params.sigma_r_post, size=n)


def predicted_gain_for_r(model: ModelParams, r: float, level: float, module: str, hours: float, score: float) -> float:
    """给定一个 r 值，预测某模块投入 hours 小时的总分提升。"""
    return predict_delta(model, module, r, level, hours, score)


def save_personal_params(params: PersonalParams, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(params.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def load_personal_params(path: str | Path) -> PersonalParams:
    return PersonalParams.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
