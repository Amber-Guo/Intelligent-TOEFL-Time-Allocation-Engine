"""最优时间分配优化器。

问题（对客户剩余备考期）：
    给定总可用小时预算 T，把时间分配到 4 个模块，最大化预测的总分提升：

        max  Σ_m  G_m(t_m) = Σ_m  w_m · ln(1 + t_m / B_m)
        s.t. Σ_m t_m ≤ T,  t_m ≥ 0,  t_m ≤ cap_m（可选）

    其中 w_m = A'_m·(1 − s_m / C_m) 是“个人化 + 瓶颈调整”后的单位效率系数，
    B_m 是半饱和小时数，s_m 是当前分数，C_m = 30。

该问题为可分离凹最大化 → KKT 条件给出“注水（water-filling）”解：
    t_m(λ) = max(0, w_m/λ − B_m)，λ 为使 Σ t_m(λ) = T 的水位。
    语义：把每一小时投给当前边际收益最高的模块，直到各模块边际收益相等。

实现：
    1. 对 λ 做二分求根（模块带 cap 时迭代钳制）；
    2. 输出分配、预测提升、边际收益与“均分法”基线对比。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from toefl_ml.config import MODULE_IDS

EPS = 1e-9
MAX_BISECT_ITER = 200


@dataclass
class AllocationResult:
    hours: Dict[str, float]          # 每模块分配小时数
    gains: Dict[str, float]          # 每模块预测提升（分）
    marginals: Dict[str, float]      # 每模块最后一小时的边际收益（分/小时）
    total_hours: float
    total_gain: float
    baseline_hours: Dict[str, float]  # 均分基线
    baseline_gain: float
    improvement_vs_baseline: float    # 相对均分基线的提升（分）
    budget_unused: float              # 因 cap 未能用完的预算
    lambda_star: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "hours": {m: round(v, 2) for m, v in self.hours.items()},
            "gains": {m: round(v, 2) for m, v in self.gains.items()},
            "marginals": {m: round(v, 4) for m, v in self.marginals.items()},
            "total_hours": round(self.total_hours, 2),
            "total_gain": round(self.total_gain, 2),
            "baseline_hours": {m: round(v, 2) for m, v in self.baseline_hours.items()},
            "baseline_gain": round(self.baseline_gain, 2),
            "improvement_vs_baseline": round(self.improvement_vs_baseline, 2),
            "budget_unused": round(self.budget_unused, 2),
            "lambda_star": round(self.lambda_star, 6) if self.lambda_star else None,
        }


def _gain(w: float, B: float, t: float) -> float:
    return w * np.log1p(t / B)


def _marginal(w: float, B: float, t: float) -> float:
    return w / (B + t)


def _solve_water_filling(
    w: Dict[str, float],
    B: Dict[str, float],
    cap: Dict[str, float],
    budget: float,
) -> tuple[Dict[str, float], float]:
    """注水求解。返回 (分配, λ*)。budget 必须已按 cap 处理过。"""
    active = [m for m in MODULE_IDS if w[m] > EPS and cap[m] > EPS]
    t = {m: 0.0 for m in MODULE_IDS}
    if budget <= EPS or not active:
        return t, 0.0

    remaining = budget
    lambda_star = 0.0
    for _ in range(len(active) + 1):  # 每轮最多钳制一个模块到 cap
        if remaining <= EPS or not active:
            break

        # 最大可吸收：Σ (w/λ - B) 在 λ→0 时 → ∞；若带 cap，则受 Σ cap 限制
        max_absorb = sum(cap[m] for m in active)
        if remaining >= max_absorb - EPS:
            for m in active:
                t[m] = cap[m]
            remaining -= max_absorb
            active = []
            break

        # 二分求 λ：Σ_{active} max(0, w_m/λ - B_m) = remaining
        lo, hi = EPS, max(w[m] / max(B[m], EPS) for m in active) * (1 + 1e-3) + EPS
        for _ in range(MAX_BISECT_ITER):
            mid = 0.5 * (lo + hi)
            total = sum(max(0.0, w[m] / mid - B[m]) for m in active)
            if total > remaining:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        lambda_star = lam

        new_t = {m: max(0.0, w[m] / lam - B[m]) for m in active}
        # 钳制超 cap 的模块
        clipped = [m for m in active if new_t[m] > cap[m] + EPS]
        if clipped:
            for m in clipped:
                t[m] = cap[m]
                remaining -= cap[m]
                active.remove(m)
            continue
        # 钳制为负的模块（应不会发生，因 max(0,·)）
        zeroed = [m for m in active if new_t[m] <= EPS]
        for m in zeroed:
            active.remove(m)
        for m in active:
            t[m] = new_t[m]
        remaining = 0.0
        break
    return t, lambda_star


def optimal_allocation(
    w: Dict[str, float],
    B: Dict[str, float],
    cap: Optional[Dict[str, float]] = None,
    budget: float = 0.0,
) -> AllocationResult:
    """求最优时间分配。

    参数:
        w:      每模块效率系数 w_m = A'_m·(1 - s_m/30)
        B:      每模块半饱和小时数
        cap:    每模块小时数上限（None → 默认 500h，近似无界）
        budget: 剩余备考总小时数
    """
    cap = cap or {m: 500.0 for m in MODULE_IDS}
    budget = max(0.0, float(budget))

    t, lam = _solve_water_filling(w, B, cap, budget)
    total_used = sum(t.values())
    budget_unused = max(0.0, budget - total_used)

    gains = {m: _gain(w[m], B[m], t[m]) for m in MODULE_IDS}
    marginals = {m: _marginal(w[m], B[m], t[m]) for m in MODULE_IDS}

    # 均分基线：有正效率的模块均分预算
    pos = [m for m in MODULE_IDS if w[m] > EPS]
    baseline_hours = {m: (budget / len(pos) if m in pos else 0.0) for m in MODULE_IDS}
    baseline_gain = sum(_gain(w[m], B[m], baseline_hours[m]) for m in MODULE_IDS)

    return AllocationResult(
        hours=t,
        gains=gains,
        marginals=marginals,
        total_hours=total_used,
        total_gain=sum(gains.values()),
        baseline_hours=baseline_hours,
        baseline_gain=baseline_gain,
        improvement_vs_baseline=sum(gains.values()) - baseline_gain,
        budget_unused=budget_unused,
        lambda_star=lam,
    )


def weekly_plan(
    allocation: AllocationResult,
    weeks_left: float,
    max_hours_per_week: float = 40.0,
) -> Dict[str, float]:
    """把总分配摊到每周（小时/周）。

    若每周总量超过 max_hours_per_week，则按比例压缩（并给出比例因子）。
    """
    if weeks_left <= 0:
        return {m: 0.0 for m in MODULE_IDS}
    per_week = {m: allocation.hours[m] / weeks_left for m in MODULE_IDS}
    total = sum(per_week.values())
    if total > max_hours_per_week and total > 0:
        scale = max_hours_per_week / total
        per_week = {m: val * scale for m, val in per_week.items()}
    return per_week


def marginal_efficiency(allocation: AllocationResult) -> Dict[str, float]:
    """每模块“最后一小时”的边际收益（分/小时），用于向客户解释取舍。"""
    return {m: allocation.marginals[m] for m in MODULE_IDS}
