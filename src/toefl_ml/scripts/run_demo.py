"""端到端演示：训练基础模型 → 个性化演示客户 → 多场景最优时间分配。

用法：
    .venv/bin/python -m toefl_ml.scripts.run_demo
    .venv/bin/python -m toefl_ml.scripts.run_demo --n-students 5000 --weeks 4 --hours 20
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from toefl_ml.config import DEFAULT_CAP_HOURS_PER_WEEK, MODULE_IDS
from toefl_ml.data.dataset import prepare_cohort_data, prepare_personal_data, save_prepared_datasets
from toefl_ml.models.base import fit_base_model
from toefl_ml.models.personalize import fit_personal_params, sample_personal_r
from toefl_ml.optimize.allocator import optimal_allocation, weekly_plan

_MODULE_ZH = {"listening": "听力", "speaking": "口语", "reading": "阅读", "writing": "写作"}


def run_demo(n_students: int = 3000, weeks: float = 6.0, hours_per_week: float = 20.0, seed: int = 42) -> dict:
    print("=" * 72)
    print("TOEFL 时间策略演示：群体基础模型 + 个人参数 → 最优时间分配")
    print("=" * 72)

    # 1) 准备数据（预收集数据整理为训练集与个人记录）
    save_prepared_datasets(cohort_n=n_students, seed=seed)
    cohort = prepare_cohort_data(n_students=n_students, seed=seed)
    personal = prepare_personal_data(seed=7)
    print(f"\n[1/4] 数据  群体: {cohort['student_id'].nunique()} 名学生, {len(cohort)} 行记录")
    print(f"      个人: 客户 {len(personal)} 行稀疏记录（{personal['module'].nunique()} 个模块）")

    # 2) 训练基础模型
    model, _ = fit_base_model(cohort, n_iter=5, verbose=False)
    print(f"\n[2/4] 基础模型  R²={model.r2:.4f}  RMSE={model.rmse:.3f}  σ_r={model.sigma_r:.3f}")
    print("      模块     A(渐近上限)  B(半饱和小时)  γ(水平敏感度)")
    for m in MODULE_IDS:
        p = model.modules[m]
        print(f"      {_MODULE_ZH[m]:4s}     {p.A:8.3f}    {p.B:8.3f}    {p.gamma:+.4f}")

    # 3) 个性化
    pp = fit_personal_params(model, personal)
    print(f"\n[3/4] 个性化  客户 r̂={pp.r_hat:+.3f} (σ_post={pp.sigma_r_post:.3f})  "
          f"shrinkage={pp.shrinkage:.2f}  观测数={pp.n_obs}")
    print(f"      群体均值 r=0  vs  客户 r̂={pp.r_hat:+.3f} → 单位时间收益约 {np.exp(pp.r_hat):.2f} 倍")

    # 4) 分配
    print(f"\n[4/4] 最优分配  剩余 {weeks} 周 × {hours_per_week} 小时/周 = {weeks * hours_per_week:.0f} 小时")
    current = {}
    for m in MODULE_IDS:
        rows = personal[personal["module"] == m]
        current[m] = float(rows.iloc[-1]["score_after"]) if len(rows) else 20.0
    w = {m: pp.a_effective[m] * (1 - current[m] / 30) for m in MODULE_IDS}
    budget = weeks * hours_per_week
    caps = {m: DEFAULT_CAP_HOURS_PER_WEEK[m] * weeks for m in MODULE_IDS}
    alloc = optimal_allocation(w=w, B={m: model.modules[m].B for m in MODULE_IDS}, cap=caps, budget=budget)
    schedule = weekly_plan(alloc, weeks)

    print(f"\n{'模块':6s} {'当前分':>6s} {'分配小时':>8s} {'预测提升':>8s} {'边际收益':>9s} {'每周小时':>8s}")
    print("-" * 58)
    for m in MODULE_IDS:
        print(
            f"{_MODULE_ZH[m]:4s}  {current[m]:6.1f} {alloc.hours[m]:8.1f} {alloc.gains[m]:8.2f} "
            f"{alloc.marginals[m]:9.3f} {schedule[m]:8.1f}"
        )
    print("-" * 58)
    print(f"{'合计':4s}  {'':6s} {alloc.total_hours:8.1f} {alloc.total_gain:8.2f} "
          f"{'':9s} {sum(schedule.values()):8.1f}")
    print(f"\n预测总分提升: {alloc.total_gain:.2f} 分（90% CI 见下方抽样）")
    print(f"均分基线:     {alloc.baseline_gain:.2f} 分 → 优化收益 +{alloc.improvement_vs_baseline:.2f} 分")

    # 置信区间
    rs = sample_personal_r(pp, n=2000, seed=0)
    tot = []
    for r in rs:
        t = 0.0
        for m in MODULE_IDS:
            p = model.modules[m]
            t += p.A * np.exp(r + p.gamma * (pp.level - model.level_center)) * np.log1p(alloc.hours[m] / p.B) * (1 - current[m] / 30)
        tot.append(t)
    lo, mid, hi = np.percentile(tot, [5, 50, 95])
    print(f"总分提升 90% 区间: [{lo:.2f}, {mid:.2f}, {hi:.2f}] (p5/p50/p95)")

    return {"model": model, "personal": pp, "allocation": alloc, "current_scores": current}


def main() -> None:
    ap = argparse.ArgumentParser(description="端到端演示")
    ap.add_argument("--n-students", type=int, default=3000)
    ap.add_argument("--weeks", type=float, default=6.0)
    ap.add_argument("--hours", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_demo(n_students=args.n_students, weeks=args.weeks, hours_per_week=args.hours, seed=args.seed)


if __name__ == "__main__":
    main()
