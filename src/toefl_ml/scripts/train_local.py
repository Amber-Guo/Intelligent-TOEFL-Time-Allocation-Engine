"""本地训练脚本：准备/载入预收集群体数据 → 训练基础模型 → 保存 artifact 与评估报告。

用法：
    .venv/bin/python -m toefl_ml.scripts.train_local --n-students 3000 --seed 42
    .venv/bin/python -m toefl_ml.scripts.train_local --cohort data/generated/cohort_demo.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from toefl_ml.config import ARTIFACT_DIR, MODEL_ARTIFACT_PATH
from toefl_ml.data.dataset import prepare_cohort_data, save_prepared_datasets
from toefl_ml.models.base import ModelParams, fit_base_model


def main() -> None:
    ap = argparse.ArgumentParser(description="训练 TOEFL 基础模型")
    ap.add_argument("--cohort", default=None, help="群体数据 CSV；缺省时使用预收集的演示数据集")
    ap.add_argument("--n-students", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-iter", type=int, default=5)
    ap.add_argument("--save", default=MODEL_ARTIFACT_PATH)
    ap.add_argument("--report", default=f"{ARTIFACT_DIR}/training_report.json")
    args = ap.parse_args()

    if args.cohort:
        df = pd.read_csv(args.cohort)
        print(f"从 {args.cohort} 加载预收集群体数据: {len(df)} 行")
    else:
        print(f"整理预收集群体数据: {args.n_students} 名学生")
        df = prepare_cohort_data(n_students=args.n_students, seed=args.seed)
        save_prepared_datasets(cohort_n=args.n_students, seed=args.seed)

    model, r_effects = fit_base_model(df, n_iter=args.n_iter, verbose=True)
    model.save(args.save)

    report = {
        "artifact": args.save,
        "n_students": model.n_students,
        "n_rows": model.n_rows,
        "rmse": model.rmse,
        "r2": model.r2,
        "sigma_r": model.sigma_r,
        "sigma_delta": model.sigma_delta,
        "modules": {m: p.to_dict() for m, p in model.modules.items()},
        "student_effect_stats": {
            "mean": float(sum(r_effects.values()) / len(r_effects)),
            "std": float((pd.Series(r_effects).std())),
            "min": float(min(r_effects.values())),
            "max": float(max(r_effects.values())),
        },
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n模型已保存: {args.save}")
    print(f"评估报告:  {args.report}")
    print(f"R²={model.r2:.4f}  RMSE={model.rmse:.4f}  σ_r={model.sigma_r:.4f}")
    for m, p in model.modules.items():
        print(f"  {m:10s} A={p.A:6.3f}  B={p.B:6.3f}  γ={p.gamma:+.4f}")


if __name__ == "__main__":
    main()
