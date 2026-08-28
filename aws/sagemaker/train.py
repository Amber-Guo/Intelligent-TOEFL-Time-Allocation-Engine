"""SageMaker 脚本模式训练入口。

部署时作为 SageMaker Training Job 的 entry point 运行：
    容器内环境变量：
        SM_CHANNEL_TRAIN : 训练数据通道目录（/opt/ml/input/data/train/）
        SM_MODEL_DIR     : 模型输出目录（/opt/ml/model/，训练结束后自动上传 S3）
    数据格式：与本地相同 schema 的群体 CSV（cohort.csv）。

用法（hyperparameters 由训练任务传入）：
    python train.py --n-iter 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="SageMaker 训练 TOEFL 基础模型")
    ap.add_argument("--n-iter", type=int, default=5)
    ap.add_argument("--cohort", default=None, help="覆盖训练数据路径（默认读 SM_CHANNEL_TRAIN）")
    args = ap.parse_args()

    # 数据：优先显式路径，否则使用 SageMaker 挂载的训练通道
    cohort_path = args.cohort
    if cohort_path is None:
        channel = os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")
        csvs = sorted(Path(channel).glob("*.csv"))
        if not csvs:
            print(f"[train] 训练通道 {channel} 中没有 CSV 文件", file=sys.stderr)
            sys.exit(1)
        cohort_path = str(csvs[0])
    print(f"[train] 加载群体数据: {cohort_path}")

    import pandas as pd

    from toefl_ml.data.dataset import REFERENCE_PARAMS
    from toefl_ml.models.base import fit_base_model

    df = pd.read_csv(cohort_path)
    print(f"[train] 数据规模: {len(df)} 行, {df['student_id'].nunique()} 名学生")

    model, r_effects = fit_base_model(df, n_iter=args.n_iter, verbose=True)

    # 保存到 SM_MODEL_DIR（训练结束后 SageMaker 自动上传）
    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.json"
    model.save(model_path)

    report = {
        "artifact": str(model_path),
        "n_students": model.n_students,
        "n_rows": model.n_rows,
        "rmse": model.rmse,
        "r2": model.r2,
        "sigma_r": model.sigma_r,
        "sigma_delta": model.sigma_delta,
        "modules": {m: p.to_dict() for m, p in model.modules.items()},
        "reference_params": REFERENCE_PARAMS,
    }
    (model_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[train] 完成: R²={model.r2:.4f} RMSE={model.rmse:.4f} σ_r={model.sigma_r:.4f}")
    print(f"[train] 模型已保存: {model_path}")


if __name__ == "__main__":
    main()
