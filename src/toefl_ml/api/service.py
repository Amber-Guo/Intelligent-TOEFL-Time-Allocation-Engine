"""业务服务：训练 + 推荐编排（本地与 AWS Lambda 共用同一套逻辑）。"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from toefl_ml.api.schemas import RecommendRequest, TrainRequest
from toefl_ml.config import (
    DEFAULT_CAP_HOURS_PER_WEEK,
    DEFAULT_MAX_HOURS_PER_WEEK,
    MODULE_IDS,
)
from toefl_ml.data.dataset import prepare_cohort_data
from toefl_ml.data.schema import rows_to_frame
from toefl_ml.models.base import ModelParams, fit_base_model
from toefl_ml.models.personalize import fit_personal_params, sample_personal_r
from toefl_ml.optimize.allocator import optimal_allocation, weekly_plan


def train_service(req: TrainRequest) -> dict:
    """训练基础模型并落盘，返回模型摘要。"""
    if req.rows:
        df = pd.DataFrame(req.rows)
        # 规整：补 student_id、improvement
        if "student_id" not in df.columns or df["student_id"].isna().all():
            df["student_id"] = [f"S{i:05d}" for i in range(1, len(df) + 1)]
        if "improvement" not in df.columns:
            df["improvement"] = df["score_after"] - df["score_before"]
    elif req.cohort_csv:
        df = pd.read_csv(req.cohort_csv)
    elif req.s3_uri:
        raise NotImplementedError("S3 数据请通过 SageMaker 训练脚本读取（见 aws/sagemaker/train.py）")
    elif req.use_prepared_data:
        df = prepare_cohort_data(n_students=req.n_students or 3000, seed=req.seed)
    else:
        raise ValueError("必须提供 rows、cohort_csv、s3_uri 或 use_prepared_data 之一")

    model, student_effects = fit_base_model(df, n_iter=req.n_iter, verbose=False)
    model.save(req.save_path)

    return {
        "model_fingerprint": _fingerprint(model),
        "n_students": model.n_students,
        "n_rows": model.n_rows,
        "n_iter": model.n_iter,
        "rmse": model.rmse,
        "r2": model.r2,
        "sigma_r": model.sigma_r,
        "sigma_delta": model.sigma_delta,
        "modules": {m: p.to_dict() for m, p in model.modules.items()},
        "artifact_path": req.save_path,
    }


def recommend_service(model: ModelParams, req: RecommendRequest) -> dict:
    """编排：个性化 → 注水分配 → 周计划 → 置信区间。"""
    # 1) 个人参数（部分池化）
    personal_df = rows_to_frame([row.model_dump() for row in req.personal_rows])
    pp = fit_personal_params(model, personal_df, level=req.level)

    # 2) 当前分数：显式传入优先，否则用个人数据最后一阶段
    current_scores = _resolve_current_scores(req, personal_df)

    # 3) 效率系数 w_m = A'_m·(1 - s_m/30)，半饱和 B_m 取自群体模型
    w: Dict[str, float] = {}
    for m in MODULE_IDS:
        w[m] = pp.a_effective[m] * (1.0 - current_scores[m] / model.max_score)

    # 4) 预算与上限
    budget = req.remaining_weeks * req.hours_per_week
    caps = {
        m: (req.caps_per_week or DEFAULT_CAP_HOURS_PER_WEEK).get(m, DEFAULT_CAP_HOURS_PER_WEEK[m])
        * req.remaining_weeks
        for m in MODULE_IDS
    }

    # 5) 注水分配
    alloc = optimal_allocation(w=w, B={m: model.modules[m].B for m in MODULE_IDS}, cap=caps, budget=budget)

    # 6) 周计划
    schedule = weekly_plan(alloc, req.remaining_weeks, req.max_hours_per_week)

    # 7) 置信区间（对后验 r 抽样）
    ci = _confidence_intervals(model, pp, req, alloc, current_scores)

    return {
        "personal_params": pp.to_dict(),
        "current_scores": {m: round(current_scores[m], 2) for m in MODULE_IDS},
        "remaining_weeks": req.remaining_weeks,
        "budget_hours": round(budget, 2),
        "allocation": alloc.to_dict(),
        "schedule_per_week": {m: round(v, 2) for m, v in schedule.items()},
        "schedule_total_per_week": round(sum(schedule.values()), 2),
        "confidence": ci,
        "model_fingerprint": _fingerprint(model),
        "warnings": _build_warnings(req, alloc, current_scores),
    }


def _resolve_current_scores(req: RecommendRequest, personal_df: pd.DataFrame) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    if req.current_scores:
        for m in MODULE_IDS:
            if m not in req.current_scores:
                raise ValueError(f"current_scores 缺少模块 {m}")
            scores[m] = float(req.current_scores[m])
        return scores

    if not personal_df.empty:
        last = personal_df.sort_values("stage").groupby("module").tail(1)
        for m in MODULE_IDS:
            rows = last[last["module"] == m]
            if not rows.empty:
                scores[m] = float(rows.iloc[0]["score_after"])
    missing = [m for m in MODULE_IDS if m not in scores]
    if missing:
        raise ValueError(f"无法确定模块 {missing} 的当前分数：请提供 current_scores 或更完整的 personal_rows")
    return scores


def _confidence_intervals(model: ModelParams, pp, req: RecommendRequest, alloc, current_scores: Dict[str, float]) -> dict:
    """对后验 r 抽样，计算每个模块及总分提升的 5%/50%/95% 分位。"""
    rs = sample_personal_r(pp, n=400, seed=req.seed)
    per_module: Dict[str, list] = {m: [] for m in MODULE_IDS}
    totals: list = []
    for r in rs:
        tg = 0.0
        for m in MODULE_IDS:
            p = model.modules[m]
            ceiling = max(1e-6, (model.max_score - current_scores[m]) / model.max_score)
            g = (
                p.A
                * np.exp(r + p.gamma * (pp.level - model.level_center))
                * np.log1p(alloc.hours[m] / p.B)
                * ceiling
            )
            per_module[m].append(float(g))
            tg += float(g)
        totals.append(tg)

    def pct(vals):
        return {"p5": round(float(np.percentile(vals, 5)), 2),
                "p50": round(float(np.percentile(vals, 50)), 2),
                "p95": round(float(np.percentile(vals, 95)), 2)}

    return {
        "total_gain": pct(totals),
        "per_module": {m: pct(per_module[m]) for m in MODULE_IDS},
    }


def _build_warnings(req: RecommendRequest, alloc, current_scores: Dict[str, float]) -> list:
    warns: list = []
    if alloc.budget_unused > 0.5:
        warns.append(f"预算有 {alloc.budget_unused:.1f} 小时未能有效利用（已达到各模块有效投入上限），建议增加模考/复盘或调整目标。")
    if alloc.improvement_vs_baseline <= 0:
        warns.append("当前参数下最优分配与均分几乎无差异，说明各模块边际收益接近。")
    near_ceiling = [m for m, s in current_scores.items() if s >= 27]
    if near_ceiling:
        warns.append(f"模块 {near_ceiling} 已接近满分（≥27），提升空间极小，不建议再投入大量时间。")
    return warns


def _fingerprint(model: ModelParams) -> str:
    """模型摘要指纹（用于 artifact 追踪）。"""
    import hashlib
    import json

    blob = json.dumps(model.to_dict(), sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def load_model(path: str = "artifacts/model.json") -> Optional[ModelParams]:
    from pathlib import Path

    if Path(path).exists():
        return ModelParams.load(path)
    return None
