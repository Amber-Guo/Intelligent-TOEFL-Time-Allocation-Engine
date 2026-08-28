"""基础模型与个性化测试。"""

import numpy as np
import pytest

from toefl_ml.data.dataset import REFERENCE_PARAMS, expected_improvement, prepare_cohort_data
from toefl_ml.models.base import ModelParams, fit_base_model, predict_delta
from toefl_ml.models.personalize import fit_personal_params


@pytest.fixture(scope="module")
def fitted():
    df = prepare_cohort_data(n_students=800, seed=2)
    model, r_effects = fit_base_model(df, n_iter=5)
    return model, r_effects


def test_fit_runs_and_metrics(fitted):
    model, _ = fitted
    assert model.n_students == 800
    assert model.rmse == model.rmse  # 非 NaN
    assert model.rmse < 1.5
    assert model.r2 > 0.5
    assert 0.1 < model.sigma_r < 0.8


def test_module_params_recovered(fitted):
    """拟合参数应接近预收集数据的基准规律参数（容差范围内）。"""
    model, _ = fitted
    true = REFERENCE_PARAMS["modules"]
    for m, p in model.modules.items():
        assert abs(np.log(p.A) - np.log(true[m]["A"])) < 0.35, f"{m} A 偏离过大: {p.A} vs {true[m]['A']}"
        assert abs(np.log(p.B) - np.log(true[m]["B"])) < 0.45, f"{m} B 偏离过大: {p.B} vs {true[m]['B']}"
        assert abs(p.gamma - true[m]["gamma"]) < 0.12, f"{m} γ 偏离过大: {p.gamma} vs {true[m]['gamma']}"


def test_relative_module_difficulty_ordering(fitted):
    """阅读应比口语更易提分（A 更大、B 更小）。"""
    model, _ = fitted
    assert model.modules["reading"].A > model.modules["speaking"].A
    assert model.modules["reading"].B < model.modules["speaking"].B


def test_predict_delta_bounds(fitted):
    model, _ = fitted
    # 在满分附近预测提升应趋近 0；在低分时为正
    near_ceiling = predict_delta(model, "reading", 0.0, 3.5, 10.0, 29.5)
    low_score = predict_delta(model, "reading", 0.0, 3.5, 10.0, 15.0)
    assert 0 <= near_ceiling < 1.0
    assert low_score > near_ceiling
    assert predict_delta(model, "reading", 0.0, 3.5, 0.0, 15.0) == pytest.approx(0.0)


def test_personalization_shrinks_without_data(fitted):
    model, _ = fitted
    import pandas as pd

    empty = pd.DataFrame(columns=["student_id", "level", "stage", "stage_weeks", "module", "hours", "score_before", "score_after", "improvement"])
    pp = fit_personal_params(model, empty, level=4.0)
    assert pp.r_hat == pytest.approx(0.0, abs=1e-9)
    assert pp.shrinkage == pytest.approx(0.0)
    assert pp.sigma_r_post == pytest.approx(model.sigma_r)


def test_personalization_recovers_true_r_with_enough_data(fitted):
    """个人数据充足时，r̂ 应收敛到真实 r=0.6 附近。"""
    model, _ = fitted
    # 构造一位学习效率 r=0.6 的学生的完整备考记录（4 模块 × 6 阶段）
    rng = np.random.default_rng(123)
    level, r_true = 4, 0.6
    rows = []
    scores = {"reading": 18.0, "listening": 17.0, "writing": 16.0, "speaking": 14.0}
    for stage in range(1, 7):
        for m, s in scores.items():
            h = float(rng.lognormal(np.log(8), 0.4))
            mu = expected_improvement(m, r_true, level, h, s)
            delta = mu + rng.normal(0, 0.4)
            rows.append({"student_id": "client", "level": level, "stage": stage, "stage_weeks": 2,
                         "module": m, "hours": h, "score_before": s,
                         "score_after": s + delta, "improvement": delta})
            scores[m] = s + delta
    import pandas as pd

    pdf = pd.DataFrame(rows)
    pp = fit_personal_params(model, pdf, level=level)
    assert abs(pp.r_hat - r_true) < 0.35, f"r̂={pp.r_hat:.3f} 偏离真实 {r_true}"
    assert pp.shrinkage > 0.5  # 数据充足 → 收缩小、后验集中


def test_model_roundtrip_json(tmp_path, fitted):
    model, _ = fitted
    path = tmp_path / "model.json"
    model.save(path)
    loaded = ModelParams.load(path)
    assert loaded.to_dict() == model.to_dict()
