"""数据准备模块测试（预收集数据整理）。"""

import pandas as pd

from toefl_ml.config import COHORT_COLUMNS, MODULE_IDS
from toefl_ml.data.schema import validate_df


def test_cohort_schema(cohort_small):
    df = cohort_small
    assert list(df.columns) == list(COHORT_COLUMNS)
    assert len(df) > 0
    assert df["student_id"].nunique() == 300
    assert set(df["module"].unique()) == set(MODULE_IDS)
    assert df["stage"].min() >= 1
    assert df["stage_weeks"].between(1, 12).all()


def test_score_bounds(cohort_small):
    assert cohort_small["score_before"].between(0, 30).all()
    assert cohort_small["score_after"].between(0, 30).all()
    assert cohort_small["hours"].ge(0).all()


def test_improvement_consistent(cohort_small):
    df = cohort_small
    assert (df["improvement"] - (df["score_after"] - df["score_before"])).abs().max() < 1e-6


def test_improvement_grows_with_hours_and_saturates(cohort_medium):
    """规律性冒烟：投入更多小时的记录应有更高的期望提升（分箱平均后近似单调）。"""
    df = cohort_medium
    df = df[df["improvement"] > 0.2]  # 去掉噪声主导的小值
    df["hours_bin"] = pd.cut(df["hours"], bins=[0, 3, 6, 10, 15, 25, 60])
    means = df.groupby("hours_bin", observed=True)["improvement"].mean()
    assert len(means) >= 3
    # 单调性（允许最后两箱因噪声轻微下降）
    vals = means.values
    assert all(vals[i] <= vals[i + 1] * 1.15 for i in range(len(vals) - 1))


def test_validate_df_rejects_bad_module(cohort_small):
    bad = cohort_small.copy()
    bad.loc[0, "module"] = "typing"
    import pytest

    from toefl_ml.data.schema import SchemaError

    with pytest.raises(SchemaError):
        validate_df(bad)


def test_personal_demo_sparse(personal_demo):
    df = personal_demo
    assert df["student_id"].nunique() == 1
    assert df["module"].nunique() < len(MODULE_IDS)  # 未覆盖全部模块（稀疏）
    assert len(df) > 0
    assert validate_df(df) is not None
