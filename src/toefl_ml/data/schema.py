"""数据层：schema 定义与 CSV 读写。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from toefl_ml.config import (
    COHORT_COLUMNS,
    COL_HOURS,
    COL_IMPROVEMENT,
    COL_MODULE,
    COL_SCORE_AFTER,
    COL_SCORE_BEFORE,
    COL_STUDENT_ID,
    MODULE_IDS,
    PERSONAL_STUDENT_ID,
)

SCORE_LB, SCORE_UB = 0.0, 30.0


class SchemaError(ValueError):
    """数据不符合 schema 时抛出。"""


def validate_df(df: pd.DataFrame, require_student_id: bool = True) -> pd.DataFrame:
    """校验并规整数据框，返回副本。"""
    df = df.copy()
    missing = [c for c in COHORT_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"缺少字段: {missing}")

    if require_student_id:
        df[COL_IMPROVEMENT] = df[COL_IMPROVEMENT].astype(float)
        df[COL_SCORE_BEFORE] = df[COL_SCORE_BEFORE].astype(float)
        df[COL_SCORE_AFTER] = df[COL_SCORE_AFTER].astype(float)
        df["hours"] = df[COL_HOURS].astype(float)

    bad_mod = set(df[COL_MODULE].unique()) - set(MODULE_IDS)
    if bad_mod:
        raise SchemaError(f"未知模块: {sorted(bad_mod)}，合法值: {MODULE_IDS}")
    if (df[COL_SCORE_BEFORE] < SCORE_LB).any() or (df[COL_SCORE_BEFORE] > SCORE_UB).any():
        raise SchemaError("score_before 超出 [0, 30]")
    if (df[COL_SCORE_AFTER] < SCORE_LB).any() or (df[COL_SCORE_AFTER] > SCORE_UB).any():
        raise SchemaError("score_after 超出 [0, 30]")
    if (df[COL_HOURS] < 0).any():
        raise SchemaError("hours 不能为负")
    return df


def read_cohort_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return validate_df(df)


def write_cohort_csv(df: pd.DataFrame, path: str | Path) -> None:
    df = validate_df(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def rows_to_frame(rows: Iterable[dict]) -> pd.DataFrame:
    """把 API 收到的个人数据行转换为标准 DataFrame。

    缺失的 level/improvement/stage_weeks 会自动补齐
    （level 由调用方显式传入；improvement = score_after - score_before）。
    """
    df = pd.DataFrame(list(rows))
    if df.empty:
        return pd.DataFrame(columns=list(COHORT_COLUMNS))
    df[COL_STUDENT_ID] = PERSONAL_STUDENT_ID
    if "level" not in df.columns:
        df["level"] = 3.5
    if "stage_weeks" not in df.columns:
        df["stage_weeks"] = 2
    if "improvement" not in df.columns:
        df["improvement"] = df[COL_SCORE_AFTER].astype(float) - df[COL_SCORE_BEFORE].astype(float)
    df = df[list(COHORT_COLUMNS)]
    return validate_df(df)


def frame_to_records(df: pd.DataFrame) -> List[dict]:
    return df.to_dict(orient="records")
