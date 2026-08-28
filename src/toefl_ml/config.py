"""TOEFL 时间策略项目 — 全局配置与常量。"""

from __future__ import annotations

from typing import Dict

# ---------------------------------------------------------------------------
# 托福考试模块定义
# 托福总分 120 分 = 听力(30) + 口语(30) + 阅读(30) + 写作(30)
# ---------------------------------------------------------------------------
MODULE_IDS: tuple[str, ...] = ("listening", "speaking", "reading", "writing")

MODULES: Dict[str, dict] = {
    "listening": {"name_zh": "听力", "max_score": 30.0},
    "speaking": {"name_zh": "口语", "max_score": 30.0},
    "reading": {"name_zh": "阅读", "max_score": 30.0},
    "writing": {"name_zh": "写作", "max_score": 30.0},
}

DEFAULT_MAX_SCORE = 30.0

# ---------------------------------------------------------------------------
# 数据字段名（群体数据与个人数据共用同一套 schema）
# ---------------------------------------------------------------------------
COL_STUDENT_ID = "student_id"
COL_LEVEL = "level"            # 英语基础水平 1-6（近似 CEFR A1-C2 的 6 档）
COL_STAGE = "stage"            # 备考阶段序号（1 起）
COL_STAGE_WEEKS = "stage_weeks"  # 该阶段持续周数
COL_MODULE = "module"
COL_HOURS = "hours"            # 该阶段在该模块投入的小时数
COL_SCORE_BEFORE = "score_before"
COL_SCORE_AFTER = "score_after"
COL_IMPROVEMENT = "improvement"  # score_after - score_before

COHORT_COLUMNS: tuple[str, ...] = (
    COL_STUDENT_ID,
    COL_LEVEL,
    COL_STAGE,
    COL_STAGE_WEEKS,
    COL_MODULE,
    COL_HOURS,
    COL_SCORE_BEFORE,
    COL_SCORE_AFTER,
    COL_IMPROVEMENT,
)

# 个人数据中“学生 id”的固定占位值
PERSONAL_STUDENT_ID = "client"

# ---------------------------------------------------------------------------
# 模型 / 优化相关默认值
# ---------------------------------------------------------------------------
LEVEL_CENTER = 3.5          # 水平居中值，用于 γ 与随机效应 r 的可辨识性
DEFAULT_SIGMA_R = 0.35      # 学生随机效应先验标准差
DEFAULT_SIGMA_DELTA = 0.9   # 分数提升观测噪声标准差
DEFAULT_MAX_HOURS_PER_WEEK = 40.0   # 每周可投入的总小时数上限（软约束）

# 优化器默认每模块每周最大有效投入小时数（超过后边际收益极低，视为浪费）
DEFAULT_CAP_HOURS_PER_WEEK: Dict[str, float] = {
    "listening": 14.0,
    "speaking": 12.0,
    "reading": 14.0,
    "writing": 12.0,
}

ARTIFACT_DIR = "artifacts"
MODEL_ARTIFACT_PATH = "artifacts/model.json"
DATA_DIR = "data"
