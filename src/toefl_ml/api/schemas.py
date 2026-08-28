"""API 请求/响应 schema（pydantic v2）。"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from toefl_ml.config import MODULE_IDS

ModuleId = Literal["listening", "speaking", "reading", "writing"]


class PersonalDataRow(BaseModel):
    """客户在某阶段某模块的一次备考记录。"""

    module: ModuleId
    stage: int = Field(ge=1, description="备考阶段序号（1 起）")
    stage_weeks: int = Field(default=2, ge=1, le=12, description="该阶段持续周数")
    hours: float = Field(ge=0, description="该阶段在该模块投入的小时数")
    score_before: float = Field(ge=0, le=30, description="阶段开始时的模块分数")
    score_after: float = Field(ge=0, le=30, description="阶段结束时的模块分数")


class TrainRequest(BaseModel):
    """训练基础模型的请求。"""

    use_prepared_data: bool = Field(
        default=True, description="使用预收集的群体数据（data/generated 下的演示数据集）"
    )
    cohort_csv: Optional[str] = Field(
        default=None, description="群体数据 CSV 路径（本地路径；AWS 上用 s3_uri）"
    )
    s3_uri: Optional[str] = Field(default=None, description="AWS S3 上的群体数据路径（供 SageMaker/Lambda 使用）")
    rows: Optional[List[dict]] = Field(default=None, description="内联群体数据行（Web 端 CSV 上传用）")
    n_students: Optional[int] = Field(default=3000, ge=0, le=100_000)
    seed: int = 42
    n_iter: int = Field(default=5, ge=1, le=20)
    save_path: str = "artifacts/model.json"


class RecommendRequest(BaseModel):
    """获取个性化时间分配建议的请求。"""

    level: float = Field(default=3.5, ge=1, le=6, description="英语基础水平 1-6")
    remaining_weeks: float = Field(gt=0, le=52, description="剩余备考周数")
    hours_per_week: float = Field(gt=0, le=84, description="每周可投入备考的总小时数")
    max_hours_per_week: float = Field(default=40.0, gt=0, le=168, description="每周总小时数硬上限")
    caps_per_week: Optional[Dict[ModuleId, float]] = Field(
        default=None, description="每模块每周小时数上限（默认按 config 的软上限）"
    )
    personal_rows: List[PersonalDataRow] = Field(default_factory=list, description="客户个人备考记录")
    current_scores: Optional[Dict[ModuleId, float]] = Field(
        default=None, description="客户各模块当前分数（0-30）；缺省时从 personal_rows 最后一阶段推断"
    )
    seed: int = Field(default=0, description="置信区间抽样随机种子")

    @field_validator("current_scores")
    @classmethod
    def _scores_in_range(cls, v):
        if v is not None:
            for m, s in v.items():
                if not 0 <= s <= 30:
                    raise ValueError(f"模块 {m} 当前分数 {s} 超出 [0,30]")
        return v
