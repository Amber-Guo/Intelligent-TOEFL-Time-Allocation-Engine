"""AWS Lambda：推荐处理器（POST /v1/recommend）。

流程：
    1. 从请求体取 student_id 与计划参数；
    2. 从 DynamoDB 读该学生画像（水平 + 个人备考记录）；
    3. 从 S3 下载基础模型 artifact（model.json）；
    4. 调用与本地完全相同的业务逻辑（toefl_ml.api.service.recommend_service）
       完成个性化 + 最优分配；
    5. 把推荐结果写回 DynamoDB 历史表，并返回给 API Gateway。

环境变量：
    MODEL_BUCKET         模型 artifact 所在桶
    MODEL_KEY            模型对象键（默认 model/model.json）
    STUDENTS_TABLE       学生画像表
    RECOMMENDATIONS_TABLE 推荐历史表
    REGION               AWS 区域（默认 us-east-1）
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Optional

import boto3

from toefl_ml.api.schemas import RecommendRequest
from toefl_ml.api.service import recommend_service

REGION = os.environ.get("REGION", "us-east-1")
MODEL_BUCKET = os.environ["MODEL_BUCKET"]
MODEL_KEY = os.environ.get("MODEL_KEY", "model/model.json")
STUDENTS_TABLE = os.environ["STUDENTS_TABLE"]
RECS_TABLE = os.environ["RECOMMENDATIONS_TABLE"]

s3 = boto3.client("s3", region_name=REGION)
dynamodb = boto3.resource("dynamodb", region_name=REGION)

_model_cache: Optional[dict] = None  # 进程内缓存（Lambda 容器复用）


def _load_model():
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        s3.download_file(MODEL_BUCKET, MODEL_KEY, f.name)
        path = f.name
    from toefl_ml.models.base import ModelParams

    model = ModelParams.load(path)
    os.unlink(path)
    _model_cache = model
    return model


def _get_student(student_id: str) -> dict:
    table = dynamodb.Table(STUDENTS_TABLE)
    resp = table.get_item(Key={"student_id": student_id})
    item = resp.get("Item")
    if item is None:
        raise ValueError(f"未找到学生画像: {student_id}")
    return item


def lambda_handler(event, context):  # noqa: ANN001
    try:
        if isinstance(event.get("body"), str):
            body = json.loads(event["body"])
        else:
            body = event.get("body") or event

        student_id = body.get("student_id")
        if not student_id:
            return _resp(400, {"error": "缺少 student_id"})

        profile = _get_student(student_id)
        personal_rows = profile.get("personal_rows") or []

        req = RecommendRequest(
            level=body.get("level", float(profile.get("level", 3.5))),
            remaining_weeks=body["remaining_weeks"],
            hours_per_week=body["hours_per_week"],
            max_hours_per_week=body.get("max_hours_per_week", 40.0),
            caps_per_week=body.get("caps_per_week"),
            personal_rows=personal_rows,
            current_scores=body.get("current_scores"),
            seed=body.get("seed", 0),
        )

        model = _load_model()
        result = recommend_service(model, req)

        # 写历史
        now = datetime.now(timezone.utc).isoformat()
        dynamodb.Table(RECS_TABLE).put_item(
            Item={
                "student_id": student_id,
                "ts": now,
                "payload": json.dumps(result, ensure_ascii=False),
            }
        )
        result["_meta"] = {"student_id": student_id, "ts": now}
        return _resp(200, result)
    except ValueError as e:
        return _resp(400, {"error": str(e)})
    except KeyError as e:
        return _resp(400, {"error": f"缺少必填参数: {e}"})
    except Exception as e:  # noqa: BLE001
        return _resp(500, {"error": f"服务器错误: {e}"})


def _resp(status: int, payload: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST,OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
        },
        "body": json.dumps(payload, ensure_ascii=False),
    }
