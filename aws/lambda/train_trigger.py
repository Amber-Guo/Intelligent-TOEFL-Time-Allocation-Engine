"""AWS Lambda：训练触发器（POST /v1/train 或 S3 上传事件或定时规则）。

功能：启动 SageMaker Training Job，训练脚本为 aws/sagemaker/train.py。
两种触发方式：
    1. API 调用：body 为 {"trigger": "api"}（使用默认 cohort 键）；
    2. S3 事件：cohort CSV 上传到数据湖后自动触发；
    3. EventBridge 定时：body 为 {"trigger": "schedule"}（周期性重训）。

环境变量：
    DATA_BUCKET          群体数据所在桶
    COHORT_KEY           默认群体数据对象键（cohort/cohort.csv）
    MODEL_BUCKET         模型产物桶
    MODEL_OUTPUT_KEY     训练输出前缀（model-output/）
    SAGEMAKER_ROLE_ARN   SageMaker 执行角色 ARN
    TRAINING_JOB_NAME_PREFIX 训练任务名前缀
    REGION               AWS 区域
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import boto3

REGION = os.environ.get("REGION", "us-east-1")
DATA_BUCKET = os.environ["DATA_BUCKET"]
COHORT_KEY = os.environ.get("COHORT_KEY", "cohort/cohort.csv")
MODEL_BUCKET = os.environ["MODEL_BUCKET"]
MODEL_OUTPUT_KEY = os.environ.get("MODEL_OUTPUT_KEY", "model-output/")
ROLE_ARN = os.environ["SAGEMAKER_ROLE_ARN"]
JOB_PREFIX = os.environ.get("TRAINING_JOB_NAME_PREFIX", "toefl-train")

sagemaker = boto3.client("sagemaker", region_name=REGION)

# SageMaker 内置 scikit-learn 镜像（大多数区域的 ECR 账号为 763104351884；
# 少数区域不同，可按需补充。镜像标签随区域可用版本调整）
_SKLEARN_IMAGE_ACCOUNTS = {
    "us-east-1": "763104351884",
    "us-east-2": "763104351884",
    "us-west-1": "763104351884",
    "us-west-2": "763104351884",
    "eu-west-1": "763104351884",
    "eu-central-1": "763104351884",
    "ap-northeast-1": "763104351884",
    "ap-southeast-1": "763104351884",
    "ap-south-1": "763104351884",
}
_IMAGE_TAG = "1.2-1-cpu-py3"


def _image_uri() -> str:
    account = _SKLEARN_IMAGE_ACCOUNTS.get(REGION, "763104351884")
    return f"{account}.dkr.ecr.{REGION}.amazonaws.com/sagemaker-scikit-learn:{_IMAGE_TAG}"


def _resolve_cohort_key(event: dict) -> str:
    """S3 事件时用事件里的对象键，否则用默认键。"""
    records = event.get("Records") or []
    for r in records:
        s3_rec = r.get("s3") or {}
        key = (s3_rec.get("object") or {}).get("key")
        if key:
            return key
    return COHORT_KEY


def lambda_handler(event, context):  # noqa: ANN001
    try:
        body = event
        if isinstance(event.get("body"), str):
            body = json.loads(event["body"])
        cohort_key = _resolve_cohort_key(body)
        if not cohort_key.endswith(".csv"):
            return _resp(400, {"error": f"只支持 CSV 数据: {cohort_key}"})

        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        job_name = f"{JOB_PREFIX}-{ts}"
        input_s3 = f"s3://{DATA_BUCKET}/{cohort_key}"
        output_s3 = f"s3://{MODEL_BUCKET}/{MODEL_OUTPUT_KEY}"

        sagemaker.create_training_job(
            TrainingJobName=job_name,
            AlgorithmSpecification={
                "TrainingImage": _image_uri(),
                "TrainingInputMode": "File",
            },
            RoleArn=ROLE_ARN,
            InputDataConfig=[
                {
                    "ChannelName": "train",
                    "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": input_s3}},
                    "CompressionType": "None",
                    "RecordWrapperType": "None",
                }
            ],
            OutputDataConfig={"S3OutputPath": output_s3},
            ResourceConfig={
                "InstanceType": "ml.m5.large",
                "InstanceCount": 1,
                "VolumeSizeInGB": 20,
            },
            StoppingCondition={"MaxRuntimeInSeconds": 1800},
            EnableNetworkIsolation=True,
        )
        return _resp(202, {
            "training_job": job_name,
            "input": input_s3,
            "output_prefix": output_s3,
            "note": "训练完成后 model/model.json 会自动出现在输出桶（见 deploy.sh 说明）",
        })
    except Exception as e:  # noqa: BLE001
        return _resp(500, {"error": f"启动训练失败: {e}"})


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
