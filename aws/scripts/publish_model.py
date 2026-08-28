"""AWS 辅助脚本：把 SageMaker 训练产物（model.tar.gz）解包发布为推荐 Lambda 可直接读取的 model.json。

背景：SageMaker 训练结束后会把 /opt/ml/model 打包为 model.tar.gz，上传到
    s3://<模型桶>/<ModelOutputKey>/<训练任务名>/output/model.tar.gz
而 ToeflRecommend Lambda 直接读取 s3://<模型桶>/model/model.json。
本脚本找到最新的训练输出，解包并发布到 model/model.json。

用法：
    python aws/scripts/publish_model.py --bucket toefl-ml-xxx-models --region us-east-1
    python aws/scripts/publish_model.py --bucket xxx --prefix model-output/ --publish-key model/model.json
"""

from __future__ import annotations

import argparse
import io
import tarfile
import tempfile
from pathlib import Path

import boto3


def main() -> None:
    ap = argparse.ArgumentParser(description="发布 SageMaker 训练产物为推荐 Lambda 可读的 model.json")
    ap.add_argument("--bucket", required=True, help="模型产物桶名")
    ap.add_argument("--prefix", default="model-output/", help="训练输出前缀")
    ap.add_argument("--publish-key", default="model/model.json", help="发布目标对象键")
    ap.add_argument("--region", default="us-east-1")
    args = ap.parse_args()

    s3 = boto3.client("s3", region_name=args.region)
    resp = s3.list_objects_v2(Bucket=args.bucket, Prefix=args.prefix)
    keys = [o["Key"] for o in resp.get("Contents", []) if o["Key"].endswith("output/model.tar.gz")]
    if not keys:
        raise SystemExit(f"未在 s3://{args.bucket}/{args.prefix} 下找到任何 model.tar.gz（先触发训练）")

    latest = sorted(keys)[-1]
    print(f"最新训练产物: {latest}")

    buf = io.BytesIO()
    s3.download_fileobj(args.bucket, latest, buf)
    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r:gz") as tf:
        member = tf.getmember("model.json")
        data = tf.extractfile(member).read()

    s3.put_object(Bucket=args.bucket, Key=args.publish_key, Body=data)
    print(f"已发布: s3://{args.bucket}/{args.publish_key} ({len(data)} 字节)")


if __name__ == "__main__":
    main()
