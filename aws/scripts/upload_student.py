"""AWS 辅助脚本：把学生画像（个人备考记录）写入 DynamoDB toefl_students 表。

用法（本地或带 AWS 凭证的环境）：
    python aws/scripts/upload_student.py --student-id client_001 --level 4 \
        --rows data/generated/personal_demo.csv \
        --table toefl-students --region us-east-1
    python aws/scripts/upload_student.py --student-id client_002 --level 5 --rows '[
        {"module":"reading","stage":1,"stage_weeks":2,"hours":14.3,"score_before":19,"score_after":25.7}]'

画像结构：
    {student_id: str, level: int, personal_rows: [ {module,stage,stage_weeks,hours,score_before,score_after}, ... ]}
"""

from __future__ import annotations

import argparse
import csv
import json
from typing import List

import boto3


def load_rows(src: str) -> List[dict]:
    """支持 CSV 路径或内联 JSON 数组字符串。"""
    if src.lstrip().startswith("["):
        rows = json.loads(src)
    else:
        with open(src, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append(
            {
                "module": r["module"],
                "stage": int(r["stage"]),
                "stage_weeks": int(r.get("stage_weeks", 2)),
                "hours": float(r["hours"]),
                "score_before": float(r["score_before"]),
                "score_after": float(r["score_after"]),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="上传学生画像到 DynamoDB")
    ap.add_argument("--student-id", required=True)
    ap.add_argument("--level", type=int, required=True, help="英语水平 1-6")
    ap.add_argument("--rows", required=True, help="CSV 路径或内联 JSON 数组")
    ap.add_argument("--table", default="toefl-students")
    ap.add_argument("--region", default="us-east-1")
    args = ap.parse_args()

    dynamodb = boto3.resource("dynamodb", region_name=args.region)
    table = dynamodb.Table(args.table)
    item = {
        "student_id": args.student_id,
        "level": args.level,
        "personal_rows": load_rows(args.rows),
    }
    table.put_item(Item=item)
    print(f"已写入 {args.table}: student_id={args.student_id}, level={args.level}, "
          f"rows={len(item['personal_rows'])}")


if __name__ == "__main__":
    main()
