#!/usr/bin/env bash
# ============================================================================
# 托福备考时间策略 ML 系统 —— 一键部署脚本
#
# 功能：
#   1. 校验 aws cli / jq / zip / python3 是否存在
#   2. 打包两个 Lambda（安装 numpy scipy pandas pydantic 依赖，
#      拷贝 aws/lambda/*.py 与 src/toefl_ml 业务包，打成 zip）
#   3. 上传代码包并用 aws cloudformation deploy 创建/更新栈
#   4. 从栈 Outputs 读取桶名等资源信息
#   5. 上传示例数据（data/generated/cohort_demo.csv -> cohort/cohort.csv）
#   6. 打印 API URL 与下一步说明
#
# 用法：
#   STACK_NAME=toefl-time-strategy AWS_REGION=us-east-1 bash aws/deploy/deploy.sh
#
# 环境变量：
#   STACK_NAME  栈名，默认 toefl-time-strategy（请保持小写，会拼入 S3 桶名）
#   AWS_REGION  区域，默认取 AWS_DEFAULT_REGION，否则 us-east-1
#   EXTRA_PARAM_OVERRIDES  额外的 --parameter-overrides（可选）
# ============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# 0. 环境与配置
# ---------------------------------------------------------------------------
# 栈名默认 toefl-time-strategy；注意 S3 桶名只允许小写，请勿使用大写栈名
STACK_NAME="${STACK_NAME:-toefl-time-strategy}"
# 区域：优先使用 AWS_DEFAULT_REGION，未设置时回退到 us-east-1
AWS_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
export AWS_DEFAULT_REGION="${AWS_REGION}"

# 项目根目录（脚本位于 aws/deploy/ 下，向上两级即项目根）
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

BUILD_DIR="${PROJECT_ROOT}/build"                 # 本地构建产物目录
DEPLOY_BUCKET="toefl-ml-${STACK_NAME}-deploy"     # 存放 Lambda zip 的部署桶（全局唯一）

RECOMMEND_ZIP_KEY="lambda/recommend.zip"
TRAIN_ZIP_KEY="lambda/train.zip"

# 可选：额外的参数覆盖，如 EXTRA_PARAM_OVERRIDES="StageName=prod ModelKey=model/v2.json"
EXTRA_PARAM_OVERRIDES="${EXTRA_PARAM_OVERRIDES:-}"

echo "================================================================"
echo " 栈名   : ${STACK_NAME}"
echo " 区域   : ${AWS_REGION}"
echo " 部署桶 : ${DEPLOY_BUCKET}"
echo "================================================================"

# ---------------------------------------------------------------------------
# 1. 前置校验：aws cli / jq / zip / python3
# ---------------------------------------------------------------------------
for cmd in aws jq zip python3; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[错误] 缺少命令 '${cmd}'，请先安装（aws cli / jq / zip / python3）" >&2
    exit 1
  fi
done
echo "[1/6] 前置命令校验通过（aws / jq / zip / python3）"

# ---------------------------------------------------------------------------
# 2. 打包 Lambda：依赖 + handler + 业务包，压缩为 zip
# ---------------------------------------------------------------------------
echo "[2/6] 打包 Lambda 代码包 ..."

# 2a. 校验 handler 文件存在（aws/lambda/*.py 为规划中的文件，需先实现）
if [ ! -f "aws/lambda/recommend.py" ] || [ ! -f "aws/lambda/train_trigger.py" ]; then
  echo "[错误] 缺少 aws/lambda/recommend.py 或 aws/lambda/train_trigger.py，请先实现 handler" >&2
  exit 1
fi

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}/lambda-recommend" "${BUILD_DIR}/lambda-train"

# 2b. 安装依赖到各自目录（numpy scipy pandas pydantic；boto3 由 Lambda 运行时自带）
echo "  - 安装依赖到 build/lambda-recommend（numpy scipy pandas pydantic）..."
python3 -m pip install --target "${BUILD_DIR}/lambda-recommend" numpy scipy pandas pydantic
echo "  - 安装依赖到 build/lambda-train（numpy scipy pandas pydantic）..."
python3 -m pip install --target "${BUILD_DIR}/lambda-train" numpy scipy pandas pydantic

# 2c. 拷贝 handler 与业务包（保持 src/toefl_ml/... 结构，即复制为 <目标>/toefl_ml）
cp "aws/lambda/recommend.py" "${BUILD_DIR}/lambda-recommend/recommend.py"
cp "aws/lambda/train_trigger.py" "${BUILD_DIR}/lambda-train/train_trigger.py"
cp -r "src/toefl_ml" "${BUILD_DIR}/lambda-recommend/toefl_ml"
cp -r "src/toefl_ml" "${BUILD_DIR}/lambda-train/toefl_ml"

# 2d. 清理 __pycache__，避免 zip 内混入缓存
find "${BUILD_DIR}" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

# 2e. 压缩为 zip（进入目录后打包全部内容，保证 handler 位于 zip 根目录）
( cd "${BUILD_DIR}/lambda-recommend" && zip -qr "${BUILD_DIR}/recommend.zip" . )
( cd "${BUILD_DIR}/lambda-train" && zip -qr "${BUILD_DIR}/train.zip" . )
echo "  - 已生成 ${BUILD_DIR}/recommend.zip 与 ${BUILD_DIR}/train.zip"

# ---------------------------------------------------------------------------
# 3. 上传代码包并部署 CloudFormation 栈
# ---------------------------------------------------------------------------
echo "[3/6] 上传代码包并部署 CloudFormation 栈 ..."

# 3a. 确保部署桶存在（已存在时 aws s3 mb 会报错，忽略即可复用）
aws s3 mb "s3://${DEPLOY_BUCKET}" --region "${AWS_REGION}" >/dev/null 2>&1 \
  || echo "  - 部署桶 ${DEPLOY_BUCKET} 已存在，直接复用"

aws s3 cp "${BUILD_DIR}/recommend.zip" "s3://${DEPLOY_BUCKET}/${RECOMMEND_ZIP_KEY}" \
  --region "${AWS_REGION}" >/dev/null
aws s3 cp "${BUILD_DIR}/train.zip" "s3://${DEPLOY_BUCKET}/${TRAIN_ZIP_KEY}" \
  --region "${AWS_REGION}" >/dev/null
echo "  - 代码包已上传至 s3://${DEPLOY_BUCKET}/lambda/"

# 3b. 创建/更新栈。
#     - 创建了带名字的 IAM 角色，必须声明 CAPABILITY_NAMED_IAM
#     - --no-fail-on-empty-changeset：重复部署无变更时不视为失败（幂等）
#     - Lambda 代码桶/键通过参数传入，模板中不硬编码
aws cloudformation deploy \
  --stack-name "${STACK_NAME}" \
  --template-file "aws/cloudformation/infrastructure.yaml" \
  --region "${AWS_REGION}" \
  --capabilities CAPABILITY_NAMED_IAM \
  --no-fail-on-empty-changeset \
  --parameter-overrides \
      LambdaRecommendZipBucket="${DEPLOY_BUCKET}" \
      LambdaRecommendZipKey="${RECOMMEND_ZIP_KEY}" \
      LambdaTrainZipBucket="${DEPLOY_BUCKET}" \
      LambdaTrainZipKey="${TRAIN_ZIP_KEY}" \
      ${EXTRA_PARAM_OVERRIDES}   # 有意不引号：允许按空格拆分为多个参数

# ---------------------------------------------------------------------------
# 4. 从栈 Outputs 读取资源信息
# ---------------------------------------------------------------------------
echo "[4/6] 读取栈 Outputs ..."

# 读取指定 OutputKey 的值（输出 text 格式的单个值）
get_stack_output() {
  aws cloudformation describe-stacks \
    --stack-name "${STACK_NAME}" \
    --region "${AWS_REGION}" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" \
    --output text
}

DATA_BUCKET="$(get_stack_output DataLakeBucketName)"
MODEL_BUCKET="$(get_stack_output ModelArtifactsBucketName)"
API_URL="$(get_stack_output ApiUrl)"
STUDENTS_TABLE="$(get_stack_output StudentsTableName)"
RECOMMENDATIONS_TABLE="$(get_stack_output RecommendationsTableName)"

if [ -z "${DATA_BUCKET}" ] || [ -z "${MODEL_BUCKET}" ] || [ -z "${API_URL}" ]; then
  echo "[错误] 未能从栈 Outputs 读取桶名/API URL，请检查栈是否部署成功" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 5. 上传示例数据（若存在）
# ---------------------------------------------------------------------------
echo "[5/6] 上传示例数据 ..."
COHORT_DEMO="data/generated/cohort_demo.csv"
if [ -f "${COHORT_DEMO}" ]; then
  aws s3 cp "${COHORT_DEMO}" "s3://${DATA_BUCKET}/cohort/cohort.csv" \
    --region "${AWS_REGION}" >/dev/null
  echo "  - 已上传 ${COHORT_DEMO} -> s3://${DATA_BUCKET}/cohort/cohort.csv"
else
  echo "  - 未找到 ${COHORT_DEMO}，跳过示例数据上传"
fi

# ---------------------------------------------------------------------------
# 6. 打印结果与下一步说明
# ---------------------------------------------------------------------------
echo "[6/6] 部署完成！"
echo ""
echo "  API 完整 URL   : ${API_URL}"
echo "  数据湖桶       : ${DATA_BUCKET}"
echo "  模型产物桶     : ${MODEL_BUCKET}"
echo "  学生表         : ${STUDENTS_TABLE}"
echo "  推荐表         : ${RECOMMENDATIONS_TABLE}"
echo ""
echo "下一步："
echo "  1) 触发训练（S3 已有 cohort 数据时）:"
echo "     curl -X POST ${API_URL}/train -H 'Content-Type: application/json' -d '{}'"
echo "  2) 获取推荐（student_id 必填）:"
echo "     curl -X POST ${API_URL}/recommend -H 'Content-Type: application/json' -d '{\"student_id\":\"S00001\"}'"
echo "  3) 月度自动重训由 EventBridge 规则触发（每月 1 日 02:00 UTC）"
echo "  4) 清理资源: aws cloudformation delete-stack --stack-name ${STACK_NAME} --region ${AWS_REGION}"
