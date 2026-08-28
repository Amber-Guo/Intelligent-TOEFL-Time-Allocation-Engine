"""FastAPI 应用 —— 本地开发/演示 API（与 AWS Lambda 处理逻辑一致）。

启动：
    .venv/bin/python -m toefl_ml.api.app
或：
    .venv/bin/uvicorn toefl_ml.api.app:app --host 0.0.0.0 --port 8000

Web 演示界面： http://127.0.0.1:8000/
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from toefl_ml.api.schemas import RecommendRequest, TrainRequest
from toefl_ml.api.service import load_model, recommend_service, train_service
from toefl_ml.config import MODEL_ARTIFACT_PATH

logger = logging.getLogger("toefl_ml.api")

app = FastAPI(
    title="TOEFL 时间策略 API",
    description="基于群体基础模型 + 个人参数，预测托福各模块最佳时间分配策略",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局模型句柄（进程内单例）
MODEL = {"instance": None}


def _get_model():
    if MODEL["instance"] is None:
        MODEL["instance"] = load_model(MODEL_ARTIFACT_PATH)
    return MODEL["instance"]


@app.get("/v1/health")
def health():
    m = _get_model()
    fp = None
    if m is not None:
        from toefl_ml.api.service import _fingerprint

        fp = _fingerprint(m)
    return {
        "status": "ok",
        "model_loaded": m is not None,
        "model_fingerprint": fp,
        "artifact": MODEL_ARTIFACT_PATH,
    }


@app.get("/v1/model")
def model_info():
    m = _get_model()
    if m is None:
        raise HTTPException(status_code=404, detail="基础模型尚未训练，请先调用 POST /v1/train")
    return m.to_dict()


@app.post("/v1/train", status_code=201)
def train(req: TrainRequest):
    try:
        summary = train_service(req)
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:  # noqa: BLE001
        logger.exception("train failed")
        raise HTTPException(status_code=400, detail=f"训练失败: {e}")
    m = load_model(req.save_path)
    if m is not None:
        MODEL["instance"] = m
    return summary


@app.post("/v1/recommend")
def recommend(req: RecommendRequest):
    m = _get_model()
    if m is None:
        raise HTTPException(status_code=400, detail="基础模型尚未训练，请先调用 POST /v1/train")
    try:
        return recommend_service(m, req)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001
        logger.exception("recommend failed")
        raise HTTPException(status_code=500, detail=f"推荐失败: {e}")


# Web 演示界面（放在 API 路由之后挂载，避免遮蔽 /v1/*）
_web_dir = Path(__file__).resolve().parent.parent.parent.parent / "web"
if _web_dir.exists():
    app.mount("/", StaticFiles(directory=str(_web_dir), html=True), name="web")


def main():
    import uvicorn

    uvicorn.run("toefl_ml.api.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
