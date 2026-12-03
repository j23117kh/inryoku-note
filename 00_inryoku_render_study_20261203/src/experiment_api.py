"""Opt-in API for experimental search."""
import os
import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.embedding import get_vector
from src.data_manager import load_memos
from src.search_experiment import search_experiment, MODES

router = APIRouter()


def blocked():
    return os.getenv("THESIS_STUDY_SEARCH_LOCK") == "1"


@router.post("/api/experiment-search")
async def experiment_search_api(request: Request):
    if blocked():
        return JSONResponse(
            status_code=403,
            content={"error": "参加者実験では使用できません"}
        )
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("JSONオブジェクトが必要です")
        query = data.get("text", "")
        mode = data.get("mode", "B_stale080")
        top_k = data.get("top_k", 10)
        threshold = data.get("threshold", 30)

        if not isinstance(query, str) or not query.strip():
            raise ValueError("質問を入力してください")
        if len(query) > 3000:
            raise ValueError("質問は3000文字以内です")
        if mode not in MODES:
            raise ValueError("検索条件が不正です")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("閾値は数値で指定してください")

        memos = load_memos()
        if not any(
            m.get("status") != "deleted"
            and m.get("vector") is not None
            for m in memos
        ):
            return search_experiment(
                query, memos, np.asarray([]),
                mode=mode, top_k=top_k,
                threshold=float(threshold) / 100,
                as_of=data.get("as_of")
            )

        vector = get_vector(query, "RETRIEVAL_QUERY")
        if vector is None:
            return JSONResponse(
                status_code=503,
                content={"error": "埋め込みAPIの取得に失敗しました"}
            )

        return search_experiment(
            query, memos, vector,
            mode=mode,
            top_k=top_k,
            threshold=float(threshold) / 100,
            as_of=data.get("as_of")
        )

    except (ValueError, TypeError) as e:
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )
