"""Common production API adapter; three-intent temporal scoring is the normal default."""
import math
import os

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.data_manager import load_memos
from src.embedding import get_vector
from src.integrated_search import resolve_search_intent, integrated_search
from src.search_policy import APP_DEFAULT_THRESHOLD_PERCENT, APP_DEFAULT_TOP_K

router = APIRouter()


def run_proposal_payload(data, *, load, embed):
    """One validation/embedding/ranking path for normal question and draft APIs.

    Loaders are passed by the caller to allow isolated tests. The ranker reads
    only saved relationships; no AI candidates are automatically approved.
    """
    if not isinstance(data, dict):
        raise ValueError("JSONのオブジェクト形式で指定してください")
    query = data.get("text", "")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("検索文を入力してください")
    query = query.strip()
    if len(query) > 3000:
        raise ValueError("検索文は3000文字以内で指定してください")
    as_of = data.get("as_of")
    resolve_search_intent(query, as_of=as_of)
    threshold = data.get("threshold", APP_DEFAULT_THRESHOLD_PERCENT)
    top_k = data.get("top_k", APP_DEFAULT_TOP_K)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("閾値は数値を指定してください")
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("閾値は0～100で指定してください")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 30:
        raise ValueError("top_kは1～30の整数で指定してください")
    memos = load()
    if any(m.get("status") != "deleted" and m.get("vector") is not None for m in memos):
        vector = embed(query, "RETRIEVAL_QUERY")
        if vector is None:
            return JSONResponse(status_code=503, content={"error": "質問の埋め込みを取得できませんでした。API設定と利用枠を確認してください。"})
    else:
        vector = []
    # Only the ordinary app uses the new default. The archived study is isolated.
    # A developer-only rollback override preserves the previously verified engine.
    enabled = (os.getenv("INRYOKU_THREECLASS", "1") != "0"
               and os.getenv("THESIS_STUDY_SEARCH_LOCK") != "1")
    result = integrated_search(query, memos=memos, query_vector=vector, revision_stale=True,
                               as_of=as_of, top_k=top_k, threshold=threshold / 100.0,
                               temporal_threeclass=enabled)
    result["mode"] = "proposed_threeclass_typed_time" if enabled else "proposed_stale092"
    return result


async def _search(request, array_response=False):
    if (os.getenv("THESIS_STUDY_SEARCH_LOCK") == "1"
            and os.getenv("THESIS_STUDY_ALLOW_PROPOSAL_SEARCH") != "1"):
        return JSONResponse(status_code=403, content={"error": "Study session is locked"})
    try:
        result = run_proposal_payload(await request.json(), load=load_memos, embed=get_vector)
        if isinstance(result, JSONResponse):
            return result
        return result["results"] if array_response else result
    except (ValueError, TypeError) as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})


@router.post("/api/proposal-gravity")
async def proposal_gravity(request: Request):
    return await _search(request, array_response=True)


@router.post("/api/proposal-search")
async def proposal_search(request: Request):
    return await _search(request, array_response=False)


# AUTO_GEMMA_ON_SAVE_V1
