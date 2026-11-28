from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import HealthResponse, MetricsResponse, RecommendationResponse
from src.config import get_pipeline_paths
from src.evaluation.metrics_io import read_metrics

router = APIRouter()


def _metrics_path(request: Request):
    paths = getattr(request.app.state, "paths", None)
    return paths.metrics_path if paths is not None else get_pipeline_paths().metrics_path

@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    pipeline = request.app.state.pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Модели не загружены")
        
    return HealthResponse(
        status="ok",
        model=getattr(pipeline, "model_name", "unknown"),
        num_items=len(pipeline.idx2item),
        num_users=len(pipeline.user2idx),
        is_mock=getattr(pipeline, "is_mock", False),
    )

@router.get("/recommend/{user_id}", response_model=RecommendationResponse)
async def recommend(request: Request, user_id: str):
    if '.' in user_id or ',' in user_id:
        raise HTTPException(status_code=400, detail="Ошибка запроса: ID не может быть числом с плавающей точкой.")
    try:
        user_id_int = int(user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Ошибка запроса: ID должен быть целым числом.")

    pipeline = request.app.state.pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Модели не загружены")
        
    # Cold-start fallback
    is_cold_start = user_id_int not in pipeline.user2idx
    
    # Получаем рекомендации (<= 500ms)
    recs = pipeline.recommend(user_id=user_id_int, top_k=10)
    
    return RecommendationResponse(
        user_id=user_id_int,
        recommendations=recs,
        is_cold_start=is_cold_start
    )

@router.get("/history/{user_id}")
async def get_history(request: Request, user_id: str):
    if '.' in user_id or ',' in user_id:
        raise HTTPException(status_code=400, detail="Ошибка запроса: ID не может быть числом с плавающей точкой.")
    try:
        user_id_int = int(user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Ошибка запроса: ID должен быть целым числом.")

    pipeline = request.app.state.pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Модели не загружены")
        
    try:
        history = pipeline.get_user_history(user_id_int)
        return {"user_id": user_id_int, "history": history}
    except Exception:  # noqa: BLE001 - a history lookup error returns an empty list
        return {"user_id": user_id_int, "history": []}

@router.get("/metrics", response_model=MetricsResponse)
async def metrics(request: Request):
    # Загружаем метрики из общего пути, который пишет evaluate.py.
    metrics_path = _metrics_path(request)
    if not metrics_path.exists():
        # Если метрики еще не посчитаны, возвращаем пустые
        return MetricsResponse(
            popularity_baseline={},
            retrieval_only={},
            full_pipeline={}
        )
        
    data = read_metrics(metrics_path)
        
    return MetricsResponse(**data)
