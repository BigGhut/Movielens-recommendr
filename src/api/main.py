from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src import MODEL_NAME
from src.config import get_cors_origins, get_pipeline_paths


# Fallback used only when data or weights are missing. Health reports this
# explicitly so a non-mock deployment can never look like a real one.
class MockPipeline:
    def __init__(self):
        self.user2idx = {}
        self.idx2item = {}
        self.popularity_recommendations = []
        self.model_name = "Mock (artifacts unavailable)"
        self.is_mock = True

    def recommend(self, user_id, top_k=10):
        return []

    def get_user_history(self, user_id):
        return []


def _load_model_config(config_path: Path) -> dict:
    if not config_path.exists():
        return {}
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    paths = get_pipeline_paths()
    config = _load_model_config(paths.model_config_path)

    try:
        import numpy as np

        from src.data.feature_store import (
            build_item_features,
            build_recent_centroids,
            build_user_features,
            build_user_genre_profiles,
        )
        from src.data.preprocessing import (
            create_id_mappings,
            load_movies,
            load_ratings,
            load_users,
            temporal_split,
        )
        from src.models.ranker import CatBoostRanker
        from src.pipeline.recommend import RecommendationPipeline
        from src.retrieval.index import FAISSIndex

        print("Загрузка данных...")
        data_dir = paths.raw_data_dir
        movies_df = load_movies(data_dir)
        ratings_df = load_ratings(data_dir)
        users_df = load_users(data_dir)
        train_df, _val_df, _test_df = temporal_split(ratings_df)

        # Индекс эмбеддингов построен по train. Признаки тоже только из train,
        # иначе статистики валидации и теста попадают в скоры.
        user2idx, item2idx = create_id_mappings(train_df)
        idx2item = {v: k for k, v in item2idx.items()}

        print("Загрузка фичей...")
        user_features = build_user_features(train_df, movies_df, users_df)
        item_features = build_item_features(train_df, movies_df)
        user_genre_profiles = build_user_genre_profiles(train_df, movies_df)
        recent_k = int(config.get("two_tower", {}).get("recent_k", 10))
        
        print("Загрузка моделей...")
        faiss_index = FAISSIndex.load(paths.faiss_index_path)
        catboost_ranker = CatBoostRanker.load(paths.ranker_path)
        
        user_embs = np.load(paths.user_embeddings_path)
        item_embs = np.load(paths.item_embeddings_path)
        user_recent_embs = build_recent_centroids(train_df, item_embs, user2idx, item2idx, recent_k)
        
        print("Инициализация пайплайна...")
        pipeline = RecommendationPipeline(
            user_embs=user_embs, item_embs=item_embs,
            faiss_index=faiss_index, catboost_ranker=catboost_ranker,
            user_features=user_features, item_features=item_features,
            user2idx=user2idx, item2idx=item2idx, idx2item=idx2item,
            movies_df=movies_df, ratings_df=ratings_df, config=config, user_genre_profiles=user_genre_profiles,
            user_recent_embs=user_recent_embs, blend_path=paths.ranker_blend_path,
        )
        app.state.pipeline = pipeline
        app.state.paths = paths
        print("Модели успешно загружены!")

    except Exception as exc:  # noqa: BLE001 - missing data or weights must still boot the mock pipeline
        print(f"Внимание: Ошибка при загрузке полных моделей ({exc}). Запуск в мок-режиме.")
        app.state.pipeline = MockPipeline()
        app.state.paths = paths

    yield
    # Очистка ресурсов, если нужно

app = FastAPI(
    title="Movie Recommender API",
    description=f"{MODEL_NAME} Recommender System",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_cors_origins()),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

from src.api.routers import recommend

app.include_router(recommend.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
