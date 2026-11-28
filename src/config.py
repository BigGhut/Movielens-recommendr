"""Project configuration and artifact paths.

All runtime paths live in ``configs/pipeline_config.yaml`` (or the file named by
``RECSYS_PIPELINE_CONFIG``). Relative paths in that file are resolved from the
repository root, so commands do not depend on the current working directory.
"""

import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import yaml

PIPELINE_CONFIG_ENV = "RECSYS_PIPELINE_CONFIG"
MODEL_CONFIG_ENV = "RECSYS_MODEL_CONFIG"

DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)

DEFAULT_PIPELINE_CONFIG = {
    "data_dir": "data",
    "raw_data_dir": "data/raw/ml-1m",
    "models_dir": "artifacts/models",
    "indexes_dir": "artifacts/indexes",
    "metrics_path": "metrics.json",
    "model_config_path": "configs/model_config.yaml",
    "api": {"cors_origins": list(DEFAULT_CORS_ORIGINS)},
}


def _find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = _find_project_root()


def _packaged_config(name: str) -> dict:
    try:
        resource = files("configs").joinpath(name)
        return yaml.safe_load(resource.read_text(encoding="utf-8")) or {}
    except (ModuleNotFoundError, FileNotFoundError):
        return {}


def _pipeline_config_source(path: str | Path | None) -> tuple[Path, bool]:
    """Return the config path and whether its absence must be an error."""
    if path is not None:
        return Path(path).expanduser().resolve(), True
    env_override = os.environ.get(PIPELINE_CONFIG_ENV)
    if env_override:
        return Path(env_override).expanduser().resolve(), True
    return PROJECT_ROOT / "configs" / "pipeline_config.yaml", False


def load_pipeline_config(path: str | Path | None = None) -> dict:
    config_path, required = _pipeline_config_source(path)
    if not config_path.exists():
        if required:
            raise FileNotFoundError(f"Pipeline config not found: {config_path}")
        return _packaged_config("pipeline_config.yaml")
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class PipelinePaths:
    data_dir: Path
    raw_data_dir: Path
    models_dir: Path
    indexes_dir: Path
    metrics_path: Path
    model_config_path: Path
    cors_origins: tuple[str, ...]

    @property
    def user_embeddings_path(self) -> Path:
        return self.models_dir / "user_embeddings.npy"

    @property
    def item_embeddings_path(self) -> Path:
        return self.models_dir / "item_embeddings.npy"

    @property
    def faiss_index_path(self) -> Path:
        return self.indexes_dir / "faiss_index.index"

    @property
    def ranker_path(self) -> Path:
        return self.models_dir / "catboost_ranker.cbm"

    @property
    def ranker_blend_path(self) -> Path:
        return self.models_dir / "ranker_blend.json"


def get_pipeline_paths(config_path: str | Path | None = None) -> PipelinePaths:
    config = load_pipeline_config(config_path)
    merged = {**DEFAULT_PIPELINE_CONFIG, **config}
    raw_data_dir = _resolve_path(merged["raw_data_dir"])
    model_config_value = merged.get("model_config_path") or DEFAULT_PIPELINE_CONFIG["model_config_path"]
    model_config_path = _resolve_path(model_config_value)

    env_model_config = os.environ.get(MODEL_CONFIG_ENV)
    if env_model_config:
        model_config_path = Path(env_model_config).expanduser().resolve()
        if not model_config_path.exists():
            raise FileNotFoundError(f"Model config not found: {model_config_path}")

    return PipelinePaths(
        data_dir=_resolve_path(merged["data_dir"]),
        raw_data_dir=raw_data_dir,
        models_dir=_resolve_path(merged["models_dir"]),
        indexes_dir=_resolve_path(merged["indexes_dir"]),
        metrics_path=_resolve_path(merged["metrics_path"]),
        model_config_path=model_config_path,
        cors_origins=get_cors_origins(config),
    )


def get_cors_origins(config: dict | None = None) -> tuple[str, ...]:
    payload = config if config is not None else load_pipeline_config()
    configured = (payload.get("api") or {}).get("cors_origins") or DEFAULT_CORS_ORIGINS
    origins = tuple(origin for origin in configured if origin and origin != "*")
    return origins or DEFAULT_CORS_ORIGINS
