from importlib.resources import files

import pytest
import yaml
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import PROJECT_ROOT, get_cors_origins, get_pipeline_paths
from src.evaluation.metrics_io import read_metrics, write_metrics


def test_default_configs_are_packaged():
    package = files("configs")
    assert package.joinpath("pipeline_config.yaml").is_file()
    assert package.joinpath("model_config.yaml").is_file()


def test_missing_pipeline_config_env_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("RECSYS_MODEL_CONFIG", raising=False)
    monkeypatch.setenv("RECSYS_PIPELINE_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        get_pipeline_paths()


def test_missing_model_config_env_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("RECSYS_PIPELINE_CONFIG", raising=False)
    monkeypatch.setenv("RECSYS_MODEL_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        get_pipeline_paths()


def test_default_metrics_path_is_project_relative(monkeypatch, tmp_path):
    monkeypatch.delenv("RECSYS_PIPELINE_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    paths = get_pipeline_paths()
    assert paths.metrics_path == PROJECT_ROOT / "metrics.json"


def test_metrics_written_and_read_through_api_from_other_cwd(monkeypatch, tmp_path):
    metrics_path = tmp_path / "nested" / "metrics.json"
    config_path = tmp_path / "pipeline_config.yaml"
    config = {
        "data_dir": str(tmp_path / "data"),
        "raw_data_dir": str(tmp_path / "raw"),
        "models_dir": str(tmp_path / "models"),
        "indexes_dir": str(tmp_path / "indexes"),
        "metrics_path": str(metrics_path),
        "model_config_path": str(tmp_path / "model_config.yaml"),
        "api": {"cors_origins": ["http://localhost:5173"]},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("RECSYS_PIPELINE_CONFIG", str(config_path))

    results = {
        "popularity_baseline": {"recall@10": 0.1},
        "retrieval_only": {"recall@10": 0.2},
        "full_pipeline": {"recall@10": 0.3},
    }
    write_metrics(metrics_path, results)
    assert read_metrics(metrics_path) == results

    monkeypatch.chdir(tmp_path)
    with TestClient(app) as client:
        response = client.get("/metrics")
    assert response.status_code == 200
    assert response.json() == results


def test_cors_origins_are_explicit():
    origins = get_cors_origins()
    assert "*" not in origins
    assert "http://localhost:5173" in origins


def test_cors_middleware_allows_only_configured_origin():
    with TestClient(app) as client:
        allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

        denied = client.get("/health", headers={"Origin": "http://evil.example"})
        assert "access-control-allow-origin" not in denied.headers
