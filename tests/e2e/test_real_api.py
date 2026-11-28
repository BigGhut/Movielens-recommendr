"""Non-mock E2E: tiny real data -> real training scripts -> real FastAPI app."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests
import yaml

from src.config import PROJECT_ROOT
from src.pipeline.recommend import model_name_for_ranker

pytestmark = pytest.mark.real_api

N_USERS = 24
N_MOVIES = 48


def _write_raw_data(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    ratings = []
    for user_id in range(1, N_USERS + 1):
        for k in range(8):
            item_id = ((user_id - 1) * 7 + k) % N_MOVIES + 1
            rating = 5 if k < 3 or k >= 6 else 4
            ratings.append(f"{user_id}::{item_id}::{rating}::{user_id * 1000 + k}")

    users = [f"{u}::{'F' if u % 2 else 'M'}::{18 + u % 40}::{u % 20}::12345" for u in range(1, N_USERS + 1)]
    genres = ["Action", "Comedy", "Drama", "Action|Comedy"]
    movies = [
        f"{m}::Movie {m} ({1990 + m % 20})::{genres[m % len(genres)]}"
        for m in range(1, N_MOVIES + 1)
    ]

    (raw_dir / "ratings.dat").write_text("\n".join(ratings) + "\n", encoding="latin-1")
    (raw_dir / "users.dat").write_text("\n".join(users) + "\n", encoding="latin-1")
    (raw_dir / "movies.dat").write_text("\n".join(movies) + "\n", encoding="latin-1")


def _write_configs(tmp_path: Path) -> tuple[Path, Path]:
    raw_dir = tmp_path / "data" / "raw"
    models_dir = tmp_path / "artifacts" / "models"
    indexes_dir = tmp_path / "artifacts" / "indexes"
    _write_raw_data(raw_dir)

    def as_posix(path: Path) -> str:
        return path.as_posix()

    model_config = {
        "two_tower": {
            "embedding_dim": 8,
            "hidden_dim": 16,
            "output_dim": 8,
            "learning_rate": 0.01,
            "weight_decay": 1.0e-5,
            "epochs": 2,
            "batch_size": 64,
            "temperature": 0.07,
            "seed": 42,
            "recent_k": 3,
            "popularity_negatives": 2,
        },
        "ranker": {
            "iterations": 10,
            "learning_rate": 0.1,
            "depth": 2,
            "l2_leaf_reg": 3.0,
            "subsample": 0.8,
            "bootstrap_type": "MVS",
            "seed": 42,
            "positive_threshold": 4,
        },
        "pipeline": {"retrieval_top_k": 200},
    }
    pipeline_config = {
        "data_dir": as_posix(tmp_path / "data"),
        "raw_data_dir": as_posix(raw_dir),
        "models_dir": as_posix(models_dir),
        "indexes_dir": as_posix(indexes_dir),
        "metrics_path": as_posix(tmp_path / "metrics.json"),
        "model_config_path": as_posix(tmp_path / "model_config.yaml"),
        "api": {"cors_origins": ["http://localhost:5173"]},
    }

    model_path = tmp_path / "model_config.yaml"
    pipeline_path = tmp_path / "pipeline_config.yaml"
    model_path.write_text(yaml.safe_dump(model_config), encoding="utf-8")
    pipeline_path.write_text(yaml.safe_dump(pipeline_config), encoding="utf-8")
    return model_path, pipeline_path


def _run(command: list[str], *, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def real_artifacts(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("real_api")
    model_config, pipeline_config = _write_configs(tmp_path)
    config_args = ["--config", str(model_config), "--pipeline-config", str(pipeline_config)]

    retrieval = _run([sys.executable, "-m", "src.models.train_retrieval", *config_args])
    assert retrieval.returncode == 0, f"retrieval training failed:\n{retrieval.stdout}\n{retrieval.stderr}"

    ranker = _run([sys.executable, "-m", "src.models.train_ranker", *config_args])
    assert ranker.returncode == 0, f"ranker training failed:\n{ranker.stdout}\n{ranker.stderr}"

    evaluation = _run([sys.executable, "evaluate.py", *config_args])
    assert evaluation.returncode == 0, f"evaluation failed:\n{evaluation.stdout}\n{evaluation.stderr}"

    metrics_path = tmp_path / "metrics.json"
    assert metrics_path.exists()

    blend_path = tmp_path / "artifacts" / "models" / "ranker_blend.json"
    blend = json.loads(blend_path.read_text(encoding="utf-8"))
    expected_model = model_name_for_ranker(blend["mode"], float(blend["beta"]))

    env = os.environ.copy()
    env["RECSYS_PIPELINE_CONFIG"] = str(pipeline_config)
    env["RECSYS_MODEL_CONFIG"] = str(model_config)
    port = _free_port()
    log_path = tmp_path / "server.log"
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )

    base_url = f"http://127.0.0.1:{port}"
    started = False
    for _ in range(300):
        try:
            response = requests.get(f"{base_url}/health", timeout=0.5)
            if response.status_code == 200:
                started = True
                break
        except requests.RequestException:
            pass
        time.sleep(0.2)

    try:
        if not started:
            raise RuntimeError(f"Real API failed to start.\n{log_path.read_text(errors='replace')}")
        yield {
            "base_url": base_url,
            "paths": {"raw_dir": tmp_path / "data" / "raw", "metrics": metrics_path},
            "log_path": log_path,
            "model_config": model_config,
            "pipeline_config": pipeline_config,
            "expected_model": expected_model,
        }
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def test_non_mock_entrypoints_are_real(retrieval_train_script, reranking_train_script, evaluate_script):
    for script in (retrieval_train_script, reranking_train_script, evaluate_script):
        assert "mock" not in script.lower()
        assert (PROJECT_ROOT / script).exists(), f"missing real entrypoint: {script}"


def test_real_api_health_is_not_mock(real_artifacts):
    response = requests.get(f"{real_artifacts['base_url']}/health", timeout=5)
    assert response.status_code == 200
    payload = response.json()
    log = real_artifacts["log_path"].read_text(errors="replace")
    assert payload["status"] == "ok"
    assert payload["model"] == real_artifacts["expected_model"], f"real API fell back to mock:\n{log}"
    assert payload["model"] in {"Two-Tower + CatBoost", "Two-Tower (retrieval only)"}
    assert payload["is_mock"] is False
    assert payload["num_items"] == N_MOVIES
    assert payload["num_users"] == N_USERS


def test_real_api_recommendations_schema(real_artifacts):
    response = requests.get(f"{real_artifacts['base_url']}/recommend/1", timeout=5)
    assert response.status_code == 200
    payload = response.json()
    assert payload["user_id"] == 1
    assert payload["is_cold_start"] is False
    assert len(payload["recommendations"]) == 10
    for item in payload["recommendations"]:
        assert set(item) == {"item_id", "title", "genres", "score"}
        assert isinstance(item["item_id"], int)
        assert item["title"]
        assert item["genres"]
        assert isinstance(item["score"], float)


def test_real_api_cold_start(real_artifacts):
    response = requests.get(f"{real_artifacts['base_url']}/recommend/999999", timeout=5)
    assert response.status_code == 200
    payload = response.json()
    assert payload["is_cold_start"] is True
    assert len(payload["recommendations"]) == 10


def test_real_api_metrics_match_file(real_artifacts):
    response = requests.get(f"{real_artifacts['base_url']}/metrics", timeout=5)
    assert response.status_code == 200
    expected = json.loads(real_artifacts["paths"]["metrics"].read_text(encoding="utf-8"))
    assert response.json() == expected


def test_real_api_cors_only_allows_configured_origin(real_artifacts):
    allowed = requests.get(
        f"{real_artifacts['base_url']}/health",
        headers={"Origin": "http://localhost:5173"},
        timeout=5,
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    denied = requests.get(
        f"{real_artifacts['base_url']}/health",
        headers={"Origin": "http://evil.example"},
        timeout=5,
    )
    assert "access-control-allow-origin" not in denied.headers
