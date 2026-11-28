from src import MODEL_NAME
from src.api.main import app
from src.config import PROJECT_ROOT
from src.pipeline.recommend import model_name_for_ranker


def test_production_model_name():
    assert MODEL_NAME == "Two-Tower + CatBoost"


def test_model_name_reflects_actual_ranker_mode():
    assert model_name_for_ranker("blend", 0.25) == "Two-Tower + CatBoost"
    assert model_name_for_ranker("blend", 0.0) == "Two-Tower (retrieval only)"
    assert model_name_for_ranker("retrieval", 0.0) == "Two-Tower (retrieval only)"


def test_api_description_matches_production_pipeline():
    assert MODEL_NAME in app.description
    assert "HeteroGNN" not in app.description


def test_ui_does_not_claim_the_experimental_gnn():
    html = (PROJECT_ROOT / "app" / "index.html").read_text(encoding="utf-8")
    assert "HeteroGNN" not in html
    assert "Two-Tower" in html


def test_ui_surfaces_degraded_mock_state():
    script = (PROJECT_ROOT / "app" / "main.js").read_text(encoding="utf-8")
    assert "is_mock" in script
