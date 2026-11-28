"""Optional extras must not be needed for a base import."""

import subprocess
import sys
import textwrap

from src.config import PROJECT_ROOT


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_optional_branches_import_without_extras():
    result = _run(
        """
        import importlib
        import sys

        BLOCKED = {"torch_geometric", "transformers", "PIL"}

        class Blocker:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in BLOCKED:
                    raise ImportError(f"blocked optional dependency {fullname}")
                return None

        sys.meta_path.insert(0, Blocker())

        for name in (
            "src.models.hetero_gnn",
            "src.data.graph_builder",
            "src.models.train_gnn",
            "src.models.multimodal_encoders",
            "src.data.extract_multimodal_features",
        ):
            importlib.import_module(name)
        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr


def test_missing_gnn_extra_names_the_extra():
    result = _run(
        """
        import sys

        class Blocker:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] == "torch_geometric":
                    raise ImportError("blocked torch_geometric")
                return None

        sys.meta_path.insert(0, Blocker())

        from src.models.hetero_gnn import RelationAwareGNN
        RelationAwareGNN(8, 2, 3, 4)
        """
    )
    assert result.returncode != 0
    assert "gnn" in result.stderr
    assert "pip install" in result.stderr


def test_missing_multimodal_extra_names_the_extra():
    result = _run(
        """
        import sys

        class Blocker:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"transformers", "PIL"}:
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, Blocker())

        from src.models.multimodal_encoders import TextEncoder
        TextEncoder()
        """
    )
    assert result.returncode != 0
    assert "multimodal" in result.stderr
    assert "pip install" in result.stderr
