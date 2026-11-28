"""Helpers for imports that belong to optional dependency extras."""

from importlib import import_module
from types import ModuleType


def require_extra(module: str, extra: str, purpose: str = "") -> ModuleType:
    """Import ``module`` or raise an ImportError that names the missing extra."""
    try:
        return import_module(module)
    except ImportError as exc:
        detail = f" for {purpose}" if purpose else ""
        message = (
            f"Optional dependency '{module}' is required{detail}. "
            f"Install the '{extra}' extra: pip install -e '.[{extra}]'."
        )
        raise ImportError(message) from exc
