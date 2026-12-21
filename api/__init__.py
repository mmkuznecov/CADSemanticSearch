"""FastAPI backend. Run with:

    uvicorn api.main:app --reload --port 8000

Or as a module:

    python -m api.main
"""

__all__ = ["app"]


def __getattr__(name: str):
    # Keep "from api import app" without loading HTTP routes for CLI imports of api.search.
    if name == "app":
        from .main import app

        return app
    raise AttributeError(name)
