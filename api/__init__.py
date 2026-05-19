"""FastAPI backend. Run with:

    uvicorn api.main:app --reload --port 8000

Or as a module:

    python -m api.main
"""

from .main import app

__all__ = ["app"]
