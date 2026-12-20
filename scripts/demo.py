"""Serve the local catalogue and browser build on the same loopback port."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from fastapi.staticfiles import StaticFiles


def prepare(root):
    if (root / "catalogue.db").exists():
        return
    from scripts.collection import build, examples

    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as folder:
        staged = Path(folder) / "catalogue"
        build(staged, examples())
        (staged / "demo.flag").touch()
        staged.rename(root)


if __name__ == "__main__":
    prepare(Path(os.environ.setdefault("CAD_DATA", "data/demo")))
    from api.main import app

    if Path("ui/dist/index.html").exists():
        app.mount("/", StaticFiles(directory="ui/dist", html=True), name="ui")
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("CAD_PORT", "8017")))
