"""joblib-based parallel runner shared by build_index.py and build_pointclouds.py.

Both scripts had ~50 lines of near-identical scaffolding (chunking,
loky setup, sys.path reinsertion in workers, sequential fallback, tqdm
progress reporting). All of that lives here now.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Iterator, Sequence
from typing import TypeVar

from joblib import Parallel, delayed
from tqdm import tqdm

log = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


def chunked(seq: Sequence[T], size: int) -> Iterator[list[T]]:
    """Yield fixed-size chunks. Last chunk may be smaller."""
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])


def ensure_path(project_root: str) -> None:
    """Worker-side helper: ensure project root is on sys.path.

    Needed under spawn-based start methods (macOS/Windows loky) where
    child processes don't inherit the parent's sys.path.
    """
    if project_root not in sys.path:
        sys.path.insert(0, project_root)


def run_chunks(
    chunks: Sequence[Sequence[T]],
    worker_fn: Callable[..., list[R]],
    *worker_args,
    n_jobs: int,
    desc: str = "",
    unit: str = "item",
    on_result: Callable[[R], None] | None = None,
    collect: bool = True,
) -> list[R]:
    """Run `worker_fn(chunk, *worker_args)` over chunks, parallel if possible.

    `worker_fn` must be a top-level function (picklable). It receives a
    chunk plus any extra worker_args and must return a list of per-item
    results. If `on_result` is given it's invoked once per item as
    results arrive — handy for accumulating counters with live tqdm
    updates.

    Parameters
    ----------
    n_jobs : int
        joblib worker count. -1 = all CPUs, 1 = sequential.

    Returns
    -------
    Flat list of all results, in completion order (not input order).
    """
    total = sum(len(c) for c in chunks)
    pbar = tqdm(total=total, desc=desc, unit=unit)
    out: list[R] = []

    def _consume(result_list: list[R]):
        for r in result_list:
            if collect:
                out.append(r)
            if on_result is not None:
                on_result(r)
            pbar.update(1)

    try:
        if n_jobs == 1:
            for chunk in chunks:
                _consume(worker_fn(chunk, *worker_args))
        else:
            gen = Parallel(
                n_jobs=n_jobs,
                backend="loky",
                return_as="generator",
                verbose=0,
            )(delayed(worker_fn)(chunk, *worker_args) for chunk in chunks)
            for chunk_results in gen:
                _consume(chunk_results)
    finally:
        pbar.close()

    return out
