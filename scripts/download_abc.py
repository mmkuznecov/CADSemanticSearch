"""
scripts/download_abc.py
─────────────────────────────────────────────────────────────
Download ABC dataset chunks (.7z archives) from the public URL list.

  python -m scripts.download_abc --formats obj feat --chunks 0 1 2

The ABC dataset is published as ~100 chunks of ~10k models each; each
chunk has separate OBJ and FEAT archives.

A url-list file (default `all_v00.txt`) tells us where to fetch each
chunk's archive. Files are streamed to disk with resumable HTTP range
requests when available.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import requests
from tqdm import tqdm

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# URL list parsing
# ─────────────────────────────────────────────────────────────


def parse_url_list(path: Path) -> dict[tuple[str, int], str]:
    """Parse the URL list. Returns {(format, chunk_idx): url}.

    Expected line format (whitespace-separated):
        <chunk_idx>  <format>  <url>
    Lines starting with '#' or empty are ignored.
    """
    out: dict[tuple[str, int], str] = {}
    if not path.exists():
        log.warning(f"URL list not found: {path}")
        return out

    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 2:
                url, filename = parts
                match = re.fullmatch(r"abc_(\d+)_(\w+)_v\d+\.7z", filename)
                if match:
                    out[(match[2].lower(), int(match[1]))] = url
                continue
            if len(parts) < 3:
                continue
            try:
                idx = int(parts[0])
            except ValueError:
                continue
            fmt = parts[1].lower()
            url = parts[2]
            out[(fmt, idx)] = url
    return out


# ─────────────────────────────────────────────────────────────
# Download with resume
# ─────────────────────────────────────────────────────────────


def download_with_resume(url: str, dest: Path, chunk_size: int = 1 << 20):
    """HTTP download with Range-resume on partial files."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0

    headers = {}
    mode = "wb"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416 and resp.headers.get("Content-Range") == f"bytes */{existing}":
            return
        if resp.status_code in (200, 206):
            if resp.status_code == 200:
                mode, existing = "wb", 0
            elif not resp.headers.get("Content-Range", "").startswith(f"bytes {existing}-"):
                raise RuntimeError("Server returned the wrong byte range")
            total = int(resp.headers.get("Content-Length", 0))
            if resp.status_code == 206:
                total += existing

            with (
                open(dest, mode) as fh,
                tqdm(
                    total=total,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                ) as bar,
            ):
                for piece in resp.iter_content(chunk_size=chunk_size):
                    fh.write(piece)
                    bar.update(len(piece))
        else:
            raise RuntimeError(f"HTTP {resp.status_code} fetching {url}: {resp.text[:200]}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Download ABC dataset chunks")
    parser.add_argument(
        "--urls",
        default="all_v00.txt",
        help="Path to chunk url-list file (format: url filename or idx fmt url)",
    )
    parser.add_argument("--out", default="data/raw", help="Output dir")
    parser.add_argument("--formats", nargs="+", default=["obj", "feat"])
    parser.add_argument(
        "--chunks", nargs="+", type=int, required=True, help="Chunk indices to fetch"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print URLs without downloading")
    args = parser.parse_args()

    urls = parse_url_list(Path(args.urls))
    if not urls:
        log.error(f"No URLs parsed from {args.urls}")
        raise SystemExit(1)

    failed = False
    out_root = Path(args.out)

    for fmt in args.formats:
        for idx in args.chunks:
            key = (fmt, idx)
            if key not in urls:
                failed = True
                log.warning(f"No URL for chunk {idx} format '{fmt}' — skipping")
                continue
            url = urls[key]
            name = f"abc_{idx:04d}_{fmt}_v00.7z"
            dest = out_root / fmt / name

            if args.dry_run:
                print(f"{key} → {url} → {dest}")
                continue

            try:
                log.info(f"Downloading {url} → {dest}")
                download_with_resume(url, dest)
            except Exception as e:
                failed = True
                log.error(f"Failed: {url}: {e}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
