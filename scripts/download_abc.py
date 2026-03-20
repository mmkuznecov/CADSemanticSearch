"""
ABC Dataset Downloader
Reads all_v00.txt and downloads with per-file byte-level progress + ETA.

Usage:
    python scripts/download_abc.py --formats meta obj feat --end 4
    python scripts/download_abc.py --all
    python scripts/download_abc.py --formats obj --dry-run
"""

import argparse
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    print("Install tqdm for progress bars:  pip install tqdm")
    sys.exit(1)

# ── locate all_v00.txt ────────────────────────────────────────
DEFAULT_URL_LIST = Path(__file__).parent.parent / "all_v00.txt"

FORMATS_AVAILABLE = ["meta", "obj", "feat", "stl2", "step", "para", "stat", "ofs"]

# rough compressed size per chunk in bytes (for pre-flight estimate)
CHUNK_BYTES = {
    "meta": 5 * 1024**2,
    "obj": 150 * 1024**2,
    "feat": 30 * 1024**2,
    "stl2": 80 * 1024**2,
    "step": 200 * 1024**2,
    "para": 300 * 1024**2,
    "stat": 10 * 1024**2,
    "ofs": 50 * 1024**2,
}


# ── helpers ───────────────────────────────────────────────────


def sizeof_fmt(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {u}"
        n /= 1024.0
    return f"{n:.1f} PB"


def parse_url_list(path: Path):
    """
    Parse all_v00.txt → list of (url, filename, fmt, chunk_idx).

    Line format (two columns):
        https://archive.nyu.edu/rest/bitstreams/88595/retrieve  abc_0000_meta_v00.7z
    """
    pat = re.compile(r"abc_(\d{4})_([a-z0-9]+)_v00")
    out = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            url, fname = parts[0], parts[1]
            m = pat.search(fname)
            if not m:
                continue
            out.append((url, fname, m.group(2), int(m.group(1))))
    return out


def filter_entries(entries, formats, start, end):
    fs = set(formats)
    return [
        e for e in entries if e[2] in fs and e[3] >= start and (end < 0 or e[3] <= end)
    ]


# ── core download with byte-level progress ────────────────────


def download_file(
    url: str,
    dest: Path,
    global_bar: tqdm,
    retries: int = 3,
) -> tuple[bool, str]:
    """
    Download url → dest with:
      - HTTP Range resume (picks up where it left off)
      - Byte-by-byte updates to global_bar
    Returns (success, message).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0

    for attempt in range(retries):
        try:
            req = urllib.request.Request(url)
            if existing > 0:
                req.add_header("Range", f"bytes={existing}-")

            with urllib.request.urlopen(req, timeout=120) as resp:
                # Content-Length is the *remaining* bytes when resuming
                content_len = int(resp.headers.get("Content-Length", 0))

                # Inform the global bar of this file's total (if unknown, add as we go)
                if content_len > 0:
                    global_bar.total = (global_bar.total or 0) + content_len  # type: ignore
                    global_bar.refresh()

                mode = "ab" if existing > 0 else "wb"
                with open(dest, mode) as fh:
                    while True:
                        chunk = resp.read(65536)  # 64 KB blocks
                        if not chunk:
                            break
                        fh.write(chunk)
                        global_bar.update(len(chunk))

            final_size = dest.stat().st_size
            return True, sizeof_fmt(final_size)

        except Exception as exc:
            existing = dest.stat().st_size if dest.exists() else 0
            if attempt < retries - 1:
                continue
            return False, str(exc)

    return False, "unknown error"


# ── per-format downloader ─────────────────────────────────────


def download_group(
    fmt: str,
    items: list,  # [(url, fname, fmt, idx), ...]
    outdir: Path,
    workers: int,
) -> dict:
    """Download all chunks for one format, showing a single byte-level bar."""
    fmt_dir = outdir / fmt
    fmt_dir.mkdir(parents=True, exist_ok=True)

    # Pre-filter already-complete files
    todo = []
    skipped = 0
    for url, fname, _fmt, idx in items:
        dest = fmt_dir / fname
        if dest.exists() and dest.stat().st_size > 4096:
            skipped += 1
        else:
            todo.append((url, fname))

    total_chunks = len(items)
    todo_chunks = len(todo)

    print(
        f"\n  [{fmt}]  {total_chunks} chunks total  "
        f"({skipped} already cached, {todo_chunks} to download)"
    )

    if not todo:
        return {
            "fmt": fmt,
            "total": total_chunks,
            "ok": total_chunks,
            "skip": skipped,
            "failed": 0,
            "errors": [],
        }

    # Estimate total bytes from known chunk sizes
    est_bytes = CHUNK_BYTES.get(fmt, 50 * 1024**2) * todo_chunks

    results = {
        "fmt": fmt,
        "total": total_chunks,
        "ok": skipped,
        "skip": skipped,
        "failed": 0,
        "errors": [],
    }
    lock = threading.Lock()
    done_chunks = 0

    # One shared byte-level tqdm bar for this format
    bar = tqdm(
        total=est_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=f"  {fmt:8s}",
        dynamic_ncols=True,
        bar_format=(
            "{desc}: {percentage:3.0f}%|{bar}| "
            "{n_fmt}/{total_fmt} "
            "[{elapsed}<{remaining}, {rate_fmt}]"
            "  {postfix}"
        ),
    )

    def _task(url: str, fname: str):
        nonlocal done_chunks
        dest = fmt_dir / fname
        ok, msg = download_file(url, dest, bar)

        with lock:
            if ok:
                results["ok"] += 1
            else:
                results["failed"] += 1
                results["errors"].append((fname, msg))
            done_chunks += 1
            bar.set_postfix_str(
                f"{done_chunks}/{todo_chunks} chunks  {'✓' if ok else '✗ ' + fname[:20]}"
            )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_task, url, fname) for url, fname in todo]
        for fut in as_completed(futures):
            fut.result()  # re-raises any unexpected exceptions

    bar.close()

    if results["errors"]:
        print(f"\n  ⚠  {results['failed']} failures in [{fmt}]:")
        for fname, msg in results["errors"][:5]:
            print(f"      {fname}: {msg}")

    return results


# ── entry point ───────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download ABC CAD dataset (reads all_v00.txt)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Formats: " + "  ".join(FORMATS_AVAILABLE),
    )
    ap.add_argument(
        "--url-list",
        type=Path,
        default=DEFAULT_URL_LIST,
        help="Path to all_v00.txt (default: next to this script)",
    )
    ap.add_argument(
        "--formats",
        nargs="+",
        default=["meta", "obj", "feat"],
        metavar="FMT",
        help="Formats to download (default: meta obj feat)",
    )
    ap.add_argument(
        "--start", type=int, default=0, help="First chunk index, 0-based (default: 0)"
    )
    ap.add_argument(
        "--end", type=int, default=4, help="Last chunk index inclusive (default: 4)"
    )
    ap.add_argument("--all", action="store_true", help="Download all 100 chunks")
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel downloads per format (default: 4)",
    )
    ap.add_argument("--outdir", type=Path, default=Path("data/raw"))
    ap.add_argument(
        "--dry-run", action="store_true", help="Print plan without downloading"
    )
    args = ap.parse_args()

    if args.all:
        args.end = 9999

    # ── load list ─────────────────────────────────────────────
    if not args.url_list.exists():
        print(f"ERROR: {args.url_list} not found.")
        print("Put all_v00.txt next to this script (or pass --url-list PATH).")
        return 1

    all_entries = parse_url_list(args.url_list)
    selected = filter_entries(all_entries, args.formats, args.start, args.end)

    by_fmt: dict[str, list] = {}
    for e in selected:
        by_fmt.setdefault(e[2], []).append(e)

    # ── plan ──────────────────────────────────────────────────
    print(f"\n{'='*56}")
    print(f"  Formats  : {', '.join(args.formats)}")
    print(f"  Chunks   : {args.start} – {'all' if args.all else args.end}")
    print(f"  Workers  : {args.workers}  |  Output: {args.outdir}")
    print(f"{'='*56}")
    est_total = 0
    for fmt in args.formats:
        n = len(by_fmt.get(fmt, []))
        est = CHUNK_BYTES.get(fmt, 50 * 1024**2) * n
        est_total += est
        print(f"  {fmt:8s}  {n} chunks  ~{sizeof_fmt(est)}")
    print(f"  {'TOTAL':8s}  {len(selected)} files  ~{sizeof_fmt(est_total)}")
    print(f"{'='*56}\n")

    if not selected:
        print("Nothing matched — check --formats / --start / --end.")
        return 1

    if args.dry_run:
        for url, fname, fmt, idx in selected:
            print(f"  [{fmt}] {idx:04d}  {fname}")
            print(f"           {url}")
        return 0

    # ── download one format at a time ─────────────────────────
    all_results = []
    for fmt in args.formats:
        items = by_fmt.get(fmt, [])
        if not items:
            print(f"  No entries found for '{fmt}' — skipping.")
            continue
        r = download_group(fmt, items, args.outdir, args.workers)
        all_results.append(r)

    # ── summary ───────────────────────────────────────────────
    print(f"\n{'='*56}")
    print("  SUMMARY")
    print(f"{'='*56}")
    total_failed = 0
    for r in all_results:
        icon = "✓" if r["failed"] == 0 else "⚠"
        cached = f"  ({r['skip']} cached)" if r["skip"] else ""
        print(
            f"  {icon}  {r['fmt']:8s}  {r['ok']}/{r['total']} ok"
            f"  {r['failed']} failed{cached}"
        )
        total_failed += r["failed"]
    print(f"{'='*56}")

    if total_failed:
        print(f"\n  {total_failed} failure(s) — re-run to retry (resume supported).")
        return 1

    print(f"\n  All done!  Files in: {args.outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
