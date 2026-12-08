"""Resilient parallel downloader for the Elliptic++ Bitcoin Transaction & Actor dataset."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from pathlib import Path
import time
from typing import Dict, Optional
import urllib.request

from src.config import ELLIPTICPP_FILES, HF_BASE_URL, RAW_DIR, ensure_directories

logger = logging.getLogger(__name__)


def _download_single_file(
    filename: str,
    expected_min_bytes: int,
    dest_dir: Path,
    chunk_size: int = 8 * 1024 * 1024,
    max_retries: int = 3,
) -> Dict[str, object]:
    """Download and validate a single CSV file from HuggingFace Hub with retries."""
    dest_path = dest_dir / filename
    # Tolerance of 5% on expected byte size check in case of minor line-ending metadata differences
    min_acceptable = int(expected_min_bytes * 0.95)

    if dest_path.exists() and dest_path.stat().st_size >= min_acceptable:
        size_mb = dest_path.stat().st_size / (1024 * 1024)
        logger.info("Cached file verified: %s (%.2f MB)", filename, size_mb)
        return {
            "filename": filename,
            "path": str(dest_path),
            "bytes": dest_path.stat().st_size,
            "cached": True,
            "elapsed_sec": 0.0,
        }

    url = f"{HF_BASE_URL}/{filename}"
    tmp_path = dest_dir / f"{filename}.part"

    for attempt in range(1, max_retries + 1):
        start_t = time.perf_counter()
        try:
            logger.info("Downloading %s from %s (attempt %d/%d)...", filename, url, attempt, max_retries)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "EllipticPP-GraphMining-Pipeline/1.0"},
            )
            bytes_written = 0
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    bytes_written += len(chunk)

            if bytes_written < min_acceptable:
                raise IOError(
                    f"Incomplete download for {filename}: got {bytes_written} bytes, "
                    f"expected >= {min_acceptable} bytes."
                )

            tmp_path.replace(dest_path)
            elapsed = time.perf_counter() - start_t
            size_mb = bytes_written / (1024 * 1024)
            speed_mbps = size_mb / max(elapsed, 1e-6)
            logger.info(
                "Completed %s: %.2f MB in %.2fs (%.2f MB/s)",
                filename,
                size_mb,
                elapsed,
                speed_mbps,
            )
            return {
                "filename": filename,
                "path": str(dest_path),
                "bytes": bytes_written,
                "cached": False,
                "elapsed_sec": round(elapsed, 3),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Attempt %d failed for %s: %s", attempt, filename, exc)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == max_retries:
                raise
            time.sleep(2.0 * attempt)

    raise RuntimeError(f"Unreachable download failure for {filename}")


def download_ellipticpp(
    dest_dir: Optional[Path] = None,
    max_workers: int = 4,
) -> Dict[str, Dict[str, object]]:
    """Download all 7 Elliptic++ tables concurrently and validate byte integrity."""
    ensure_directories()
    target_dir = dest_dir or RAW_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    manifest: Dict[str, Dict[str, object]] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_download_single_file, fname, min_bytes, target_dir): fname
            for fname, min_bytes in ELLIPTICPP_FILES.items()
        }
        for fut in as_completed(futures):
            fname = futures[fut]
            manifest[fname] = fut.result()

    total_bytes = sum(int(v["bytes"]) for v in manifest.values())
    logger.info(
        "All %d Elliptic++ files ready (%.2f MB total) in %.2fs.",
        len(manifest),
        total_bytes / (1024 * 1024),
        time.perf_counter() - t0,
    )
    return manifest


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    download_ellipticpp()
