"""Download and safely extract the TensorFlow Flowers dataset."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tarfile
import threading
import time
import urllib.request
from typing import Iterable


def _download_range_chunk(url: str, start: int, end: int, dest_path: Path, offset: int) -> int:
    """Download a byte range [start, end] with retries and write directly at offset."""
    for attempt in range(20):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            if len(data) != (end - start + 1):
                raise IOError(f"Short range read: expected {end - start + 1}, got {len(data)}")
            with dest_path.open("r+b") as handle:
                handle.seek(offset)
                handle.write(data)
            return len(data)
        except Exception:
            time.sleep(min(2.0, 0.3 * (attempt + 1)))
    raise RuntimeError(f"Failed chunk {start}-{end} after 20 attempts")


def _fast_download(url: str, archive_path: Path, num_workers: int = 6) -> None:
    """Download file using checkpointed parallel HTTP Range requests when supported."""
    head_req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head_req, timeout=20) as resp:
        total_size = int(resp.headers.get("Content-Length", "0"))
        accept_ranges = resp.headers.get("Accept-Ranges", "").lower()

    if total_size <= 0 or "bytes" not in accept_ranges:
        urllib.request.urlretrieve(url, archive_path)
        return

    chunk_size = 512 * 1024  # 512 KB chunks
    ranges = [
        (start, min(start + chunk_size - 1, total_size - 1))
        for start in range(0, total_size, chunk_size)
    ]

    tmp_path = archive_path.with_suffix(archive_path.suffix + ".part")
    state_path = archive_path.with_suffix(archive_path.suffix + ".state.json")
    completed = set()
    if tmp_path.exists() and tmp_path.stat().st_size == total_size and state_path.exists():
        try:
            completed = set(json.loads(state_path.read_text()))
        except Exception:
            completed = set()
    else:
        with tmp_path.open("wb") as handle:
            handle.truncate(total_size)

    downloaded = sum(ranges[i][1] - ranges[i][0] + 1 for i in completed)
    pending = [(i, ranges[i][0], ranges[i][1]) for i in range(len(ranges)) if i not in completed]
    lock = threading.Lock()
    last_print = [0.0]

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(_download_range_chunk, url, s, e, tmp_path, s): (i, e - s + 1)
            for i, s, e in pending
        }
        for future in as_completed(futures):
            idx, sz = futures[future]
            future.result()
            with lock:
                completed.add(idx)
                downloaded += sz
                if len(completed) % 10 == 0 or time.time() - last_print[0] > 5:
                    state_path.write_text(json.dumps(sorted(completed)))
                    pct = 100.0 * downloaded / total_size
                    print(f"  Downloaded {downloaded / (1024 * 1024):.1f} / {total_size / (1024 * 1024):.1f} MB ({pct:.1f}%)", flush=True)
                    last_print[0] = time.time()

    if tmp_path.stat().st_size != total_size:
        raise IOError(f"Downloaded size mismatch: {tmp_path.stat().st_size} vs {total_size}")
    tmp_path.replace(archive_path)
    state_path.unlink(missing_ok=True)


def _safe_extract_tar(tar: tarfile.TarFile, destination: Path) -> None:
    """Extract tar archive safely, preventing path traversal attacks."""
    dest_resolved = destination.resolve()
    for member in tar.getmembers():
        member_path = (dest_resolved / member.name).resolve()
        if not str(member_path).startswith(str(dest_resolved)):
            raise RuntimeError(f"Unsafe archive path detected: {member.name}")
    tar.extractall(path=dest_resolved)


def download_and_extract_flowers(
    download_url: str,
    raw_data_dir: Path,
    extracted_dir: Path,
    archive_name: str,
    expected_classes: Iterable[str],
    force_download: bool = False,
) -> Path:
    """Download flower_photos.tgz if missing and extract it into raw_data_dir."""
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_data_dir / archive_name

    if force_download or not archive_path.exists():
        print(f"Downloading TF Flowers archive from {download_url} ...")
        _fast_download(download_url, archive_path, num_workers=12)
        size_mb = archive_path.stat().st_size / (1024 * 1024)
        print(f"Downloaded {archive_path} ({size_mb:.2f} MB).")
    else:
        print(f"Archive already present at {archive_path}; skipping download.")

    if force_download or not extracted_dir.exists():
        print(f"Extracting {archive_path} into {raw_data_dir} ...")
        with tarfile.open(archive_path, "r:gz") as tar:
            _safe_extract_tar(tar, raw_data_dir)
        print(f"Extracted dataset to {extracted_dir}.")
    else:
        print(f"Extracted directory already exists at {extracted_dir}; skipping extraction.")

    missing = [cls for cls in expected_classes if not (extracted_dir / cls).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing expected class directories in {extracted_dir}: {missing}"
        )

    return extracted_dir
