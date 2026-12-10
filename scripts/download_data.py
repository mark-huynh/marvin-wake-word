"""Download and extract Google Speech Commands v2 (~2.4 GB) into data/.

Usage: python scripts/download_data.py

An interrupted download resumes from the partial file on the next run.
"""

import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

from marvin import config

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
CHUNK = 1 << 20


def _download(url: str, dest: Path) -> None:
    """Stream `url` to `dest`, appending to an existing partial file when the server supports it."""
    done = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # partial file already holds the whole archive
            return
        raise
    with resp:
        resumed = resp.status == 206
        if done and not resumed:
            done = 0
        total = done + int(resp.headers["Content-Length"])
        with open(dest, "ab" if resumed else "wb") as f:
            while chunk := resp.read(CHUNK):
                f.write(chunk)
                done += len(chunk)
                sys.stdout.write(f"\r  {done / 1e9:.2f} / {total / 1e9:.2f} GB")
                sys.stdout.flush()
    print()
    if done != total:
        raise OSError(f"Download incomplete ({done} of {total} bytes). Rerun to resume.")


def main() -> None:
    archive = config.DATA_DIR / "speech_commands_v0.02.tar.gz"
    partial = archive.with_suffix(".part")
    # The archive is deleted only after extraction finishes, so a leftover archive means
    # a previous extraction was interrupted.
    if (config.DATASET_DIR / "validation_list.txt").exists() and not archive.exists():
        print(f"Dataset already present at {config.DATASET_DIR}")
        return

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not archive.exists():
        print(f"Downloading {URL}")
        _download(URL, partial)
        partial.rename(archive)

    print(f"Extracting to {config.DATASET_DIR}")
    with tarfile.open(archive) as tar:
        tar.extractall(config.DATASET_DIR, filter="data")
    archive.unlink()
    print("Done.")


if __name__ == "__main__":
    main()
