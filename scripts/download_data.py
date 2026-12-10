"""Download and extract Google Speech Commands v2 (~2.4 GB) into data/.

Usage: python scripts/download_data.py
"""

import sys
import tarfile
import urllib.request

from marvin import config

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"


def _progress(blocks: int, block_size: int, total: int) -> None:
    done = min(blocks * block_size, total)
    sys.stdout.write(f"\r  {done / 1e9:.2f} / {total / 1e9:.2f} GB")
    sys.stdout.flush()


def main() -> None:
    if (config.DATASET_DIR / "validation_list.txt").exists():
        print(f"Dataset already present at {config.DATASET_DIR}")
        return

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = config.DATA_DIR / "speech_commands_v0.02.tar.gz"
    partial = archive.with_suffix(".part")

    if not archive.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, partial, _progress)
        partial.rename(archive)
        print()

    print(f"Extracting to {config.DATASET_DIR}")
    with tarfile.open(archive) as tar:
        tar.extractall(config.DATASET_DIR, filter="data")
    archive.unlink()
    print("Done.")


if __name__ == "__main__":
    main()
