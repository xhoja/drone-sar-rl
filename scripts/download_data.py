#!/usr/bin/env python3
"""Download and extract the HERIDAL dataset (PASCAL VOC copy on Zenodo).

Source: https://zenodo.org/records/5662351  (CC BY 3.0)
File:   heridal_keras_retinanet_voc.zip, 8,311,735,812 bytes, md5 c2b625ae986898a870b9d8a907aefe45

Run on Colab/Kaggle, not a laptop: the zip is 8.3 GB and extracts to about the same.

    python scripts/download_data.py                  # download + verify + extract into data/raw/
    python scripts/download_data.py --delete-zip     # same, then remove the zip to save disk
    python scripts/download_data.py --dest /content/data/raw
    # Colab with Drive (free Drive is 15 GB, so keep only the zip there; extract to local disk):
    python scripts/download_data.py --zip-dir /content/drive/MyDrive/drone-sar-rl --dest /content/data/raw

Behaviour:
- Resumable: an interrupted download continues from the partial file (HTTP Range).
- Verifies size and md5 before extracting; a corrupt file is renamed, never extracted.
  A passed check is cached in <zip>.md5ok (size + mtime), so later sessions skip re-hashing.
- Idempotent: skips download/extract steps that are already done.
- Extraction skips macOS junk (__MACOSX/, ._*) and refuses paths that escape the target dir.

Result layout:
    <dest>/heridal_keras_retinanet_voc/{Annotations,JPEGImages,ImageSets/Main}
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/5662351/files/heridal_keras_retinanet_voc.zip/content"
ZIP_NAME = "heridal_keras_retinanet_voc.zip"
SIZE = 8_311_735_812
MD5 = "c2b625ae986898a870b9d8a907aefe45"
ROOT_DIR = "heridal_keras_retinanet_voc"
DONE_MARKER = ".extracted_ok"

CHUNK = 8 * 1024 * 1024
MAX_RETRIES = 5

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = REPO_ROOT / "data" / "raw"


def _progress(done: int, total: int, t0: float) -> None:
    elapsed = max(time.time() - t0, 1e-6)
    pct = 100 * done / total
    mbps = done / elapsed / 1e6
    sys.stderr.write(f"\r  {done / 1e9:6.2f} / {total / 1e9:.2f} GB  {pct:5.1f}%  {mbps:6.1f} MB/s")
    sys.stderr.flush()


def download(zip_path: Path) -> None:
    """Download URL to zip_path, resuming from a partial .part file if present."""
    part = zip_path.with_suffix(zip_path.suffix + ".part")
    for attempt in range(1, MAX_RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == SIZE:
            break
        if have > SIZE:
            print(f"  partial file larger than expected ({have} B); restarting")
            part.unlink()
            have = 0
        req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:
                    print("  server ignored Range header; restarting from 0")
                    have = 0
                mode = "ab" if have else "wb"
                print(f"  attempt {attempt}: {'resuming at ' + format(have, ',') + ' B' if have else 'starting'}")
                t0, start = time.time(), have
                with open(part, mode) as f:
                    while chunk := resp.read(CHUNK):
                        f.write(chunk)
                        have += len(chunk)
                        _progress(have - start, SIZE - start, t0)
                sys.stderr.write("\n")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            sys.stderr.write("\n")
            print(f"  download error: {e}")
            if attempt == MAX_RETRIES:
                raise SystemExit(f"Giving up after {MAX_RETRIES} attempts; rerun to resume.")
            time.sleep(min(2**attempt, 30))
            continue
        if part.stat().st_size == SIZE:
            break
    part.rename(zip_path)


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    t0, done = time.time(), 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            done += len(chunk)
            _progress(done, SIZE, t0)
    sys.stderr.write("\n")
    return h.hexdigest()


def _stamp(zip_path: Path) -> str:
    st = zip_path.stat()
    return f"{MD5} {st.st_size} {int(st.st_mtime)}\n"


def verify(zip_path: Path) -> None:
    ok_file = zip_path.with_name(zip_path.name + ".md5ok")
    if ok_file.exists() and ok_file.read_text() == _stamp(zip_path):
        print("  md5 already verified (cached)")
        return
    size = zip_path.stat().st_size
    if size != SIZE:
        bad = zip_path.with_suffix(".zip.bad")
        zip_path.rename(bad)
        raise SystemExit(f"Size mismatch: {size} != {SIZE}. Moved to {bad}; rerun to re-download.")
    print("  computing md5 ...")
    got = md5sum(zip_path)
    if got != MD5:
        bad = zip_path.with_suffix(".zip.bad")
        zip_path.rename(bad)
        raise SystemExit(f"MD5 mismatch: {got} != {MD5}. Moved to {bad}; rerun to re-download.")
    print(f"  md5 OK ({got})")
    ok_file.write_text(_stamp(zip_path))


def _is_junk(name: str) -> bool:
    return name.startswith("__MACOSX/") or Path(name).name.startswith("._") or Path(name).name == ".DS_Store"


def extract(zip_path: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if not _is_junk(m.filename)]
        print(f"  extracting {len(members)} entries (skipping macOS junk)")
        for i, m in enumerate(members, 1):
            target = (dest / m.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise SystemExit(f"Unsafe path in zip: {m.filename}")
            z.extract(m, dest)
            if i % 200 == 0 or i == len(members):
                sys.stderr.write(f"\r  {i}/{len(members)}")
        sys.stderr.write("\n")


def summarize(root: Path) -> None:
    ann, img = root / "Annotations", root / "JPEGImages"
    for split in ("train", "test"):
        n_img = len(list(img.glob(f"{split}_*.jpg")))
        n_xml = len(list(ann.glob(f"{split}_*.xml")))
        print(f"  {split:5s}: {n_img:5d} images, {n_xml:5d} annotations")
    print("  note: image and annotation counts differ in the source zip; reconcile in VOC parsing.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help=f"output directory (default: {DEFAULT_DEST})")
    ap.add_argument("--zip-dir", type=Path, default=None, help="where the zip lives (default: same as --dest)")
    ap.add_argument("--delete-zip", action="store_true", help="delete the zip after successful extraction")
    ap.add_argument("--no-extract", action="store_true", help="download and verify only")
    args = ap.parse_args()

    dest: Path = args.dest
    zip_dir: Path = args.zip_dir or dest
    dest.mkdir(parents=True, exist_ok=True)
    zip_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zip_dir / ZIP_NAME
    root = dest / ROOT_DIR
    marker = root / DONE_MARKER

    if marker.exists():
        print(f"Already extracted: {root}")
        summarize(root)
        return

    needs: dict[Path, int] = {}
    if not zip_path.exists():
        needs[zip_dir.resolve()] = SIZE
    if not args.no_extract:
        needs[dest.resolve()] = needs.get(dest.resolve(), 0) + SIZE
    for d, need in needs.items():
        free = shutil.disk_usage(d).free
        if free < need:
            raise SystemExit(f"Not enough disk at {d}: {free / 1e9:.1f} GB free, need about {need / 1e9:.1f} GB.")

    if zip_path.exists():
        print(f"[1/3] zip present: {zip_path}")
    else:
        print(f"[1/3] downloading HERIDAL ({SIZE / 1e9:.1f} GB) -> {zip_path}")
        download(zip_path)

    print("[2/3] verifying")
    verify(zip_path)

    if args.no_extract:
        print("Done (download only).")
        return

    print(f"[3/3] extracting -> {dest}")
    extract(zip_path, dest)
    marker.write_text(f"md5={MD5}\n")
    summarize(root)

    if args.delete_zip:
        zip_path.unlink()
        zip_path.with_name(zip_path.name + ".md5ok").unlink(missing_ok=True)
        print(f"  deleted {zip_path}")
    print("Done.")


if __name__ == "__main__":
    main()
