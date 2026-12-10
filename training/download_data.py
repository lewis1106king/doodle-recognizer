"""Download a stratified subset of Quick, Draw! numpy bitmaps.

Full category files are about 100MB each. Only the NPY header and a handful of
row windows are fetched with HTTP Range, then the raw responses are discarded.
Nothing under training/data is meant to be committed.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from categories import CATEGORIES, Category

ROOT = Path(__file__).resolve().parent
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
USER_AGENT = "doodle-recognizer-training"


@dataclass(frozen=True)
class NpyInfo:
    offset: int
    count: int
    row_bytes: int


def fetch(url: str, headers: dict[str, str], timeout: float = 60, attempts: int = 4) -> bytes:
    last_error: Exception | None = None
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            last_error = error
            time.sleep(0.4 * (2**attempt))
    raise RuntimeError(f"failed to fetch {url}: {last_error}")


def parse_npy_header(prefix: bytes) -> NpyInfo:
    if len(prefix) < 12 or prefix[:6] != b"\x93NUMPY":
        raise ValueError("response is not an NPY file")
    major = prefix[6]
    if major == 1:
        header_len = struct.unpack_from("<H", prefix, 8)[0]
        header_start = 10
    elif major == 2:
        header_len = struct.unpack_from("<I", prefix, 8)[0]
        header_start = 12
    else:
        raise ValueError(f"unsupported npy version {major}")
    data_offset = header_start + header_len
    if len(prefix) < data_offset:
        raise ValueError("header is longer than the fetched prefix")
    header = prefix[header_start:data_offset].decode("latin1").strip()
    meta = ast.literal_eval(header)
    if meta.get("fortran_order"):
        raise ValueError("fortran-order npy is not supported")
    if meta.get("descr") not in {"|u1", "<u1", "u1"}:
        raise ValueError(f"unexpected dtype {meta.get('descr')}")
    shape = tuple(int(part) for part in meta["shape"])
    if len(shape) == 2 and shape[1] == 784:
        count = shape[0]
        row_bytes = 784
    elif len(shape) == 3 and shape[1:] == (28, 28):
        count = shape[0]
        row_bytes = 784
    else:
        raise ValueError(f"unexpected shape {shape}")
    return NpyInfo(offset=data_offset, count=count, row_bytes=row_bytes)


def category_url(category: Category) -> str:
    from urllib.parse import quote

    return BASE_URL + quote(category.en) + ".npy"


def plan_windows(count: int, take: int, window: int = 100) -> list[tuple[int, int]]:
    """Spread `take` rows across the file so the subset is not one time slice."""
    take = min(count, max(take, 0))
    if take <= 0:
        return []
    if take == count:
        return [(0, count)]
    window = max(1, min(window, take))
    n_windows = min(math.ceil(take / window), max(1, count // window), take)
    base = take // n_windows
    extra = take % n_windows
    sizes = [base + (1 if index < extra else 0) for index in range(n_windows)]
    sizes = [size for size in sizes if size > 0]
    free = count - sum(sizes)
    gap_count = len(sizes) + 1
    gap_base, gap_extra = divmod(free, gap_count)
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for index, size in enumerate(sizes):
        cursor += gap_base + (1 if index < gap_extra else 0)
        ranges.append((cursor, size))
        cursor += size
    covered = sum(size for _, size in ranges)
    if covered != take or cursor > count:
        raise RuntimeError(f"bad windows for count={count} take={take}: {ranges[:3]}...")
    return ranges


def split_counts(n: int) -> tuple[int, int, int]:
    if n >= 2800:
        return 2000, 400, 400
    n_test = max(1, int(round(n * 0.15)))
    n_val = max(1, int(round(n * 0.15)))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise RuntimeError(f"not enough drawings ({n}) to split")
    return n_train, n_val, n_test


def read_rows(url: str, info: NpyInfo, start: int, count: int) -> np.ndarray:
    byte_start = info.offset + start * info.row_bytes
    byte_end = byte_start + count * info.row_bytes - 1
    blob = fetch(url, {"Range": f"bytes={byte_start}-{byte_end}"})
    expected = count * info.row_bytes
    if len(blob) != expected:
        raise RuntimeError(
            f"range for rows {start}:{start + count} returned {len(blob)} bytes, expected {expected}"
        )
    return np.frombuffer(blob, dtype=np.uint8).reshape(count, 28, 28).copy()


def download_category(index: int, category: Category, per_class: int) -> tuple[int, np.ndarray]:
    url = category_url(category)
    info = parse_npy_header(fetch(url, {"Range": "bytes=0-4095"}))
    parts = [read_rows(url, info, start, count) for start, count in plan_windows(info.count, per_class)]
    if not parts:
        raise RuntimeError(f"no rows for {category.en}")
    images = np.concatenate(parts, axis=0)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise RuntimeError(f"bad array for {category.en}: {images.shape}")
    # Quick, Draw! bitmaps are mostly background (0) with bright ink.
    if float(images.mean()) > 127:
        raise RuntimeError(f"{category.en} looks inverted (mean {images.mean():.1f})")
    print(
        f"[{index + 1:02d}/{len(CATEGORIES)}] {category.en}: kept {len(images)} of {info.count}",
        flush=True,
    )
    return index, images


def build_dataset(per_class: int, workers: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    downloaded: list[np.ndarray | None] = [None] * len(CATEGORIES)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(download_category, index, category, per_class)
            for index, category in enumerate(CATEGORIES)
        ]
        for future in as_completed(futures):
            index, images = future.result()
            downloaded[index] = images

    image_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    split_parts: list[np.ndarray] = []
    for index, images in enumerate(downloaded):
        if images is None:
            raise RuntimeError(f"missing download for class {index}")
        rng = np.random.default_rng(seed + index)
        images = images[rng.permutation(len(images))]
        n_train, n_val, n_test = split_counts(len(images))
        use = n_train + n_val + n_test
        images = images[:use]
        image_parts.append(images)
        label_parts.append(np.full(use, index, dtype=np.int16))
        split_parts.append(
            np.concatenate(
                [
                    np.zeros(n_train, dtype=np.uint8),
                    np.ones(n_val, dtype=np.uint8),
                    np.full(n_test, 2, dtype=np.uint8),
                ]
            )
        )
    return (
        np.concatenate(image_parts, axis=0),
        np.concatenate(label_parts, axis=0),
        np.concatenate(split_parts, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a Quick, Draw! subset.")
    parser.add_argument("--per-class", type=int, default=2800)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "quickdraw.npz")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        print(f"already exists: {args.out}")
        return

    images, labels, split = build_dataset(args.per_class, args.workers, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=images, labels=labels, split=split)
    manifest = {
        "seed": args.seed,
        "per_class_requested": args.per_class,
        "classes": [category.en for category in CATEGORIES],
        "images": int(len(images)),
        "train": int((split == 0).sum()),
        "val": int((split == 1).sum()),
        "test": int((split == 2).sum()),
        "ink": "high",
        "source": BASE_URL,
        "license": "CC BY 4.0",
    }
    (args.out.parent / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"saved {args.out} images={len(images)} train={manifest['train']} val={manifest['val']} test={manifest['test']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
