"""Dataset handling: stream Places365 images for the chosen classes, then build
dataset/manifest.csv with columns (path, label, cls, split).

Splits are by image, stratified per class, and deterministic given cfg['seed'].
manifest_hash() fingerprints the manifest so main.py can verify that the trained
models and the evaluation data come from the same split (no leakage).
"""

import hashlib

import numpy as np
import pandas as pd

from .config import ROOT, slug

IMG_DIR = ROOT / "dataset" / "images"
MANIFEST = ROOT / "dataset" / "manifest.csv"


def _count(cls):
    return len(list((IMG_DIR / slug(cls)).glob("*.jpg")))


def download(cfg):
    """Fetch images_per_class images of each chosen class from the HF Places365 parquet shards.

    The dataset is sorted by label (~9 classes per shard), so instead of streaming everything we
    read each shard's label column, then only the row groups that contain our classes.
    """
    import pyarrow.parquet as pq
    from datasets import load_dataset_builder
    from huggingface_hub import HfFileSystem

    classes, n = cfg["classes"], cfg["images_per_class"]
    counts = {c: _count(c) for c in classes}
    if all(v >= n for v in counts.values()):
        print("dataset already downloaded")
        return
    repo = cfg["hf_dataset"]
    names = load_dataset_builder(repo).info.features["label"].names
    missing = [c for c in classes if c not in names]
    if missing:
        raise ValueError(f"classes not in dataset: {missing}")
    fs = HfFileSystem()
    shards = sorted(
        p.split(f"datasets/{repo}/")[1] for p in fs.glob(f"datasets/{repo}/data/train-*.parquet")
    )
    per_shard = max(1, round(len(names) / len(shards)))
    labels_cache = {}

    def labels(si):
        if si not in labels_cache:
            with fs.open(f"datasets/{repo}/{shards[si]}") as f:
                labels_cache[si] = (
                    pq.ParquetFile(f).read(columns=["label"]).column("label").to_numpy()
                )
        return labels_cache[si]

    for c in classes:
        if counts[c] >= n:
            continue
        (IMG_DIR / slug(c)).mkdir(parents=True, exist_ok=True)
        skip = counts[c]
        L = names.index(c)
        guess = L // per_shard
        for si in range(guess - 2, guess + 3):  # estimate drifts for high labels; classes can straddle shards
            if not 0 <= si < len(shards) or counts[c] >= n:
                continue
            rows = np.where(labels(si) == L)[0][:n]
            if len(rows) == 0:
                continue
            with fs.open(f"datasets/{repo}/{shards[si]}") as f:
                pf = pq.ParquetFile(f)
                offs = np.cumsum(
                    [0] + [pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)]
                )
                groups = sorted({int(np.searchsorted(offs, r, side="right") - 1) for r in rows})
                tbl = pf.read_row_groups(groups, columns=["image", "label"])
            for ex in tbl.to_pylist():
                if ex["label"] != L or counts[c] >= n:
                    continue
                if skip:
                    skip -= 1
                    continue
                with open(IMG_DIR / slug(c) / f"{counts[c]:04d}.jpg", "wb") as out:
                    out.write(ex["image"]["bytes"])
                counts[c] += 1
        print(f"{c}: {counts[c]}/{n}", flush=True)
    incomplete = {c: count for c, count in counts.items() if count < n}
    if incomplete:
        raise RuntimeError(f"download incomplete (expected {n} per class): {incomplete}")
    print("done:", counts)


def build_manifest(cfg):
    """Create (and write) the image-level stratified train/val/test manifest."""
    rng = np.random.RandomState(cfg["seed"])
    fr = cfg["split"]
    rows = []
    for ci, c in enumerate(cfg["classes"]):
        files = sorted((IMG_DIR / slug(c)).glob("*.jpg"))[: cfg["images_per_class"]]
        if len(files) != cfg["images_per_class"]:
            raise FileNotFoundError(
                f"expected {cfg['images_per_class']} images for {c!r}, found {len(files)}; "
                "run `python -m src.data` first"
            )
        order = rng.permutation(len(files))
        n_tr = int(round(fr["train"] * len(files)))
        n_va = int(round(fr["val"] * len(files)))
        for rank, i in enumerate(order):
            split = "train" if rank < n_tr else "val" if rank < n_tr + n_va else "test"
            rows.append(dict(path=str(files[i].relative_to(ROOT)), label=ci, cls=c, split=split))
    df = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    MANIFEST.parent.mkdir(exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    return df


def load_manifest(cfg):
    """Load the manifest, building it if absent."""
    if not MANIFEST.exists():
        return build_manifest(cfg)
    return pd.read_csv(MANIFEST)


def manifest_hash(df):
    return hashlib.sha1(df.to_csv(index=False).encode()).hexdigest()[:12]


if __name__ == "__main__":
    from .config import load_config

    cfg = load_config()
    download(cfg)
    df = build_manifest(cfg)
    print(df.groupby(["cls", "split"]).size().unstack())
