#!/usr/bin/env python3
"""Ⅱ：自分の写真が無い人のための代わりのデータ（犬 3 種・Imagewoof の一部）を assets/woof3/ に作る．

  python setup/download_assets_c2.py

学習用 40 枚・評価用 20 枚 × 3 クラス（beagle・foxhound・golden）．ダウンロードは約 90MB．
"""
import random
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.c2data import SPLITS, SUBSTITUTE  # noqa: E402

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz"
CLASSES = {"beagle": "n02088364", "foxhound": "n02089973", "golden": "n02099601"}

if __name__ == "__main__":
    if SUBSTITUTE.exists():
        raise SystemExit(f"{SUBSTITUTE} はもうあります（作り直すときは消してから）")
    with tempfile.TemporaryDirectory() as tmp:
        tgz = Path(tmp) / "woof.tgz"
        print("ダウンロード中（約 90MB）…", flush=True)
        urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(tmp, filter="data")
        src = Path(tmp) / "imagewoof2-160"
        rng = random.Random(0)
        for name, wnid in CLASSES.items():
            for split, folder in [("train", "train"), ("eval", "val")]:
                files = sorted((src / folder / wnid).glob("*.JPEG"))
                rng.shuffle(files)
                out = SUBSTITUTE / split / name
                out.mkdir(parents=True, exist_ok=True)
                for f in files[:SPLITS[split][1]]:
                    shutil.copy(f, out / (f.stem + ".jpg"))
    print(f"→ {SUBSTITUTE} を作りました（3 クラス × 学習用 40・評価用 20）")
