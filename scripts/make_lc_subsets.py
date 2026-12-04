"""Learning-curve subsets: nested random subsets of the train split, same val.

    python scripts/make_lc_subsets.py            # -> data/ppe-lc150, data/ppe-lc300

Reads data/construction-ppe (made by tools/prepare_data.py --source construction-ppe). The subsets are nested
(150 is the first half of 300) because both take the first n images of one seeded shuffle.
"""
import random
import shutil
from pathlib import Path

import yaml

LAB = Path(__file__).resolve().parents[1]
SRC = LAB / "data" / "construction-ppe"


def main(sizes=(150, 300), seed=0):
    imgs = sorted((SRC / "images" / "train").iterdir())
    random.Random(seed).shuffle(imgs)
    names = yaml.safe_load(open(SRC / "data.yaml", encoding="utf-8"))["names"]
    for n in sizes:
        dst = LAB / "data" / f"ppe-lc{n}"
        if dst.exists():
            shutil.rmtree(dst)
        for split, files in (("train", imgs[:n]), ("val", sorted((SRC / "images" / "val").iterdir()))):
            (dst / "images" / split).mkdir(parents=True)
            (dst / "labels" / split).mkdir(parents=True)
            for f in files:
                shutil.copy2(f, dst / "images" / split / f.name)
                label = SRC / "labels" / split / (f.stem + ".txt")
                if label.exists():
                    shutil.copy2(label, dst / "labels" / split / label.name)
        cfg = {"path": str(dst), "train": "images/train", "val": "images/val", "names": names}
        yaml.safe_dump(cfg, open(dst / "data.yaml", "w", encoding="utf-8"), sort_keys=False)
        print(f"{dst}: train {n}, val {len(list((dst / 'images' / 'val').iterdir()))}")


if __name__ == "__main__":
    main()
