"""Per-class AP50-95 / recall on val for one run (used in REPORT sections 3 and 4).

    python scripts/per_class_ap.py runs/base_s0
    python scripts/per_class_ap.py runs/img800_s0 --device cpu
"""
import argparse
import tempfile
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", default=str(LAB / "data" / "construction-ppe" / "data.yaml"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(Path(a.run) / "weights" / "best.pt"))
    imgsz = int((model.ckpt.get("train_args") or {}).get("imgsz", 640))
    with tempfile.TemporaryDirectory() as tmp:
        m = model.val(data=a.data, split="val", imgsz=imgsz, device=a.device, plots=False, verbose=False,
                      project=tmp, name="v", workers=0)
    print(f"{'class':12s} {'AP50-95':>8s} {'recall':>7s}")
    for i, c in enumerate(m.box.ap_class_index):
        print(f"{m.names[int(c)]:12s} {m.box.maps[int(c)]:8.3f} {m.box.r[i]:7.3f}")
    print(f"{'all':12s} {m.box.map:8.3f} {m.box.mr:7.3f}")


if __name__ == "__main__":
    main()
