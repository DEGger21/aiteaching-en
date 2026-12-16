"""Prepare the six-class classroom demo after running extract_data.py.

Run from day1/lab2. The original images and annotations stay under bdd_ud/.
The demo writes its own labels, split lists and training configuration to pcb_demo/.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import tempfile
import xml.etree.ElementTree as ET

NAMES = ["missing_hole", "open_circuit", "short", "spur", "spurious_copper", "mouse_bite"]


def read_annotation(path):
    root = ET.parse(path).getroot()
    w, h = (int(root.findtext("size/" + k)) for k in ("width", "height"))
    boxes = []
    for obj in root.findall("object"):
        cls = NAMES.index(obj.findtext("name"))
        x1, y1, x2, y2 = (int(float(obj.findtext("bndbox/" + k)))
                          for k in ("xmin", "ymin", "xmax", "ymax"))
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"Check the box coordinates in {path}")
        boxes.append((cls, x1, y1, x2 - x1, y2 - y1))
    return w, h, boxes


def write_split(out, dest, data, name, files):
    folder = out / "images" / name
    labels = out / "labels" / name
    folder.mkdir(parents=True)
    labels.mkdir(parents=True)
    coco = {"info": {"description": "Day 1 PCB lab"}, "licenses": [],
            "images": [], "annotations": [],
            "categories": [dict(id=i, name=s) for i, s in enumerate(NAMES)]}
    locations = []
    manifest = []
    counts = Counter()
    for i, path in enumerate(sorted(files), 1):
        src = data / "img" / (path.stem + ".jpg")
        if not src.is_file():
            raise FileNotFoundError(src)
        w, h, boxes = read_annotation(path)
        filename = f"{i:06d}.jpg"
        (folder / filename).symlink_to(src)
        locations.append(str(dest / "images" / name / filename))
        manifest.append(filename + "\t" + src.name)
        coco["images"].append(dict(file_name=filename, id=i, width=w, height=h))
        with (labels / f"{i:06d}.txt").open("w", encoding="utf-8") as stream:
            for cls, x, y, bw, bh in boxes:
                counts[cls] += 1
                xc, yc = (x + bw / 2) / w, (y + bh / 2) / h
                stream.write(f"{cls} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}\n")
                coco["annotations"].append(dict(id=len(coco["annotations"]) + 1,
                    image_id=i, category_id=cls, bbox=[x, y, bw, bh],
                    area=bw * bh, iscrowd=0))
    (out / f"{name}.txt").write_text("\n".join(locations) + "\n", encoding="utf-8")
    (out / f"{name}_source.tsv").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    (out / "annotations" / f"instances_{name}2017.json").write_text(
        json.dumps(coco), encoding="utf-8")
    print(f"{name:5}  {len(files):3} images  {sum(counts.values()):4} boxes")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="Lab 2 folder")
    args = parser.parse_args()
    root = args.root.resolve()
    data, project = root / "bdd_ud", root / "mindyolo-master"
    dest = root / "pcb_demo"
    base = project / "configs" / "yolov8" / "yolov8n.yaml"
    for path in (base, project / "train.py", project / "test.py",
                 project / "examples/finetune_car_detection/yolov8-n_500e_mAP372-0e737186-910v2.ckpt"):
        if not path.is_file():
            raise SystemExit(f"Missing file: {path}. Check the extracted package and --root.")
    files = sorted((data / "xml").glob("*.xml"))
    if len(files) != 693:
        raise SystemExit(f"Expected 693 XML files, found {len(files)}. Check the course archive.")
    if dest.exists() or dest.is_symlink():
        raise SystemExit(f"{dest} already exists. Reuse its demo.yaml or choose a fresh extraction.")
    random.Random(0).shuffle(files)
    # 80/10/10 rounded as in the lab. Sorting before shuffling makes the split reproducible.
    splits = {"train": files[:554], "val": files[554:623], "test": files[623:]}
    config = {"__BASE__": [str(base)], "epochs": 2, "log_interval": 5,
              "optimizer": {"warmup_epochs": 1, "min_warmup_step": 0},
              "data": {"nc": 6, "names": NAMES, "train_transforms": {"stage_epochs": [1, 1]},
                       **{k + "_set": str(dest / (k + ".txt")) for k in splits}}}
    with tempfile.TemporaryDirectory(dir=root, prefix=".pcb-") as tmp:
        out = Path(tmp) / "pcb_demo"
        (out / "annotations").mkdir(parents=True)
        counts = Counter()
        for name, group in splits.items():
            counts.update(write_split(out, dest, data, name, group))
        if set(counts) != set(range(6)) or sum(counts.values()) != 2953:
            raise SystemExit(f"Unexpected annotation totals: {counts}. Inspect the source XML files.")
        # JSON syntax is valid YAML and keeps this preprocessing step dependency-free.
        (out / "demo.yaml").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        out.rename(dest)
    for i, label in enumerate(NAMES):
        print(f"{i}  {label:17} {counts[i]:4} boxes")
    print("Ready: 693 images, 2953 boxes, 6 classes")
    print(f"Next: cd {project}")
    print("python ../../console.py train.py --config ../pcb_demo/demo.yaml")


if __name__ == "__main__":
    main()
