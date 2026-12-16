"""Install Lab 2 data without unpacking source code from the OBS bundle."""

import argparse
from pathlib import Path
import re
import shutil
import tempfile
import zipfile
import zlib


LAB = Path(__file__).resolve().parent
PAIRS = 693
WEIGHTS = "mindyolo-master/examples/finetune_car_detection/"
CHECKPOINTS = {
    WEIGHTS + "yolov8-n_500e_mAP372-0e737186-910v2.ckpt",
    WEIGHTS + "yolov8-n_500e_mAP372-cc07f5bd.ckpt",
}


def data_members(archive):
    """Accept only flat image/annotation pairs and the two course checkpoints."""
    members = {}
    images, labels = set(), set()
    for entry in archive.infolist():
        name = entry.filename.removeprefix("lab2/")
        image = re.fullmatch(r"bdd_ud/img/([A-Za-z0-9_-]+)\.jpg", name)
        label = re.fullmatch(r"bdd_ud/xml/([A-Za-z0-9_-]+)\.xml", name)
        if image:
            images.add(image[1])
        elif label:
            labels.add(label[1])
        elif name not in CHECKPOINTS:
            continue
        if name in members or entry.file_size == 0:
            raise ValueError(f"Duplicate or empty data file: {name}")
        members[name] = entry

    if len(images) != PAIRS or images != labels:
        raise ValueError(f"Expected {PAIRS} matching JPG/XML pairs. Check the Lab 2 download.")
    if not CHECKPOINTS.issubset(members):
        raise ValueError("The Lab 2 pretrained checkpoints are missing.")
    return members


def matches(path, entry):
    if path.stat().st_size != entry.file_size:
        return False
    crc = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
    return crc == entry.CRC


def install(archive, members, staging):
    # Check existing files first. Stage new files until every ZIP read passes CRC.
    pending = []
    for name, entry in members.items():
        target = LAB / name
        if target.resolve() != target:
            raise ValueError(f"Refusing to write through a symbolic link: {target}")
        if target.exists():
            if not matches(target, entry):
                raise ValueError(f"Local file differs from the archive: {target}. Move it aside and retry.")
            continue
        temp = staging / name
        temp.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entry) as src, temp.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        pending.append(name)

    for name in pending:
        target = LAB / name
        target.parent.mkdir(parents=True, exist_ok=True)
        (staging / name).rename(target)
    print(f"Ready: {PAIRS} images, {PAIRS} XML annotations and {len(CHECKPOINTS)} checkpoints.")
    print(f"Installed {len(pending)} files. Reused {len(members) - len(pending)} matching files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=LAB / "LAB2.zip",
                        help="Original or data-only ZIP (default: LAB2.zip next to this script)")
    parser.add_argument("--data-zip", type=Path, metavar="FILE",
                        help="Also create a reusable ZIP containing only the selected data and weights")
    args = parser.parse_args()

    try:
        if args.data_zip and args.data_zip.exists():
            raise ValueError(f"Output already exists: {args.data_zip}. Choose a new filename.")
        print(f"Checking {args.archive.name} ...", flush=True)
        with zipfile.ZipFile(args.archive) as archive:
            members = data_members(archive)
            with tempfile.TemporaryDirectory(dir=LAB, prefix=".lab2-") as tmp:
                install(archive, members, Path(tmp))
        if args.data_zip:
            print(f"Writing {args.data_zip} ...", flush=True)
            with tempfile.TemporaryDirectory(dir=args.data_zip.parent) as tmp:
                output = Path(tmp) / "data.zip"
                with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                    for name in sorted(members):
                        bundle.write(LAB / name, "lab2/" + name)
                output.rename(args.data_zip)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Data setup failed: {exc}\n")


if __name__ == "__main__":
    main()
