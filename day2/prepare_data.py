"""Check or prepare the data for the current Day 2 lab on ModelArts."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, BadZipFile


FACES = "https://download.mindspore.cn/dataset/Faces/faces.zip"
MODEL = "DeepSeek-R1-Distill-Qwen-1.5B"
BASE = f"https://modelscope.cn/api/v1/models/deepseek-ai/{MODEL}/repo?Revision=master&FilePath="
# SHA-256 digests of the six files used in the course, from ModelScope.
FILES = {
    "config.json": "37bd455e9679d2959536270fed49d25cc7c290a64f6e52abb97c71345a9cee41",
    "configuration.json": "f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9",
    "generation_config.json": "72cbec1015da9ed03ad025483005cbf6481403abf947adfd54e504d1a66a2126",
    "tokenizer.json": "88145e3c3249adc2546ede277e9819d6e405e19072456e4b521cbc724bd60773",
    "tokenizer_config.json": "8ac8c85fb242563c2260baec0909debd69d718af6a0b3d90e6cab62b4d341cd5",
    "model.safetensors": "58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945",
}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            value.update(block)
    return value.hexdigest()


def fetch(url, path, expected):
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"{path} fails SHA-256 verification. Move it aside and try again.")
        print(f"  CHECK     {path.name}    SHA-256 verified")
        return
    import requests
    from tqdm import tqdm

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    start = part.stat().st_size if part.is_file() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    # Use the image's HTTPS settings and certificate bundle, without disabling TLS.
    with requests.get(url, stream=True, headers=headers, timeout=(15, 90)) as response:
        response.raise_for_status()
        if response.status_code != 206:
            start = 0
        length = int(response.headers.get("Content-Length", 0))
        with part.open("ab" if start else "wb") as out, tqdm(
            desc=path.name, total=start + length if length else None,
            initial=start, unit="B", unit_scale=True, unit_divisor=1024
        ) as progress:
            for block in response.iter_content(2**20):
                out.write(block)
                progress.update(len(block))
    if digest(part) != expected:
        part.unlink()
        raise ValueError(f"SHA-256 mismatch for {path.name}. Verify the source and retry.")
    part.rename(path)
    print(f"  CHECK     {path.name}    SHA-256 verified")


def faces():
    root = Path("faces")
    folder = root / "faces"
    if not folder.exists():
        archive = root / "faces.zip"
        fetch(FACES, archive, "e6dc53f8a02872577a6e3ae3ab7b9b6d993df2ca06c25003005db2248b79e777")
        print("  DATA      Extracting the avatar images ...", flush=True)
        with ZipFile(archive) as source, tempfile.TemporaryDirectory(dir=root) as tmp:
            source.extractall(tmp)
            (Path(tmp) / "faces").rename(folder)
    count = sum(p.stat().st_size > 0 for p in folder.glob("*.jpg"))
    if count != 70171:
        raise ValueError(f"Found {count:,} images. Move the incomplete faces/faces folder aside and retry.")
    print(f"  READY     {count:,} avatar images in {folder}/")


def translations():
    for split in ("train/train", "valid/val", "test/test2016"):
        paths = [Path("Multi30K") / f"{split}.{lang}" for lang in ("de", "en")]
        de, en = [p.read_text(encoding="utf-8").splitlines() for p in paths]
        if not de or len(de) != len(en) or any(bool(a.strip()) != bool(b.strip()) for a, b in zip(de, en)):
            raise ValueError(f"Check the paired German and English files for {split}.")
        print(f"  DATA      {split:16} {sum(bool(s.strip()) for s in de):>6,} sentence pairs")
    print("  READY     Multi30K    German to English")


def dialogue():
    with ZipFile("dataset.zip") as archive:
        for name in ("huanhuan.json", "peftmodel_0/adapter_config.json",
                     "peftmodel_0/adapter_model.ckpt", "peftmodel_0/adapter_model.safetensors"):
            path = Path(name)
            path.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                copy = Path(tmp) / path.name
                with archive.open("dataset/" + name) as src, copy.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if not path.exists():
                    copy.rename(path)
                elif digest(path) != digest(copy):
                    raise ValueError(f"{path} differs from dataset.zip. Move it aside to restore the course data.")
    examples = json.loads(Path("huanhuan.json").read_text(encoding="utf-8"))
    if not examples or not all({"instruction", "input", "output"} <= row.keys() for row in examples):
        raise ValueError("Check the dialogue dataset fields.")
    print(f"  DATA      {len(examples):,} dialogues and the initial LoRA adapter", flush=True)
    for name, expected in FILES.items():
        fetch(BASE + name, Path("model") / MODEL / name, expected)
    print(f"  READY     {MODEL} and tokenizer")


if __name__ == "__main__":
    lab = Path.cwd().name
    actions = {"lab4": faces, "lab5": translations, "lab6": dialogue}
    if lab not in actions or Path.cwd().parent != Path(__file__).resolve().parent:
        raise SystemExit("Open day2/lab4, day2/lab5 or day2/lab6 before running this command.")
    try:
        actions[lab]()
    except (OSError, BadZipFile, KeyError, ValueError) as error:
        raise SystemExit(f"Data setup failed. {error}") from error
