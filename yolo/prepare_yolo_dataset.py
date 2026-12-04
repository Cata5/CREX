import os
import random
import re
import shutil
from pathlib import Path

from PIL import Image

SRC_ROOT = Path("datasets/yolo")
OUT_ROOT = Path("yolo/yolo_formatted")
VAL_RATIO = 0.1
SEED = 42

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
BOX_4_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")
BOX_TO_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*to\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", re.IGNORECASE)

CATEGORY_TO_CLASS = {
    "arithmetic‐selection": (0, "arithmetic_selection"),
    "brightness discrimination": (1, "brightness_discrimination"),
    "color discrimination": (2, "color_discrimination"),
    "geometric‐shape recognition": (3, "geometric_shape"),
    "hollow‐pattern recognition": (4, "hollow_pattern"),
    "inverted‐letter selection": (5, "inverted_letter"),
    "rotated‐letter selection": (6, "rotated_letter"),
    "sequential‐letter ordering": (7, "sequential_letter"),
    "vowel selection": (8, "vowel_selection"),
}


def parse_boxes(text: str) -> list[tuple[int, int, int, int]]:
    boxes = []
    for line in text.splitlines():
        m_to = BOX_TO_RE.search(line)
        if m_to:
            boxes.append(tuple(int(v) for v in m_to.groups()))
            continue
        for m_4 in BOX_4_RE.finditer(line):
            boxes.append(tuple(int(v) for v in m_4.groups()))
    return boxes


def collect_samples(category_dir: Path) -> list[tuple[Path, Path]]:
    samples = []
    entries = list(os.scandir(category_dir))
    if any(e.is_dir() for e in entries):
        for entry in entries:
            if not entry.is_dir():
                continue
            sub = Path(entry.path)
            imgs = [p for p in sub.iterdir() if p.suffix.lower() in IMAGE_EXTS]
            txts = [p for p in sub.iterdir() if p.suffix.lower() == ".txt"]
            if len(imgs) == 1 and len(txts) == 1:
                samples.append((imgs[0], txts[0]))
            elif imgs and txts:
                txt_by_stem = {t.stem: t for t in txts}
                for img in imgs:
                    samples.append((img, txt_by_stem.get(img.stem) or txts[0]))
    else:
        by_stem: dict[str, dict[str, Path]] = {}
        for entry in entries:
            if not entry.is_file():
                continue
            p = Path(entry.path)
            suf = p.suffix.lower()
            if suf in IMAGE_EXTS:
                by_stem.setdefault(p.stem, {})["img"] = p
            elif suf == ".txt":
                by_stem.setdefault(p.stem, {})["txt"] = p
        for pair in by_stem.values():
            if "img" in pair and "txt" in pair:
                samples.append((pair["img"], pair["txt"]))
    return samples


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    rng = random.Random(SEED)
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    for split in ("train", "val"):
        (OUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_ok = 0
    for cat_dir in sorted(p for p in SRC_ROOT.iterdir() if p.is_dir()):
        if cat_dir.name not in CATEGORY_TO_CLASS:
            continue

        class_id, class_name = CATEGORY_TO_CLASS[cat_dir.name]
        samples = collect_samples(cat_dir)
        rng.shuffle(samples)

        n_val = max(1, int(len(samples) * VAL_RATIO)) if samples else 0
        val_set = set(range(n_val))
        ok_count = 0

        for idx, (img_path, txt_path) in enumerate(samples):
            boxes = parse_boxes(txt_path.read_text(encoding="utf-8", errors="replace"))
            if not boxes:
                continue
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
            except Exception:
                continue
            if w <= 0 or h <= 0:
                continue

            yolo_lines = []
            for x1, y1, x2, y2 in boxes:
                x1_c = max(0.0, min(float(x1), float(w)))
                y1_c = max(0.0, min(float(y1), float(h)))
                x2_c = max(0.0, min(float(x2), float(w)))
                y2_c = max(0.0, min(float(y2), float(h)))
                bw = x2_c - x1_c
                bh = y2_c - y1_c
                if bw <= 1.0 or bh <= 1.0:
                    continue
                cx = (x1_c + x2_c) / (2.0 * w)
                cy = (y1_c + y2_c) / (2.0 * h)
                yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")

            if not yolo_lines:
                continue

            split = "val" if idx in val_set else "train"
            out_stem = f"{class_name}_{idx:06d}"
            link_or_copy(img_path, OUT_ROOT / "images" / split / f"{out_stem}{img_path.suffix.lower()}")
            (OUT_ROOT / "labels" / split / f"{out_stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
            ok_count += 1

        total_ok += ok_count
        print(f"[{class_name}] {ok_count}")

    names_block = "\n".join(
        f"  {cid}: {cname}"
        for cid, cname in sorted(CATEGORY_TO_CLASS.values(), key=lambda x: x[0])
    )
    (OUT_ROOT / "data.yaml").write_text(
        f"path: {OUT_ROOT.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )
    print(f"Done: {total_ok} samples -> {OUT_ROOT / 'data.yaml'}")


if __name__ == "__main__":
    main()
