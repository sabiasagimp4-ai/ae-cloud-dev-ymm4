#!/usr/bin/env python3
"""Writes `cases.txt` and `photo.bgra` for gpubench into a folder.

    pack.py FOLDER
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/effectbench"))
import cases  # noqa: E402

# The effects with a GPU mode.
GPU = "04 05 07 12 13 15 16 17 19 27 28 31 32 33 34 36 48 49 82".split()


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for track, (effect, _, _) in cases.EFFECTS.items():
        if track[:2] in GPU:
            for name, params in cases.cases(track):
                lines.append(f"{track}\t{effect}\t{name}\t{' '.join(repr(float(v)) for v in params)}\n")
    (out / "cases.txt").write_text("".join(lines), encoding="utf-8", newline="\n")
    from PIL import Image

    img = Image.open(ROOT / "docs/images/original.jpg").convert("RGBA")
    assert img.size == (cases.W, cases.H)
    r, g, b, a = img.split()
    (out / "photo.bgra").write_bytes(Image.merge("RGBA", (b, g, r, a)).tobytes())
    print(f"{len(lines)} patterns")


if __name__ == "__main__":
    main()
