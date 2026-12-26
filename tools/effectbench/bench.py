#!/usr/bin/env python3
"""Compare two builds of the effect DLLs: speed and exact output.

    bench.py --old DIR [--blood DIR] [--new DIR] [--only 86,40] [--rounds N] [--json FILE]
    bench.py --old DIR --new DIR --verify
    bench.py --old DIR --new DIR --fuzz 500 [--seed N]

Calls every `onmk_<effect>_process` in process, like the YMM4 plug-ins do
(BGRA8 premultiplied, all CPU threads), on docs/images/original.jpg at
1920x1080. Old and new run alternately. `--verify` instead compares the
output bytes of both builds on several images, sizes and both pixel formats.
`--fuzz` does so on random small pictures (alpha, signed zeros, inf, NaN),
row paddings and mixtures of the patterns. NaNs count as equal whatever
their payload.
Linux only (`cargo build --release` there gives .so files).
"""
import argparse
import ctypes
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import cases

os.environ.setdefault("ONMK_NO_GPU", "1")
ROOT = Path(__file__).resolve().parents[2]
PAST = 23


class Lib:
    def __init__(self, directory, effect):
        lib = ctypes.CDLL(str(Path(directory).resolve() / f"lib{effect}_ffi.so"))
        self.count = getattr(lib, f"onmk_{effect}_param_count")
        self.count.restype = ctypes.c_size_t
        self.window = effect == "stepprint"
        self.fn = getattr(lib, f"onmk_{effect}_process" + ("_window" if self.window else ""))
        self.fn.restype = ctypes.c_int32
        if self.window:
            self.single = getattr(lib, f"onmk_{effect}_process")
            self.single.restype = ctypes.c_int32

    def run(self, frames, out, params, fmt=0, case="", w=None):
        """`case` is the pattern's name. Of the effect with a window, "In place"
        calls the single-frame entry with one buffer for input and output (the
        host's way without a cached base frame), "Missing past" leaves out every
        second past frame."""
        img = frames[0]
        h, across = img.shape[:2]
        stride = across * img.shape[2] * img.itemsize
        w = w or across
        p = (ctypes.c_double * len(params))(*params)
        size = ctypes.c_size_t(len(params))
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        head = [ptr(img), stride]
        fn = self.fn
        if self.window and case.startswith("In place"):
            np.copyto(out, img)
            fn, head = self.single, [ptr(out), stride]
        elif self.window:
            past = (ctypes.c_void_p * PAST)(*[frames[1 + i % (len(frames) - 1)].ctypes.data for i in range(PAST)])
            if case.startswith("Missing past"):
                past[1::2] = [None] * len(past[1::2])
            strides = (ctypes.c_int32 * PAST)(*[stride] * PAST)
            head += [past, strides]
        t = time.perf_counter()
        code = fn(*head, ptr(out), stride, w, h, fmt, p, size)
        t = time.perf_counter() - t
        if code != 0:
            raise RuntimeError(f"error {code}")
        return t * 1000


def photo():
    img = np.asarray(Image.open(ROOT / "docs/images/original.jpg").convert("RGBA"))
    assert img.shape == (cases.H, cases.W, 4)
    return np.ascontiguousarray(img[:, :, [2, 1, 0, 3]])


def frames_of(img):
    """The image and three shifted copies (for the temporal effect)."""
    return [img] + [np.ascontiguousarray(np.roll(img, (3 * i, 7 * i), (0, 1))) for i in (1, 2, 3)]


def with_alpha(img):
    """Premultiplied with an alpha ramp that has 0 and 255 areas."""
    h, w = img.shape[:2]
    a = np.clip(np.add.outer(np.arange(h) * 2, np.arange(w)) - 40, 0, 255).astype(np.uint16)
    out = (img.astype(np.uint16) * a[:, :, None] // 255).astype(np.uint8)
    out[:, :, 3] = a
    return np.ascontiguousarray(out)


def verify_inputs():
    img = photo()
    small = np.ascontiguousarray(img[300:300 + 211, 700:700 + 317])
    yield "photo 1920x1080 bgra8", img, 0, False
    yield "crop 317x211 alpha", with_alpha(small), 0, True
    yield "crop 7x5", np.ascontiguousarray(img[500:505, 900:907]), 0, True
    yield "single bgra8", img[:1, :1].copy(), 0, True
    special = np.resize(np.array([0, -0., np.inf, -np.inf, np.nan, 1, -1], np.float32), (5, 7, 4))
    yield "single float", special[:1, :1].copy(), 1, True
    yield "crop 7x5 float special", special, 1, True
    rgba = small[:, :, [2, 1, 0, 3]].astype(np.float32) / 255
    rgba[:, :, :3] = rgba[:, :, :3] * 2.5 - 0.3
    yield "crop 317x211 float HDR", np.ascontiguousarray(rgba), 1, True


def center_params(track, params, w, h):
    """Slots whose default is the frame centre."""
    p = list(params)
    for slot in {"36_coolblur": (1, 2), "65_repeat": (5, 6), "67_attractor": (5, 6)}.get(track, ()):
        p[slot] = p[slot] * (w / cases.W if slot % 2 == (1 if track != "36_coolblur" else 1) else h / cases.H)
    return p


def pick(args):
    for track, (effect, defaults, _) in cases.EFFECTS.items():
        if args.only and not any(track.startswith(o + "_") for o in args.only.split(",")):
            continue
        yield track, effect, len(defaults)


def verify(args):
    bad = total = 0
    for track, effect, _ in pick(args):
        old, new = Lib(args.old, effect), Lib(args.new, effect)
        worst = []
        for label, img, fmt, small in verify_inputs():
            if args.small and not small:
                continue
            frames = frames_of(img)
            for name, params in cases.cases(track):
                if args.case and not re.search(args.case, name):
                    continue
                p = center_params(track, params, img.shape[1], img.shape[0])
                a, b = np.zeros_like(img), np.zeros_like(img)
                old.run(frames, a, p, fmt, name)
                new.run(frames, b, p, fmt, name)
                total += 1
                if a.tobytes() != b.tobytes():
                    diff = np.count_nonzero(a.view(np.uint8) != b.view(np.uint8))
                    worst.append(f"  {label}: {name}: {diff} bytes")
        bad += len(worst)
        print(f"{track}: {'identical' if not worst else 'DIFFERENT'}", flush=True)
        print("\n".join(worst[:20]), end="\n" if worst else "")
    print(f"{total} comparisons, {bad} different")
    return 1 if bad else 0


def fuzz_picture(rng, w, h, fmt):
    kind = rng.integers(5)
    a = rng.random((h, w, 1)) if kind != 1 else np.ones((h, w, 1))
    if kind == 2:
        a = np.round(a)
    if kind == 3:
        a = np.repeat(np.repeat(a[::8, ::8], 8, 0), 8, 1)[:h, :w]
    blocks = np.repeat(np.repeat(rng.random((h // 6 + 1, w // 6 + 1, 3)), 6, 0), 6, 1)[:h, :w]
    rgb = np.where(rng.random((h, w, 1)) < rng.random(), blocks, rng.random((h, w, 3)))
    if fmt == 0:
        img = np.concatenate([rgb * a, a], 2) * 255
        img = np.round(img).astype(np.uint8)
        # Colours above alpha are not premultiplied, but hosts can send them.
        return rng.integers(0, 256, img.shape, np.uint8) if kind == 4 else img
    img = np.concatenate([(rgb * 1.6 - 0.2) * a, a], 2).astype(np.float32)
    if rng.random() < 0.6:
        odd = np.array([0.0, -0.0, 1.0, -1.0, 1e-7, 1e-40, 3e4, 1e20, np.inf, -np.inf, np.nan], np.float32)
        odd = odd[: rng.choice([2, 7, 11])]
        where = rng.random(img.shape) < rng.choice([0.002, 0.05, 0.5])
        img[where] = rng.choice(odd, int(where.sum()))
    return img


def fuzz(args):
    bad = total = 0
    for track, effect, _ in pick(args):
        old, new = Lib(args.old, effect), Lib(args.new, effect)
        rng = np.random.default_rng([args.seed, int(track[:2])])
        patterns = [(n, p) for n, p in cases.cases(track)]
        base = patterns[0][1]
        found = []
        for i in range(args.fuzz):
            w, h = (int(x) for x in rng.integers(1, rng.choice([4, 20, 90]), 2))
            fmt, pad = int(rng.integers(2)), int(rng.integers(3))
            img = fuzz_picture(rng, w + pad, h, fmt)
            params = list(base)
            for k in rng.integers(len(patterns), size=rng.integers(4)):
                params = [q if q != d else p for p, q, d in zip(params, patterns[k][1], base)]
            params = center_params(track, params, w, h)
            frames = frames_of(np.ascontiguousarray(img))
            a = np.full_like(img, 7)
            b = a.copy()
            codes = []
            for lib, out in ((old, a), (new, b)):
                try:
                    lib.run(frames, out, params, fmt, w=w)
                    codes.append("")
                except RuntimeError as e:
                    codes.append(str(e))
            total += 1
            if codes[0] != codes[1]:
                found.append(f"  #{i} {w}x{h}+{pad} fmt {fmt} {params}: old {codes[0] or 'ok'}, new {codes[1] or 'ok'}")
                continue
            if a.tobytes() != b.tobytes():
                differs = a.view(np.uint8) != b.view(np.uint8)
                if fmt:
                    differs = (a.view(np.uint32) != b.view(np.uint32)) & ~(np.isnan(a) & np.isnan(b))
                if differs.any():
                    finite = bool(np.isfinite(img).all())
                    found.append(f"  #{i} {w}x{h}+{pad} fmt {fmt} finite {finite} {params}: {int(differs.sum())} values")
        bad += len(found)
        print(f"{track}: {'identical' if not found else f'DIFFERENT in {len(found)}'}", flush=True)
        print("\n".join(found[:8]), end="\n" if found else "", flush=True)
    print(f"{total} random comparisons, {bad} different")
    return 1 if bad else 0


def timed(libs, args, run):
    """Runs the builds in turn; run(lib) gives the ms of one call."""
    times = {k: [] for k in libs}
    spent = 0
    while True:
        n = len(times["old"])
        if n >= args.rounds or (n >= args.min_rounds and spent > args.seconds * 1000):
            break
        order = list(libs)[n % len(libs):] + list(libs)[:n % len(libs)]
        for k in order:
            t = run(libs[k])
            times[k].append(t)
            spent += t
    # the first call also starts threads and faults memory in
    return {k: (v[1:] if len(v) > 2 else v) for k, v in times.items()}


def bench(args):
    img = photo()
    other = np.ascontiguousarray(img[300:348, 700:764])
    other_out = np.zeros_like(other)
    frames = frames_of(img)
    out = np.zeros_like(img)
    results = {}
    for track, effect, slots in pick(args):
        libs = {"old": Lib(args.old, effect)}
        for k, d in (("blood", args.blood), ("new", args.new)):
            if d:
                libs[k] = Lib(d, effect)
        assert libs["old"].count() == slots, (track, libs["old"].count(), slots)
        rows = []
        for name, params in cases.cases(track):
            if args.case and not re.search(args.case, name):
                continue
            use = timed(libs, args, lambda lib: lib.run(frames, out, params, case=name))
            row = {"case": name, **{k: statistics.median(v) for k, v in use.items()},
                   **{k + "_min": min(v) for k, v in use.items()}, "n": len(use["old"])}
            if track in cases.KEEPS:
                # Another small picture in between, not timed, so that nothing
                # kept from the call before fits.
                def first(lib):
                    lib.run([other], other_out, {**dict(enumerate(params)), **cases.KEEPS[track]}.values())
                    return lib.run(frames, out, params, case=name)

                use = timed(libs, args, first)
                row.update({k + "_first": statistics.median(v) for k, v in use.items()})
            rows.append(row)
            line = f"{track:24} {name:44} {row['old']:10.2f} ms"
            for k in list(libs)[1:]:
                line += f" {k} {row[k]:10.2f} ms  x{row['old'] / row[k]:.2f}"
                if k + "_first" in row:
                    line += f" (first {row[k + '_first']:.2f} ms  x{row['old_first'] / row[k + '_first']:.2f})"
            print(line, flush=True)
        results[track] = rows
        if args.json:
            old = json.loads(Path(args.json).read_text()) if Path(args.json).exists() else {}
            Path(args.json).write_text(json.dumps({**old, track: rows}, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new")
    ap.add_argument("--blood", help="build with Blood kernels (build_blood.sh), timed as a third column")
    ap.add_argument("--only", help="track numbers, comma separated")
    ap.add_argument("--case", help="regular expression on the pattern name")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--min-rounds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=2.0, help="per pattern, after the minimum rounds")
    ap.add_argument("--json")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--small", action="store_true", help="verify on the small images only")
    ap.add_argument("--fuzz", type=int, help="compare on this many random pictures per effect")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sys.exit(verify(a) if a.verify else fuzz(a) if a.fuzz else bench(a))
