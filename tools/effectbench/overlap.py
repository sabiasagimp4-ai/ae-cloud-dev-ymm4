"""Compare padded, overlapping BGRA8 output with an out-of-place reference."""

import argparse
import ctypes
from pathlib import Path

import numpy as np

import bench
import cases


def compare(track, old, new):
    rng = np.random.default_rng(2026)
    total = 0
    sizes = [(1, 1), (2, 3), (7, 5), (8, 3), (9, 258), (17, 40), (31, 257),
             (511, 255), (512, 256), (513, 257), (521, 513), (1025, 769), (79, 1025)]
    for w, h in sizes:
        stride = 4 * w + 11
        size = stride * (h - 1) + 4 * w
        src = rng.integers(0, 256, size, dtype=np.uint8)
        src[3::17] = 0
        for key, params in cases.cases(track):
            p = (ctypes.c_double * len(params))(*params)

            def run(lib, data, out):
                status = lib.fn(ctypes.c_void_p(data.ctypes.data), stride,
                                ctypes.c_void_p(out.ctypes.data), stride,
                                w, h, 0, p, ctypes.c_size_t(len(p)))
                if status:
                    raise RuntimeError((track, w, h, key, status))

            expected = src.copy()
            run(old, src, expected)
            for offset in (0, 3):
                storage = np.zeros(size + offset, np.uint8)
                storage[:size] = src
                out = storage[offset:]
                before = out.copy()
                run(new, storage, out)
                for y in range(h):
                    start = y * stride
                    pixels = slice(start, start + 4 * w)
                    padding = slice(start + 4 * w, start + stride)
                    if (not np.array_equal(out[pixels], expected[pixels])
                            or not np.array_equal(out[padding], before[padding])):
                        raise AssertionError((track, w, h, key, y, offset))
                total += 1
    print(track, total, "overlap and padding checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--only", required=True, choices=["86", "49", "48", "15", "75"])
    args = parser.parse_args()
    track = next(k for k in cases.EFFECTS if k.startswith(args.only + "_"))
    effect = cases.EFFECTS[track][0]
    compare(track, bench.Lib(args.old, effect), bench.Lib(args.new, effect))
