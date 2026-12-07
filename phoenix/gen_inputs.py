#!/usr/bin/env python3
"""
STEP 7b -- create synthetic inputs for the Phoenix apps (the original Stanford dataset
download is no longer reliable).  Sizes are chosen so each run takes ~0.5-5 s.
  python3 phoenix/gen_inputs.py [--scale 1.0]
"""
import argparse
import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bmp(path, w, h, rnd):
    row = (w * 3 + 3) & ~3
    size = 54 + row * h
    with open(path, "wb") as f:
        f.write(b"BM" + struct.pack("<IHHI", size, 0, 0, 54))
        f.write(struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, row * h, 2835, 2835, 0, 0))
        line = bytes(rnd.getrandbits(8) for _ in range(row))
        for y in range(h):
            # rotate the line so rows differ without generating every byte in Python
            k = (y * 37) % row
            f.write(line[k:] + line[:k])


def words(rnd, n):
    alpha = "abcdefghijklmnopqrstuvwxyz"
    return ["".join(rnd.choice(alpha) for _ in range(rnd.randint(3, 10))) for _ in range(n)]


def text(path, nbytes, vocab, rnd):
    with open(path, "w") as f:
        written = 0
        while written < nbytes:
            chunk = " ".join(rnd.choice(vocab) for _ in range(20000)) + "\n"
            f.write(chunk)
            written += len(chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    out = os.path.join(ROOT, "phoenix", "inputs")
    os.makedirs(out, exist_ok=True)
    rnd = random.Random(42)
    s = a.scale

    print("histogram image ...")
    side = int(4000 * s ** 0.5)
    bmp(os.path.join(out, "image.bmp"), side, side, rnd)

    print("linear_regression points ...")
    n = int(200e6 * s)
    block = os.urandom(1 << 20)
    with open(os.path.join(out, "lr_points.bin"), "wb") as f:
        for _ in range(n >> 20):
            f.write(block)

    print("text for word_count / string_match ...")
    vocab = words(rnd, 20000)
    text(os.path.join(out, "words.txt"), int(100e6 * s), vocab, rnd)

    print("html pages for reverse_index ...")
    hdir = os.path.join(out, "html")
    os.makedirs(hdir, exist_ok=True)
    for i in range(int(2000 * s)):
        with open(os.path.join(hdir, "page%05d.html" % i), "w") as f:
            f.write("<html><body>\n")
            for _ in range(200):
                f.write('<p>%s</p> <a href="http://site%d.example/%s.html">link</a>\n'
                        % (" ".join(rnd.choice(vocab) for _ in range(8)),
                           rnd.randint(0, 5000), rnd.choice(vocab)))
            f.write("</body></html>\n")
    print("inputs written to", out)
    for fn in sorted(os.listdir(out)):
        p = os.path.join(out, fn)
        print("  %-16s %s" % (fn, "%d MB" % (os.path.getsize(p) >> 20) if os.path.isfile(p) else "dir"))


if __name__ == "__main__":
    main()
