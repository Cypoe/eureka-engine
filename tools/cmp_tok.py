# cmp_tok.py — compare a bend emit_vec u32-bits dump against freeman.wav.
#   py -3 tools/cmp_tok.py <got.txt> <ref.wav> [n]
import struct, sys
import numpy as np


def wav_read(path):
    d = open(path, "rb").read()
    i = d.index(b"data")
    return np.frombuffer(d[i + 8:i + 8 + struct.unpack("<I", d[i + 4:i + 8])[0]], "<i2").astype(np.float64) / 32768.0


def main():
    got = np.array([struct.unpack("<f", struct.pack("<I", int(l)))[0]
                    for l in open(sys.argv[1]) if l.strip()])
    ref = wav_read(sys.argv[2])
    n = min(len(got), len(ref))
    if len(sys.argv) > 3:
        n = min(n, int(sys.argv[3]))
    g, r = got[:n], ref[:n]
    d = g - r
    corr = float(np.corrcoef(g, r)[0, 1])
    print(f"got {len(got)} ref {len(ref)} cmp {n}")
    print(f"corr {corr:.6f}  max|d| {np.abs(d).max():.3e}  rms {np.sqrt((d*d).mean()):.3e}")


if __name__ == "__main__":
    main()
