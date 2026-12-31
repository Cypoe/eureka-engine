#!/usr/bin/env python3
# Extract tok_dec.* tensors from the codec GGUF into per-op fixture .bin
# files laid out for dac_test.bend's ops (tree leaf order = flat index).
#
# Conventions (matching tools/dac_oracle.py):
#   conv w: source (K, IC, OC) -> emit (K, OC, IC)  tap-major
#   tconv w: source (IC, OC, K) -> emit (S, J, OC, IC) polyphase,
#            k_src = phase + j*S, J = K/S (K = 2*S in the decoder)
#   snake: emit a = exp(alpha), inv_b = 1/(exp(beta)+1e-9)
#
# Usage: dac_extract.py <codec.gguf> <outdir> [--names a,b,c]
import os, struct, sys
import numpy as np
from gguf_list import infos

GT_BLOCK = {0: 1, 1: 1, 8: 32, 30: 1}  # F32 F16 Q8_0 BF16 elems/block
GT_BYTES = {0: 4, 1: 2, 8: 34, 30: 2}


def read_tensor(f, base, dims, typ, off):
    f.seek(base + off)
    n = int(np.prod(dims))
    nb = n // GT_BLOCK[typ] * GT_BYTES[typ]
    raw = f.read(nb)
    if typ == 0:
        return np.frombuffer(raw, dtype="<f4").copy()
    if typ == 1:
        return np.frombuffer(raw, dtype="<f2").astype("<f4")
    if typ == 30:
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u.view("<f4")
    if typ == 8:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = blk[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
        q = blk[:, 2:].view(np.int8).astype(np.float32)
        return (q * d[:, None]).reshape(-1)
    raise ValueError(f"dtype {typ} unsupported")


def dump(path, a):
    a.astype("<f4").tofile(path)


def pad_to(a, sizes):
    out = np.zeros(sizes, np.float32)
    idx = tuple(slice(0, s) for s in a.shape)
    out[idx] = a
    return out


def pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def main():
    f, kv, ts = infos(sys.argv[1])
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    algn = kv.get("general.alignment", 32)
    # GGUF data section follows tensor infos, aligned
    f.seek(4)
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    from gguf_list import rstr, rkv
    for _ in range(nkv):
        rstr(f)
        t = struct.unpack("<I", f.read(4))[0]
        rkv(f, t)
    for _ in range(nt):
        rstr(f)
        nd = struct.unpack("<I", f.read(4))[0]
        f.read(8 * nd + 12)
    base = (f.tell() + algn - 1) // algn * algn

    if len(sys.argv) > 4 and sys.argv[3] == "--names":
        keep = set(sys.argv[4].split(","))
        ts = [t for t in ts if t[0] in keep]

    got = {}
    for name, dims, typ, off in ts:
        a = read_tensor(f, base, dims, typ, off).reshape(dims[::-1])
        got[name] = a
        print(f"{name:56s} {a.shape} [{a.min():.4g},{a.max():.4g}]")

    def put(nick, a):
        a.astype("<f4").tofile(os.path.join(out, nick + ".bin"))

    # snake transforms for every alpha present
    for name, a in list(got.items()):
        if name.endswith(".snake.alpha") or name.endswith(".act1.alpha") \
                or name.endswith(".act2.alpha"):
            beta = got[name[:-5] + "beta"]
            put(name[:-5] + "a", pad_to(np.exp(a), (pow2(len(a)),)))
            put(name[:-5] + "ib",
                pad_to(1.0 / (np.exp(beta) + 1e-9), (pow2(len(a)),)))
        elif name.endswith(".conv.weight"):
            # logical (OC,IC,K); 2-dim (IC,K) means OC=1
            # taps emitted REVERSED (index k = file tap K-1-k): the bend
            # convs pair tap index k with lag k*d, but the reference is
            # cross-correlation (tap k pairs lag (K-1-k)*d), so the pack
            # carries taps in correlation order.
            if a.ndim == 2:
                a = a[None, :, :]
            oc, ic, k = a.shape
            w = np.zeros((pow2(k), pow2(oc), pow2(ic)), np.float32)
            w[:k, :oc, :ic] = np.transpose(a, (2, 0, 1))[::-1]  # (K,OC,IC) rev
            put(name, w)
        elif name.endswith(".conv_t.weight"):
            ic, oc, k = a.shape  # (IC,OC,K) logical
            s = k // 2
            w = np.zeros((pow2(s), 2, pow2(oc), pow2(ic)), np.float32)
            for r in range(s):
                for j in range(2):
                    w[r, j, :oc, :ic] = np.transpose(
                        a[:, :, r + j * s], (1, 0))
            put(name, w)
        elif name.endswith((".bias",)):
            put(name, pad_to(a, (pow2(len(a)),)))


if __name__ == "__main__":
    main()
