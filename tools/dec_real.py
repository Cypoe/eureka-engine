#!/usr/bin/env python3
# Real-weight mini DAC decoder fixture: same pack layout/channel config as
# dec_gen.py (C0..C5 = 8,12,6,3,5,3) but tensors come from the real codec
# GGUF, channel-sliced. Emits dec_pack.bin + x.bin + ref.bin + stages.npz
# so the generated dac_dec_test / dac_dec_stages drivers run unchanged.
import os, struct, sys
import numpy as np
from gguf_list import infos, rstr, rkv
from dac_extract import read_tensor

C0, C1, C2, C3, C4, C5 = 8, 12, 6, 3, 5, 3
STRIDES = [8, 5, 4, 3]
K_PRE = K_RES = K_POST = 7
DILS = [1, 3, 9]
T0 = 1


def pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def depth(n):
    return pow2(n).bit_length() - 1


def tree_pad(a, dims):
    out = np.zeros(dims, np.float32)
    out[tuple(slice(0, s) for s in a.shape)] = a
    return out


def main():
    gguf = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "C:/Windows/TEMP/decr"
    os.makedirs(out, exist_ok=True)

    f, kv, ts = infos(gguf)
    algn = kv.get("general.alignment", 32)
    f.seek(4)
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    for _ in range(nkv):
        rstr(f)
        t = struct.unpack("<I", f.read(4))[0]
        rkv(f, t)
    for _ in range(nt):
        rstr(f)
        nd = struct.unpack("<I", f.read(4))[0]
        f.read(8 * nd + 12)
    base = (f.tell() + algn - 1) // algn * algn

    want = {"tok_dec.dec.0.conv.weight", "tok_dec.dec.0.conv.bias",
            "tok_dec.dec.5.snake.alpha", "tok_dec.dec.5.snake.beta",
            "tok_dec.dec.6.conv.weight", "tok_dec.dec.6.conv.bias"}
    for i in range(1, 5):
        want |= {f"tok_dec.dec.{i}.snake.alpha",
                 f"tok_dec.dec.{i}.snake.beta",
                 f"tok_dec.dec.{i}.conv_t.weight",
                 f"tok_dec.dec.{i}.conv_t.bias"}
        for r in range(3):
            for s in ("act1.alpha", "act1.beta", "act2.alpha", "act2.beta",
                      "conv1.weight", "conv1.bias", "conv2.weight",
                      "conv2.bias"):
                want.add(f"tok_dec.dec.{i}.res.{r}.{s}")

    got = {}
    for name, dims, typ, off in ts:
        if name in want:
            a = read_tensor(f, base, dims, typ, off).reshape(dims[::-1])
            got[name] = a

    blob = bytearray()
    offs = {}

    def put(name, a):
        offs[name] = len(blob)
        blob.extend(a.astype("<f4").tobytes())

    def conv_pack(name, oc_sl, ic_sl):
        # logical (OC,IC,K) -> tree (Kp,OCp,ICp), sliced channels
        a = got[name]
        if a.ndim == 2:
            a = a[None, :, :]
        oc, ic, k = a.shape
        w = np.transpose(a[oc_sl, ic_sl, :], (2, 0, 1))
        return tree_pad(w, (pow2(k), pow2(oc_sl.stop - oc_sl.start),
                            pow2(ic_sl.stop - ic_sl.start)))

    def tconv_pack(name, ic_sl, oc_sl):
        # logical (IC,OC,K) -> tree (Sp,J,OCp,ICp), k_src = r + j*s
        a = got[name]  # (IC,OC,K)
        s = a.shape[2] // 2
        oc, ic = oc_sl.stop, ic_sl.stop
        t = np.zeros((pow2(s), 2, pow2(oc), pow2(ic)), np.float32)
        for r in range(s):
            for j in range(2):
                t[r, j, :oc, :ic] = np.transpose(
                    a[ic_sl, oc_sl, r + j * s], (1, 0))
        return t

    def snake_pack(name, ch_sl):
        a = np.exp(got[name + ".alpha"][ch_sl])
        ib = 1.0 / (np.exp(got[name + ".beta"][ch_sl]) + 1e-9)
        n = ch_sl.stop - ch_sl.start
        return (tree_pad(a, (pow2(n),)), tree_pad(ib, (pow2(n),)))

    def bias_pack(name, ch_sl):
        return tree_pad(got[name][ch_sl],
                        (pow2(ch_sl.stop - ch_sl.start),))

    sl = lambda n: slice(0, n)
    chs = [(C1, C2), (C2, C3), (C3, C4), (C4, C5)]

    # conv_pre: 1024 -> 1536 k7, sliced to C0 -> C1
    wr = np.transpose(got["tok_dec.dec.0.conv.weight"][sl(C1), sl(C0), :],
                      (2, 0, 1))
    # conv taps are packed REVERSED (index k = file tap K-1-k): the bend
    # convs pair tap index k with lag k*d, but the reference decoder is
    # cross-correlation (tap k pairs lag (K-1-k)*d).
    put("pre_w", tree_pad(wr[::-1], (pow2(K_PRE), pow2(C1), pow2(C0))))
    pre_b = got["tok_dec.dec.0.conv.bias"][sl(C1)]
    put("pre_b", tree_pad(pre_b, (pow2(C1),)))

    blocks = []
    for i, ((ci, co), s) in enumerate(zip(chs, STRIDES)):
        d = i + 1
        sa, sib = snake_pack(f"tok_dec.dec.{d}.snake", sl(ci))
        put(f"b{i}_sa", sa); put(f"b{i}_sib", sib)
        btwr = got[f"tok_dec.dec.{d}.conv_t.weight"][sl(ci), sl(co), :]
        t = np.zeros((pow2(s), 2, pow2(co), pow2(ci)), np.float32)
        for r in range(s):
            for j in range(2):
                t[r, j, :co, :ci] = np.transpose(btwr[:, :, r + j * s], (1, 0))
        put(f"b{i}_tw", t)
        tb = got[f"tok_dec.dec.{d}.conv_t.bias"][sl(co)]
        put(f"b{i}_tb", tree_pad(tb, (pow2(co),)))
        rus = []
        for r, dil in enumerate(DILS):
            p = f"tok_dec.dec.{d}.res.{r}"
            a1, ib1 = snake_pack(p + ".act1", sl(co))
            put(f"b{i}r{r}_a1", a1); put(f"b{i}r{r}_ib1", ib1)
            c1r = got[p + ".conv1.weight"][:, sl(co), :][sl(co), :, :]
            c1w = np.transpose(c1r, (2, 0, 1))
            c1b = got[p + ".conv1.bias"][sl(co)]
            put(f"b{i}r{r}_c1w",
                tree_pad(c1w[::-1], (pow2(K_RES), pow2(co), pow2(co))))
            put(f"b{i}r{r}_c1b", tree_pad(c1b, (pow2(co),)))
            a2, ib2 = snake_pack(p + ".act2", sl(co))
            put(f"b{i}r{r}_a2", a2); put(f"b{i}r{r}_ib2", ib2)
            c2r = got[p + ".conv2.weight"][:, sl(co), :][sl(co), :, :]
            c2w = np.transpose(c2r, (2, 0, 1))
            c2b = got[p + ".conv2.bias"][sl(co)]
            put(f"b{i}r{r}_c2w",
                tree_pad(c2w[::-1], (pow2(1), pow2(co), pow2(co))))
            put(f"b{i}r{r}_c2b", tree_pad(c2b, (pow2(co),)))
            rus.append(((a1[:co], ib1[:co]), c1r, c1b,
                        (a2[:co], ib2[:co]), c2r, c2b, dil))
        blocks.append(((sa[:ci], sib[:ci]), btwr, tb, rus, s))

    pa, pib = snake_pack("tok_dec.dec.5.snake", sl(C5))
    put("post_a", pa); put("post_ib", pib)
    tailw = got["tok_dec.dec.6.conv.weight"]
    if tailw.ndim == 2:
        tailw = tailw[None, :, :]
    tailw = np.transpose(tailw[:, sl(C5), :], (2, 0, 1))  # (K,1,C5)
    put("tail_w", tree_pad(tailw[::-1], (pow2(K_POST), 1, pow2(C5))))
    tailb = got["tok_dec.dec.6.conv.bias"][:1]
    put("tail_b", tailb)

    open(f"{out}/dec_pack.bin", "wb").write(blob)
    import json; json.dump(offs, open(f"{out}/offs.json", "w"))

    rng = np.random.default_rng(11)
    x = rng.standard_normal((T0, C0)).astype(np.float32) * 0.5
    x.tofile(f"{out}/x.bin")

    # --- numpy reference on the sliced real weights
    def snake(x, a_ib):
        a, ib = a_ib
        y = np.zeros_like(x)
        y[:, : a.shape[0]] = (x[:, : a.shape[0]]
                              + np.sin(a * x[:, : a.shape[0]]) ** 2 * ib)
        return y

    def cconv(x, w, b, dil):
        # w is FILE-order (K,OC,IC); cross-correlation: tap kk pairs input
        # lag (K-1-kk)*dil.
        k, co, ci = w.shape
        y = np.zeros((x.shape[0], co), np.float32)
        for t in range(x.shape[0]):
            for kk in range(k):
                src = t - (k - 1 - kk) * dil
                if src >= 0:
                    y[t] += w[kk] @ x[src][:ci]
        return y + b

    def tconv(x, w, b, s):
        T = x.shape[0]
        y = np.zeros((T * s, w.shape[1]), np.float32)
        for t in range(T):
            for k in range(2 * s):
                if t * s + k < T * s:
                    y[t * s + k] += w[:, :, k].T @ x[t][:w.shape[0]]
        y[:, :w.shape[1]] += b[:w.shape[1]]
        return y

    def res_f(x, ru):
        a1, c1r, c1b, a2, c2r, c2b, dil = ru
        co = c1r.shape[0]
        cp = x.shape[1]
        c1w = np.transpose(c1r, (2, 0, 1))
        c2w = np.transpose(c2r, (2, 0, 1))
        y = cconv(snake(x, a1), c1w, c1b, dil)
        y = np.pad(y, ((0, 0), (0, cp - co)))
        y = cconv(snake(y, a2), c2w, c2b, 1)
        return x[:, :co] + y

    stages = {}
    y = cconv(np.pad(x, ((0, pow2(T0) - T0), (0, pow2(C0) - C0))),
              np.transpose(wr, (0, 1, 2)) if wr.shape[0] == K_PRE else wr,
              np.frombuffer(blob[offs["pre_b"]:offs["pre_b"] + 4 * pow2(C1)],
                            "<f4")[:C1], 1)
    y = np.pad(y, ((0, 0), (0, pow2(C1) - C1)))
    stages["pre"] = y.copy()
    for i, ((sa, btwr, btb, rus, s), (ci, co)) in enumerate(zip(blocks, chs)):
        y = snake(y[:, :ci], sa)
        y = np.pad(y, ((0, 0), (0, pow2(ci) - ci)))
        y = tconv(y, btwr, btb, s)
        stages[f"blk{i}_tc"] = y.copy()
        for j, ru in enumerate(rus):
            y = res_f(y, ru)
            stages[f"blk{i}_r{j}"] = y.copy()
        stages[f"blk{i}"] = y.copy()
    y = snake(y[:, :C5], (pa[:C5], pib[:C5]))
    y = np.pad(y, ((0, 0), (0, pow2(C5) - C5)))
    stages["snake_post"] = y.copy()
    y = cconv(y, tailw[:K_POST, :1, :C5], tailb[:1], 1)
    y.tofile(f"{out}/ref.bin")
    np.savez(f"{out}/stages.npz", **stages)
    print(f"real pack={len(blob)}B out={y.shape} -> {out}/ref.bin")


if __name__ == "__main__":
    main()
