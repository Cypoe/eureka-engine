#!/usr/bin/env python3
# tok_oracle.py — full tok_dec chain in numpy: .rvq codes -> wav.
# Ground truth check vs qwen-codec.exe output (freeman.wav), with a
# switchable conv convention: "A" pairs weight tap k with lag k*dil
# (what dac_gguf.bend implements today), "B" is ggml correlation
# (tap k pairs lag (K-1-k)*dil). Whichever matches freeman.wav wins.
import os, struct, sys
import numpy as np
from gguf_list import infos, rstr, rkv
from dac_extract import read_tensor

GGUF = r"C:\Users\fabi0\.agents\voice-models\tts-qwentts\qwen-tokenizer-12hz-Q8_0.gguf"
RVQ = r"C:\Users\fabi0\repos\lolaplex-sandbox\qwentts.cpp\examples\freeman.rvq"
WAV = r"C:\Windows\TEMP\freeman.wav"

CONV_MODE = sys.argv[1] if len(sys.argv) > 1 else "B"


def rvq_read(path, K=16, bits=11):
    data = open(path, "rb").read()
    acc = 0
    nb = 0
    out = []
    pos = 0
    n_codes = len(data) * 8 // bits
    for _ in range(n_codes):
        while nb < bits and pos < len(data):
            acc |= data[pos] << nb
            nb += 8
            pos += 1
        out.append(acc & ((1 << bits) - 1))
        acc >>= bits
        nb -= bits
    T = len(out) // K
    return np.array(out, np.int64).reshape(K, T)  # [K,T] row-major


def wav_read(path):
    d = open(path, "rb").read()
    i = d.find(b"data")
    n = struct.unpack("<I", d[i + 4:i + 8])[0]
    return np.frombuffer(d[i + 8:i + 8 + n], "<f4")


def load_all(gguf):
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
    got = {}
    for name, dims, typ, off in ts:
        if name.startswith("tok_dec."):
            got[name] = read_tensor(f, base, dims, typ, off).reshape(dims[::-1])
    return got


def erf(x):
    # Abramowitz-Stegun 7.1.26, |err| <= 1.5e-7
    t = 1.0 / (1.0 + 0.3275911 * np.abs(x))
    y = 1.0 - (t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
        t * (-1.453152027 + t * 1.061405429))))) * np.exp(-x * x)
    return np.sign(x) * y


def gelu(x):
    return x * 0.5 * (1.0 + erf(x / np.sqrt(2.0)))


def silu(x):
    return x / (1.0 + np.exp(-x))


def rmsnorm(x, w, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps) * w


def layernorm(x, w, b, eps=1e-6):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def cconv(x, w, b, dil=1, mode="A"):
    # x (T,ic) w (oc,ic,K) -> (T,oc); causal, left pad (K-1)*dil
    if w.ndim == 2:
        w = w[None, :, :]
    T, ic = x.shape
    oc, _, K = w.shape
    y = np.zeros((T, oc), np.float64)
    for k in range(K):
        lag = k * dil if mode == "A" else (K - 1 - k) * dil
        src = np.arange(T) - lag
        m = src >= 0
        y[m] += x[src[m]] @ w[:, :, k].T
    return (y + b).astype(np.float64)


def dwconv(x, w, b, mode="B"):
    # x (T,C) w (C,K) depthwise causal, left pad K-1
    T, C = x.shape
    K = w.shape[1]
    y = np.zeros((T, C), np.float64)
    for k in range(K):
        lag = k if mode == "A" else K - 1 - k
        src = np.arange(T) - lag
        m = src >= 0
        y[m] += x[src[m]] * w[:, k][None, :]
    return y + b


def tconv(x, w, b, s):
    # x (T,ic) w (ic,oc,K): scatter x[t] to y[t*s+k]
    T, ic = x.shape
    _, oc, K = w.shape
    y = np.zeros((T * s, oc), np.float64)
    for t in range(T):
        for k in range(K):
            u = t * s + k
            if u < T * s:
                y[u] += x[t] @ w[:, :, k]
    return y + b


def snake(x, a, ib):
    return x + np.sin(a * x) ** 2 * ib


def rope_neox(x, pos, theta=10000.0):
    # x (T, n_heads, hd) -> rotate pairs (i, i+hd/2) per head
    T, nh, hd = x.shape
    half = hd // 2
    out = np.empty_like(x)
    for i in range(half):
        th = theta ** (-2.0 * i / hd)
        for t in range(T):
            c, s = np.cos(pos[t] * th), np.sin(pos[t] * th)
            a = x[t, :, i]
            b = x[t, :, i + half]
            out[t, :, i] = a * c - b * s
            out[t, :, i + half] = a * s + b * c
    return out


def tfm(got, x, n_layers=8, nh=16, hd=64, window=72, eps=1e-5):
    # x (T,1024) -> (T,1024)
    h = x @ got["tok_dec.pre_tfm.input_proj.weight"].T \
        + got["tok_dec.pre_tfm.input_proj.bias"]          # (T,512)
    pos = np.arange(x.shape[0], dtype=np.float64)
    for l in range(n_layers):
        p = f"tok_dec.pre_tfm.blk.{l}."
        ln1 = rmsnorm(h, got[p + "attn_norm.weight"], eps)
        q = ln1 @ got[p + "attn_q.weight"].T
        k = ln1 @ got[p + "attn_k.weight"].T
        v = ln1 @ got[p + "attn_v.weight"].T
        T = h.shape[0]
        q = rope_neox(q.reshape(T, nh, hd), pos)
        k = rope_neox(k.reshape(T, nh, hd), pos)
        v = v.reshape(T, nh, hd)
        sc = np.zeros((T, nh, hd), np.float64)
        for qi in range(T):
            kmax = min(qi, T - 1)
            kmin = max(0, qi - window + 1)
            s = (k[kmin:kmax + 1] * q[qi][None]).sum(-1) / np.sqrt(hd)  # (Kw,nh)
            s -= s.max(0)
            e = np.exp(s)
            p_ = e / e.sum(0)
            sc[qi] = (p_[..., None] * v[kmin:kmax + 1]).sum(0)
        o = sc.reshape(T, nh * hd) @ got[p + "attn_output.weight"].T
        h = h + o * got[p + "attn_scale"][None, :]

        ln2 = rmsnorm(h, got[p + "ffn_norm.weight"], eps)
        gate = ln2 @ got[p + "ffn_gate.weight"].T
        up = ln2 @ got[p + "ffn_up.weight"].T
        gu = silu(gate) * up
        mlp = gu @ got[p + "ffn_down.weight"].T
        h = h + mlp * got[p + "ffn_scale"][None, :]
    h = rmsnorm(h, got["tok_dec.pre_tfm.norm.weight"], eps)
    return h @ got["tok_dec.pre_tfm.output_proj.weight"].T \
        + got["tok_dec.pre_tfm.output_proj.bias"]


def dac(got, x, mode):
    # x (T,1024) -> (T*480,) waveform. port of dac_gguf.py's oracle.
    def res_f(x, bi, r, dil):
        d = f"tok_dec.dec.{bi + 1}"
        co = {0: 768, 1: 384, 2: 192, 3: 96}[bi]
        y = snake(x, np.exp(got[f"{d}.res.{r}.act1.alpha"]),
                  1.0 / (np.exp(got[f"{d}.res.{r}.act1.beta"]) + 1e-9))
        y = cconv(y, got[f"{d}.res.{r}.conv1.weight"],
                  got[f"{d}.res.{r}.conv1.bias"], dil, mode)
        y = snake(y, np.exp(got[f"{d}.res.{r}.act2.alpha"]),
                  1.0 / (np.exp(got[f"{d}.res.{r}.act2.beta"]) + 1e-9))
        y = cconv(y, got[f"{d}.res.{r}.conv2.weight"],
                  got[f"{d}.res.{r}.conv2.bias"], 1, mode)
        return x[:, :co] + y

    x = cconv(x, got["tok_dec.dec.0.conv.weight"],
              got["tok_dec.dec.0.conv.bias"], 1, mode)
    for i, s in enumerate([8, 5, 4, 3]):
        d = f"tok_dec.dec.{i + 1}"
        x = snake(x, np.exp(got[f"{d}.snake.alpha"]),
                  1.0 / (np.exp(got[f"{d}.snake.beta"]) + 1e-9))
        x = tconv(x, got[f"{d}.conv_t.weight"], got[f"{d}.conv_t.bias"], s)
        for r, dil in enumerate([1, 3, 9]):
            x = res_f(x, i, r, dil)
    x = snake(x, np.exp(got["tok_dec.dec.5.snake.alpha"]),
              1.0 / (np.exp(got["tok_dec.dec.5.snake.beta"]) + 1e-9))
    x = cconv(x, got["tok_dec.dec.6.conv.weight"],
              got["tok_dec.dec.6.conv.bias"], 1, mode)
    return x[:, 0]


def load_dump(path):
    # debug_dump writes ggml shape (ne[0..nd]) with ne0 fastest in memory:
    # linear index = i0 + i1*ne0 + ... i.e. column-major. Reorder to
    # numpy row-major with the LAST ggml dim fastest.
    d = open(path, "rb").read()
    nd = struct.unpack("<i", d[:4])[0]
    shape = struct.unpack(f"<{nd}i", d[4:4 + 4 * nd])
    a = np.frombuffer(d[4 + 4 * nd:], "<f4").reshape(shape[::-1])
    return np.ascontiguousarray(a.transpose(range(nd)[::-1]))


def cmp(name, mine, ref):
    if mine.shape != ref.shape:
        print(f"{name:12s} SHAPE mine{mine.shape} ref{ref.shape}")
        return
    d = np.abs(mine - ref)
    c = np.corrcoef(mine.ravel(), ref.ravel())[0, 1] if ref.std() > 0 else 0
    print(f"{name:12s} max|d| {d.max():.3e} mean {d.mean():.3e} corr {c:.6f}")


def main():
    print("conv convention:", CONV_MODE)
    got = load_all(GGUF)
    for k in list(got):
        got[k] = np.asarray(got[k], np.float64)
    codes = rvq_read(RVQ)                        # (16,T)
    T = codes.shape[1]

    # --- RVQ decode
    sem = got["tok_dec.vq_first.0.codebook"][codes[0]]       # (T,256)
    h = sem @ got["tok_dec.vq_first.output_proj.weight"][:, :, 0].T
    aco = np.zeros((T, 256), np.float64)
    for k in range(15):
        aco += got[f"tok_dec.vq_rest.{k}.codebook"][codes[k + 1]]
    h = h + aco @ got["tok_dec.vq_rest.output_proj.weight"][:, :, 0].T
    # h: (T,512)

    qd = os.environ.get("QDUMP", r"C:\Windows\TEMP\qdump")
    if os.path.exists(os.path.join(qd, "st-quant.bin")):
        cmp("st-quant", h.T, load_dump(os.path.join(qd, "st-quant.bin")))

    h = cconv(h, got["tok_dec.pre_conv.weight"],
              got["tok_dec.pre_conv.bias"], 1, CONV_MODE)   # (T,1024)
    if os.path.exists(os.path.join(qd, "st-preconv.bin")):
        cmp("st-preconv", h, load_dump(os.path.join(qd, "st-preconv.bin")))

    h = tfm(got, h)                                         # (T,1024)
    if os.path.exists(os.path.join(qd, "st-tfm.bin")):
        cmp("st-tfm", h.T, load_dump(os.path.join(qd, "st-tfm.bin")))

    for i in range(2):
        d = f"tok_dec.upsample.{i}."
        h = tconv(h, got[d + "conv.weight"], got[d + "conv.bias"], 2)
        r = h
        h = dwconv(h, got[d + "dwconv.weight"].squeeze(),
                   got[d + "dwconv.bias"], CONV_MODE)
        h = layernorm(h, got[d + "norm.weight"], got[d + "norm.bias"], 1e-6)
        h = h @ got[d + "pwconv1.weight"].T + got[d + "pwconv1.bias"]
        h = gelu(h)
        h = h @ got[d + "pwconv2.weight"].T + got[d + "pwconv2.bias"]
        h = h * got[d + "gamma"][None, :] + r
    if os.path.exists(os.path.join(qd, "st-up.bin")):
        cmp("st-up", h, load_dump(os.path.join(qd, "st-up.bin")))

    y = np.clip(dac(got, h, CONV_MODE), -1.0, 1.0)

    ref = wav_read(WAV)
    n = min(len(y), len(ref))
    d = np.abs(y[:n] - ref[:n])
    print(f"samples {len(y)} vs ref {len(ref)}; max|d| {d.max():.3e} "
          f"mean {d.mean():.3e} corr {np.corrcoef(y[:n], ref[:n])[0,1]:.6f}")


if __name__ == "__main__":
    main()
