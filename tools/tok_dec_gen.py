# tok_dec_gen.py — emits kernels/tok_dec_test.bend (GGUF-direct tok_dec
# driver) + a codes.bin fixture unpacked from a .rvq file.
#
#   python tools/tok_dec_gen.py <tok.gguf> <rvq> [outdir]
#
# Offsets are absolute byte offsets into the GGUF (same convention as
# dac_gguf.py). Verified against examples/freeman.rvq + freeman.wav.
import os, struct, sys
import numpy as np
from gguf_list import infos, rstr, rkv
from dac_extract import read_tensor


def depth(n):
    d = 0
    while (1 << d) < n:
        d += 1
    return d


STRIDES = [8, 5, 4, 3]


def rvq_read(path, K=16, bits=11):
    data = open(path, "rb").read()
    acc = nb = pos = 0
    out = []
    for _ in range(len(data) * 8 // bits):
        while nb < bits and pos < len(data):
            acc |= data[pos] << nb
            nb += 8
            pos += 1
        out.append(acc & ((1 << bits) - 1))
        acc >>= bits
        nb -= bits
    T = len(out) // K
    return np.array(out, np.uint32).reshape(K, T)  # [K,T] row-major


def main():
    gguf = sys.argv[1]
    rvq = sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else "C:/Windows/TEMP/decg"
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
    size = os.path.getsize(gguf)

    offs = {}
    typs = {}
    for name, dims, typ, off in ts:
        offs[name] = base + off
        typs[name] = (typ, dims)

    codes = rvq_read(rvq)                       # (16,T)
    K, T = codes.shape
    dT = depth(T)
    cpath = os.path.join(out, "codes.bin")
    codes.tofile(cpath)                         # [g*T + t] u32le

    P = "tok_dec."
    # --- front-chain offsets
    cb0 = offs[P + "vq_first.0.codebook"]
    cbs = [offs[f"{P}vq_rest.{k}.codebook"] for k in range(15)]
    p0 = offs[P + "vq_first.output_proj.weight"]
    p1 = offs[P + "vq_rest.output_proj.weight"]
    pre_w = offs[P + "pre_conv.weight"]
    pre_b = offs[P + "pre_conv.bias"]
    ipw = offs[P + "pre_tfm.input_proj.weight"]
    ipb = offs[P + "pre_tfm.input_proj.bias"]

    def bl(i):
        p = f"{P}pre_tfm.blk.{i}."
        return tuple(offs[p + n] for n in (
            "attn_norm.weight", "attn_q.weight", "attn_k.weight",
            "attn_v.weight", "attn_output.weight", "attn_scale",
            "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
            "ffn_down.weight", "ffn_scale"))
    blks = [bl(i) for i in range(8)]
    nw0 = offs[P + "pre_tfm.norm.weight"]
    opw = offs[P + "pre_tfm.output_proj.weight"]
    opb = offs[P + "pre_tfm.output_proj.bias"]

    def up(i):
        p = f"{P}upsample.{i}."
        return tuple(offs[p + n] for n in (
            "conv.weight", "conv.bias", "dwconv.weight", "dwconv.bias",
            "norm.weight", "norm.bias", "pwconv1.weight", "pwconv1.bias",
            "pwconv2.weight", "pwconv2.bias", "gamma"))
    ups = [up(i) for i in range(2)]

    # --- DAC offsets (identical to dac_gguf.py)
    want = {P + "dec.0.conv.weight", P + "dec.0.conv.bias",
            P + "dec.5.snake.alpha", P + "dec.5.snake.beta",
            P + "dec.6.conv.weight", P + "dec.6.conv.bias"}
    for i in range(1, 5):
        want |= {f"{P}dec.{i}.snake.alpha", f"{P}dec.{i}.snake.beta",
                 f"{P}dec.{i}.conv_t.weight", f"{P}dec.{i}.conv_t.bias"}
        for r in range(3):
            for s in ("act1.alpha", "act1.beta", "act2.alpha",
                      "act2.beta", "conv1.weight", "conv1.bias",
                      "conv2.weight", "conv2.bias"):
                want.add(f"{P}dec.{i}.res.{r}.{s}")
    got = {}
    for name, dims, typ, off in ts:
        if name in want:
            got[name] = read_tensor(f, base, dims, typ,
                                    off).reshape(dims[::-1])

    pw = got[P + "dec.0.conv.weight"]
    C0, C1 = pw.shape[1], pw.shape[0]
    chs = []
    for i in range(1, 5):
        w = got[f"{P}dec.{i}.conv_t.weight"]
        chs.append((w.shape[0], w.shape[1]))

    def cv(name):
        w = got[name + ".weight"]
        if name.endswith("conv_t"):
            ic, oc = w.shape[0], w.shape[1]
        else:
            if w.ndim == 2:
                w = w[None, :, :]
            oc, ic = w.shape[0], w.shape[1]
        return (offs[name + ".weight"], offs[name + ".bias"], ic, oc)

    def snd(name):
        return (offs[name + ".alpha"], offs[name + ".beta"])

    dpre = cv(P + "dec.0.conv")
    dpost = snd(P + "dec.5.snake")
    dtail = cv(P + "dec.6.conv")
    dblocks = []
    for i in range(1, 5):
        d = f"{P}dec.{i}"
        rus = [(snd(f"{d}.res.{r}.act1"), cv(f"{d}.res.{r}.conv1"),
                snd(f"{d}.res.{r}.act2"), cv(f"{d}.res.{r}.conv2"))
               for r in range(3)]
        dblocks.append((snd(f"{d}.snake"), cv(f"{d}.conv_t"),
                        rus[0], rus[1], rus[2]))

    def tup(t):
        return "(" + ", ".join(str(v) for v in t) + ")"

    def blk_lit(b):
        s, t, r0, r1, r2 = b
        return (f"({tup(s)}, {tup(t)}, {tup(r0)}, {tup(r1)}, "
                f"{tup(r2)})")

    def clist(xs):
        out = "Nil{}"
        for v in reversed(xs):
            out = f"Con{{{v}, {out}}}"
        return out

    ds = [depth(s) for s in STRIDES]
    dcs = [depth(c) for c in [C1] + [co for _, co in chs]]
    nout = 1 << (dT + 2 + sum(ds))

    # --- offsets blob (u32le, layout documented in tok_gguf.bend's dec.tok.gg)
    flat = [cb0] + cbs + [p0, p1, pre_w, pre_b, ipw, ipb]
    flat += [v for b in blks for v in b]
    flat += [nw0, opw, opb]
    flat += [v for u in ups for v in u]
    flat += list(dpre)
    for b in dblocks:
        s_, t_, *rus = b
        flat += list(s_) + list(t_)
        for ru in rus:
            flat += [v for q in ru for v in q]
    flat += list(dpost) + list(dtail)
    assert len(flat) == 313, len(flat)
    opath = os.path.join(out, "tokoffs.bin")
    np.array(flat, "<u4").tofile(opath)

    # sanity: expected dtypes
    print("codebook typ", typs[P + "vq_first.0.codebook"],
          "proj", typs[P + "vq_first.output_proj.weight"])
    print("pre_conv", typs[P + "pre_conv.weight"])
    print("input_proj", typs[P + "pre_tfm.input_proj.weight"])
    print("attn_scale", typs[P + "pre_tfm.blk.0.attn_scale"])
    print("tc", typs[P + "upsample.0.conv.weight"],
          "dw", typs[P + "upsample.0.dwconv.weight"],
          "pw1", typs[P + "upsample.0.pwconv1.weight"])
    print(f"T={T} dT={dT} codes {K}x{T} -> {cpath}; offs {len(flat)*4}B -> {opath}")

    kdir = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
    drv = os.path.join(kdir, "tok_dec_test.bend")
    with open(drv, "w") as g:
        g.write(f"""# generated by tools/tok_dec_gen.py - GGUF-direct tok_dec driver
import Base
import ./io.bend as I
import ./dac_stream.bend as DS
import ./tok_gguf.bend as T

def run(+gguf: String, +cp: String, +op: String) -> IO(Unit):
  do IO<Unit>:
    bs : Bytes() <- DS.wbs.load(gguf, {size})
    codes : Bytes() <- DS.wbs.load(cp, {16 * T * 4})
    ofb : Bytes() <- DS.wbs.load(op, {len(flat) * 4})
    y : Array<F32> <- IO.pure(Array<F32>,
      T.dec.tok.gg({dT}n, {T}, codes, bs, ofb,
        {ds[0]}n, {ds[1]}n, {ds[2]}n, {ds[3]}n,
        {dcs[0]}n, {dcs[1]}n, {dcs[2]}n, {dcs[3]}n, {dcs[4]}n))
    I.io.emit_vec({nout}n, y)

def go(args: List<String>) -> IO(Unit):
  match args:
    case Con{{p, Con{{x, Con{{o, Nil{{}}}}}}}}:
      run(p, x, o)
    case _:
      IO.die(Unit, 2, "usage: tok_dec_test <gguf> <codes.bin> <tokoffs.bin>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    go(args)
""")
    print("wrote", drv)


if __name__ == "__main__":
    main()
