# tok_gguf.bend: the tokenizer's front chain over raw GGUF bytes —
# RVQ gather+proj -> pre_conv -> 8-block sliding-window transformer ->
# ConvNeXt upsample -> DG.dec.decode.gg -> waveform.
#
# Mirror of tools/tok_oracle.py (verified against qwen-codec.exe's decode of
# examples/freeman.rvq: corr 0.999856 over 412800 samples). Conventions:
#   direct convs  : cross-correlation (DG.conv.f16t rev=True)
#   transformer   : 8 x (RMSNorm -> attn(q8_0 q/k/v 512->1024, 16 heads of 64,
#                   NEOX rope theta 1e4, sliding window 72, out proj 1024->512,
#                   LayerScale) + (RMSNorm -> SwiGLU q8_0 512<->1024,
#                   LayerScale)); no qk-norm, no biases on projections.
#   upsample      : tconv s=2 k=2 (F16, non-overlapping) -> dwconv k7 causal
#                   (F16, correlation) -> LayerNorm eps 1e-6 -> pwconv1
#                   (q8_0 1024->4096) -> erf GELU -> pwconv2 (q8_0) -> gamma.
#
# Codes arrive as a Bytes blob of u32le, layout [g*T + t] (16 groups).

import Base
import ./ops.bend as K
import ./dac.bend as D
import ./dac_stream.bend as DS
import ./dac_gguf.bend as DG

# ---- raw-GGUF Q8_0 rows -------------------------------------------------
# A row of c columns is c/32 blocks of 34 bytes: [f16le d][32 x int8].
# Element e lives in block e>>5 at byte 2 + (e .&. 31); dot matches
# f16t's quad order ((q0*s)*x0 + (q1*s)*x1) + ((q2*s)*x2 + (q3*s)*x3).

def q8t.i8(+w: U32, +k: Nat) -> F32:
  +b = ((w >> k) .&. 255 : U32)
  Bool.pick(F32, (b < 128 : U32), U32.to_f32(b), (U32.to_f32(b) - 256.0 : F32))

def q8t.fin(+wb: Bytes(), +w: U32, +s: F32,
  got: Array<F32> & (F32 & (F32 & (F32 & F32)))) -> F32 & Array<F32>:
  (x, (a, (b, (c, d)))) = got
  +q = Bytes.word_le(wb, U32.to_nat(w))
  +p0 = ((q8t.i8(q, 0n) * s : F32) * a : F32)
  +p1 = ((q8t.i8(q, 8n) * s : F32) * b : F32)
  +p2 = ((q8t.i8(q, 16n) * s : F32) * c : F32)
  +p3 = ((q8t.i8(q, 24n) * s : F32) * d : F32)
  (((p0 + p1) + (p2 + p3) : F32), x)

def q8t.leaf(in_row: Bool, +wb: Bytes(), +r: U32, x: Array<F32>,
  +i: U32) -> F32 & Array<F32>:
  match in_row:
    case True{}:
      +bl = (r + (((i >> 5n : U32) * 34 : U32)) : U32)
      q8t.fin(wb, (bl + 2 + (i .&. 31 : U32) : U32), DG.f16.at(wb, bl),
        Array.get4(F32, x, i))
    case False{}:
      DG.f16t.zero(Array.get4(F32, x, i))

# row dot over cols elements (the K.dot_buf order)
def q8t.dot(d: Nat, +i: U32, +cols: U32, +r: U32, +wb: Bytes(),
  x: Array<F32>) -> F32 & Array<F32>:
  match d:
    case 0n:
      q8t.leaf((i < cols : U32), wb, r, x, i)
    case 1n+pp:
      +p = pp
      DG.f16t.dot.right(
        x2 => q8t.dot(p, (i + (4 << p : U32) : U32), cols, r, wb, x2),
        q8t.dot(p, i, cols, r, wb, x))

def q8t.row(valid: Bool, +dCi: Nat, +wb: Bytes(), x: Array<F32>,
  +r: U32, +c: U32) -> F32:
  match valid:
    case True{}:
      K.fst(q8t.dot(Nat.sub(dCi, 2n), 0, c, r, wb, x))
    case False{}:
      DG.f16t.row.bad(Array.get4(F32, x, 0))

# the 2^dout rows at `at`; row i0 is at + i0*(c*17/16) bytes; only rows
# i0 < n are real file rows
def q8t.gemv.go(d: Nat, +dCi: Nat, +rb: U32, +c: U32, +n: U32,
  +at: U32, +bs: Bytes(), x: Array<F32>, +i0: U32) -> Array<F32>:
  match d:
    case 0n:
      ALeaf{q8t.row((i0 < n : U32), dCi, bs, x, at, c)}
    case 1n+pp:
      +p = pp
      +h = (1 << p : U32)
      DS.wbs.gemv.tr(
        xa => q8t.gemv.go(p, dCi, rb, c, n, at, bs, xa, i0),
        xb => q8t.gemv.go(p, dCi, rb, c, n,
          (at + (h * rb : U32) : U32), bs, xb, (i0 + h : U32)),
        Array.fork(F32, x))

def q8t.gemv(+dout: Nat, +dCi: Nat, +c: U32, +n: U32, +at: U32,
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  q8t.gemv.go(dout, dCi, (((c * 34 : U32)) >> 5n : U32), c, n, at, bs, x, 0)

# y = W x + b over raw Q8_0 rows + an F32 bias region
def q8t.lin(+dout: Nat, +dCi: Nat, +c: U32, +n: U32, +at: U32, +bt: U32,
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  K.vadd(q8t.gemv(dout, dCi, c, n, at, bs, x), DS.wbs.vec(dout, bt, bs))

# ---- per-frame map: f(i, frame_subtree) over the (T,C) tree -------------

# ---- NEOX rope on a (heads=2^dH, 64) vec: pairs (i, i+32) per head ------
# theta_i = pos * 10000^(-i/32); (x0,x1) -> (x0 c - x1 s, x0 s + x1 c)

def rope.neo.jn(l: Array<F32> & Array<F32>,
  r: Array<F32> & Array<F32>) -> Array<F32> & Array<F32>:
  (a, b) = l
  (c, d) = r
  (ANode{a, c}, ANode{b, d})

def rope.neo.mk(pr: Array<F32> & Array<F32>) -> Array<F32>:
  (a, b) = pr
  ANode{a, b}

def rope.neo.go(d: Nat, a: Array<F32>, b: Array<F32>, +pos: F32,
  +lo: U32) -> Array<F32> & Array<F32>:
  match d a b:
    case 0n ALeaf{av} ALeaf{bv}:
      +th = (pos * K.pow32(10000.0,
        (F32.neg(U32.to_f32(lo)) / 32.0 : F32)) : F32)
      +cs = K.cos32(th)
      +sn = K.sin32(th)
      +ca = av
      +cb = bv
      (ALeaf{(ca * cs - cb * sn : F32)}, ALeaf{(ca * sn + cb * cs : F32)})
    case 1n+pp ANode{al, ar} ANode{bl, br}:
      +p = pp
      +h = (1 << p : U32)
      rope.neo.jn(rope.neo.go(p, al, bl, pos, lo),
        rope.neo.go(p, ar, br, pos, (lo + h : U32)))
    case _ _ _:
      (a, b)

def rope.neo.h(+pos: F32, x: Array<F32>) -> Array<F32>:
  match x:
    case ANode{l, r}:
      rope.neo.mk(rope.neo.go(5n, l, r, pos, 0))
    case ALeaf{v}:
      x

def rope.neox(dH: Nat, +pos: F32, x: Array<F32>) -> Array<F32>:
  match dH x:
    case 0n _:
      rope.neo.h(pos, x)
    case 1n+pp ANode{l, r}:
      +p = pp
      ANode{rope.neox(p, pos, l), rope.neox(p, pos, r)}
    case _ _:
      x


# per-frame walkers over a (T, C) frame tree
def w.rm(dT: Nat, +at: U32, +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  match dT x:
    case 0n _:
      K.rms_norm(x, DS.wbs.vec(9n, at, bs), 512.0)
    case 1n+pp ANode{l, r}:
      +p = pp
      ANode{w.rm(p, at, bs, l), w.rm(p, at, bs, r)}
    case _ _:
      x

def w.ln(dT: Nat, +dC: Nat, +wat: U32, +bat: U32, +bs: Bytes(),
  x: Array<F32>) -> Array<F32>:
  match dT x:
    case 0n _:
      D.layernorm(x, DS.wbs.vec(dC, wat, bs), DS.wbs.vec(dC, bat, bs),
        1024.0, 0.000001)
    case 1n+pp ANode{l, r}:
      +p = pp
      ANode{w.ln(p, dC, wat, bat, bs, l), w.ln(p, dC, wat, bat, bs, r)}
    case _ _:
      x

def w.gv(dT: Nat, +dout: Nat, +dCi: Nat, +c: U32, +n: U32, +at: U32,
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  match dT x:
    case 0n _:
      q8t.gemv(dout, dCi, c, n, at, bs, x)
    case 1n+pp ANode{l, r}:
      +p = pp
      ANode{w.gv(p, dout, dCi, c, n, at, bs, l),
        w.gv(p, dout, dCi, c, n, at, bs, r)}
    case _ _:
      x

def w.li(dT: Nat, +dout: Nat, +dCi: Nat, +c: U32, +n: U32, +at: U32,
  +bt: U32, +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  match dT x:
    case 0n _:
      q8t.lin(dout, dCi, c, n, at, bt, bs, x)
    case 1n+pp ANode{l, r}:
      +p = pp
      ANode{w.li(p, dout, dCi, c, n, at, bt, bs, l),
        w.li(p, dout, dCi, c, n, at, bt, bs, r)}
    case _ _:
      x

def w.rg(dT: Nat, +dH: Nat, +i0: U32, +qw: U32, +bs: Bytes(),
  x: Array<F32>) -> Array<F32>:
  match dT x:
    case 0n _:
      rope.neox(dH, U32.to_f32(i0),
        q8t.gemv(10n, 9n, 512, 1024, qw, bs, x))
    case 1n+pp ANode{l, r}:
      +p = pp
      +h = (1 << p : U32)
      ANode{w.rg(p, dH, i0, qw, bs, l),
        w.rg(p, dH, (i0 + h : U32), qw, bs, r)}
    case _ _:
      x

def w.vm(dT: Nat, +dC: Nat, +at: U32, +bs: Bytes(), x: Array<F32>) ->
  Array<F32>:
  match dT x:
    case 0n _:
      K.vmul(x, DS.wbs.vec(dC, at, bs))
    case 1n+pp ANode{l, r}:
      +p = pp
      ANode{w.vm(p, dC, at, bs, l), w.vm(p, dC, at, bs, r)}
    case _ _:
      x

# ---- RVQ: h[t] = P_first cb0[c0] + P_rest (sum_k cb_k[c_k]) -------------
# cb rows are 2^dCe f32le; proj weights are (512,256) F32 row-major.
# codes Bytes holds u32le at [g*T + t]; acoustic groups 1..15 step T*4.

def rvq.sum(+dCe: Nat, offs: List<&2, U32>, +bs: Bytes(), +codes: Bytes(),
  +at: U32, +st: U32) -> Array<F32>:
  match offs:
    case Con{o, tl}:
      +cw = Bytes.word_le(codes, U32.to_nat(at))
      K.vadd(DS.wbs.vec(dCe, (o + (cw * (4 << dCe : U32) : U32) : U32), bs),
        rvq.sum(dCe, tl, bs, codes, (at + st : U32), st))
    case Nil{}:
      D.zerov(dCe)

def rvq.frame(+dCe: Nat, +dCo: Nat, +cb0: U32, +cbs: List<&2, U32>,
  +p0: U32, +p1: U32, +bs: Bytes(), +codes: Bytes(), +t: U32,
  +T: U32) -> Array<F32>:
  +c0 = Bytes.word_le(codes, U32.to_nat((t * 4 : U32)))
  K.vadd(
    DS.wbs.gemv(dCo, dCe, (4 << dCe : U32), p0, bs,
      DS.wbs.vec(dCe, (cb0 + (c0 * (4 << dCe : U32) : U32) : U32), bs)),
    DS.wbs.gemv(dCo, dCe, (4 << dCe : U32), p1, bs,
      rvq.sum(dCe, cbs, bs, codes, ((T + t) * 4 : U32), (T * 4 : U32))))

def rvq.chunk(dT: Nat, +dCe: Nat, +dCo: Nat, +cb0: U32, +cbs: List<&2, U32>,
  +p0: U32, +p1: U32, +bs: Bytes(), +codes: Bytes(), +T: U32,
  +t0: U32) -> Array<F32>:
  match dT:
    case 0n:
      rvq.frame(dCe, dCo, cb0, cbs, p0, p1, bs, codes, t0, T)
    case 1n+pp:
      +p = pp
      +h = (1 << p : U32)
      ANode{rvq.chunk(p, dCe, dCo, cb0, cbs, p0, p1, bs, codes, T, t0),
        rvq.chunk(p, dCe, dCo, cb0, cbs, p0, p1, bs, codes, T,
          (t0 + h : U32))}

# ---- sliding-window causal attention (MHA, head_dim 64, scale 1/8) ------
# score slot j of query qi valid iff j <= qi && qi - j < win.

def attn.sco(dT: Nat, kc: Array<F32>, q: Array<F32>, +dH: Nat, +hh: U32,
  +qi: U32, +win: U32, +lo: U32) -> Array<F32>:
  match dT kc:
    case 0n _:
      +ok = Bool.and((lo <= qi : U32), ((qi - lo : U32) < win : U32))
      ALeaf{Bool.pick(F32, ok,
        (K.fst(K.dot(D.sub(dH, kc, hh), q)) * (0.125 : F32) : F32),
        K.neg_inf())}
    case 1n+pp ANode{l, r}:
      +p = pp
      +h = (1 << p : U32)
      K.both(Array.clone(F32, q),
        x => attn.sco(p, l, x, dH, hh, qi, win, lo),
        y => attn.sco(p, r, y, dH, hh, qi, win, (lo + h : U32)))
    case _ _:
      ALeaf{0.0}

# the masked max over a windowed score tree: slot i kept iff
# i <= qi && qi - i < win (i.e. i in (qi-win, qi])
def attn.mmx(a: Array<F32>, +n: U32, +lo: U32, +qi: U32, +win: U32) ->
  F32 & Array<F32>:
  match a:
    case ALeaf{v}:
      K.mmax.leaf(Bool.pick(F32,
        Bool.and((lo <= qi : U32), ((qi - lo : U32) < win : U32)), v,
        K.neg_inf()))
    case ANode{l, r}:
      +h = (n >> 1n : U32)
      x y = attn.mmx(l, h, lo, qi, win) attn.mmx(r, h, (lo + h : U32), qi,
        win)
      K.mmax.join(x, y)

def attn.soft(+n: U32, +qi: U32, +win: U32, s: Array<F32>) -> Array<F32>:
  K.softmax.exp(attn.mmx(s, n, 0, qi, win))

# o = sum_j p_j * V_j[hh] (balanced split over slots)
def attn.vsm(dT: Nat, c: Array<F32>, p: Array<F32>, +dH: Nat,
  +hh: U32) -> Array<F32>:
  match dT c p:
    case 0n _ ALeaf{w}:
      K.vscale(D.sub(dH, c, hh), w)
    case 1n+k0 ANode{cl, cr} ANode{pl, pr}:
      +k = k0
      x y = attn.vsm(k, cl, pl, dH, hh) attn.vsm(k, cr, pr, dH, hh)
      K.vadd(x, y)
    case _ _ _:
      ALeaf{0.0}

def attn.tr(kk: Array<F32> & Array<F32>, vv: Array<F32> & Array<F32>,
  fa: Array<F32> -> Array<F32> -> Array<F32>,
  fb: Array<F32> -> Array<F32> -> Array<F32>) -> Array<F32>:
  (ka, kb) = kk
  (va, vb) = vv
  x y = fa(ka, va) fb(kb, vb)
  ANode{x, y}

# all heads of query qi: q is its (2^dH, 64) subtree; out same shape
def attn.frame(d: Nat, +dH: Nat, +hh0: U32, +dT: Nat, +qi: U32,
  +win: U32, q: Array<F32>, kc: Array<F32>, vc: Array<F32>) -> Array<F32>:
  match d q:
    case 0n _:
      attn.vsm(dT, vc,
        attn.soft((1 << dT : U32), qi, win,
          attn.sco(dT, kc, q, dH, hh0, qi, win, 0)), dH, hh0)
    case 1n+pp ANode{ql, qr}:
      +p = pp
      +h = (1 << p : U32)
      attn.tr(Array.fork(F32, kc), Array.fork(F32, vc),
        kk => vv => attn.frame(p, dH, hh0, dT, qi, win, ql, kk, vv),
        kk => vv => attn.frame(p, dH, (hh0 + h : U32), dT, qi, win, qr,
          kk, vv))
    case _ _:
      ALeaf{0.0}

# every query frame: q is (2^dT, 2^dH, 64); kc, vc same
def attn.all(d: Nat, +qi0: U32, +dT: Nat, +dH: Nat, +win: U32,
  q: Array<F32>, kc: Array<F32>, vc: Array<F32>) -> Array<F32>:
  match d q:
    case 0n _:
      attn.frame(dH, dH, 0, dT, qi0, win, q, kc, vc)
    case 1n+pp ANode{ql, qr}:
      +p = pp
      +h = (1 << p : U32)
      attn.tr(Array.fork(F32, kc), Array.fork(F32, vc),
        kk => vv => attn.all(p, qi0, dT, dH, win, ql, kk, vv),
        kk => vv => attn.all(p, (qi0 + h : U32), dT, dH, win, qr, kk, vv))
    case _ _:
      ALeaf{0.0}

# ---- transformer block --------------------------------------------------
# offs = (an, q, k, v, o, ascale, fn, gate, up, down, fscale) byte offsets;
# an/fn are F32 512-vecs, scales F32 512-vecs, the rest Q8_0 row offsets.

def tfm.f3b(a: Array<F32>, bc: Array<F32> & Array<F32>) ->
  Array<F32> & (Array<F32> & Array<F32>):
  (b, c) = bc
  (a, (b, c))

def tfm.f3(p: Array<F32> & Array<F32>) ->
  Array<F32> & (Array<F32> & Array<F32>):
  (a, b) = p
  tfm.f3b(a, Array.fork(F32, b))

def tfm.ffn3(+dT: Nat, +gw: U32, +uw: U32, +dw: U32, +fsc: U32,
  +bs: Bytes(), hr2: Array<F32>, lns: Array<F32> & Array<F32>) ->
  Array<F32>:
  (la, lb) = lns
  g = w.gv(dT, 10n, 9n, 512, 1024, gw, bs, la)
  u = w.gv(dT, 10n, 9n, 512, 1024, uw, bs, lb)
  gu = K.vmul(K.silu(g), u)
  K.vadd(hr2, w.vm(dT, 9n, fsc, bs,
    w.gv(dT, 9n, 10n, 1024, 512, dw, bs, gu)))

def gelu.erf1(+x: F32) -> F32:
  +t = (1.0 / (1.0 + (0.3275911 * F32.abs(x) : F32)) : F32)
  +p1 = (t * 1.061405429 : F32)
  +p2 = (t * (F32.neg(1.453152027) + p1 : F32) : F32)
  +p3 = (t * (1.421413741 + p2 : F32) : F32)
  +p4 = (t * (F32.neg(0.284496736) + p3 : F32) : F32)
  +p5 = (t * (0.254829592 + p4 : F32) : F32)
  +y = (1.0 - (p5 * K.exp32(F32.neg((x * x : F32))) : F32) : F32)
  Bool.pick(F32, F32.is_lt(x, 0.0), F32.neg(y), y)

def gelu1(x: F32) -> F32:
  +v = x
  (v * 0.5 * (1.0 + gelu.erf1((v / 1.4142135623730951 : F32))) : F32)

def gelu(x: Array<F32>) -> Array<F32>:
  Array.map(~F32, ~F32, ~gelu1, x)

# ---- depthwise causal conv (C,K) f16 rows, correlation ------------------
# w[c,k] at at + c*(K*2) + k*2; file tap k pairs input lag (K-1-k).
# x stays the whole (T,C) tree so taps can read lagged frames.

def up.tc.frame(+dTx: Nat, +dC: Nat, +at: U32, +bt: U32, +bs: Bytes(),
  x: Array<F32>, +u: U32) -> Array<F32>:
  +r = (u .&. 1 : U32)
  q = (u >> 1n : U32)
  K.vadd(DS.wbs.vec(dC, bt, bs),
    DG.conv.f16t.taps(0n, 0, dTx, dC, dC,
      (4 : U32), (((1 << dC : U32) * 2 : U32) * 2 : U32),
      (1 << dC : U32), (1 << dC : U32), at, bs, x, q, r, (1 : U32),
      (1 : U32), (1 : U32), False{}))

def up.tc.chunk(dTo: Nat, +dTx: Nat, +dC: Nat, +at: U32, +bt: U32,
  +bs: Bytes(), x: Array<F32>, +u0: U32) -> Array<F32>:
  match dTo:
    case 0n:
      up.tc.frame(dTx, dC, at, bt, bs, x, u0)
    case 1n+pp:
      +p = pp
      +h = (1 << p : U32)
      DS.wbs.gemv.tr(
        xx => up.tc.chunk(p, dTx, dC, at, bt, bs, xx, u0),
        xx => up.tc.chunk(p, dTx, dC, at, bt, bs, xx, (u0 + h : U32)),
        Array.fork(F32, x))

# ---- upsample stage ------------------------------------------------------
# offs = (tcw, tcb, dww, dwb, nw, nb, p1w, p1b, p2w, p2b, gm)

def clamp1(x: F32) -> F32:
  F32.min(1.0, F32.max(F32.neg(1.0), x))
def tfm.ffn2(+dT: Nat, +fn: U32, +gw: U32, +uw: U32, +dw: U32, +fsc: U32,
  +bs: Bytes(), hh: Array<F32> & Array<F32>) -> Array<F32>:
  (h1, hr2) = hh
  ln2 = w.rm(dT, fn, bs, h1)
  tfm.ffn3(dT, gw, uw, dw, fsc, bs, hr2, Array.fork(F32, ln2))

def tfm.ffn(+dT: Nat, +fn: U32, +gw: U32, +uw: U32, +dw: U32, +fsc: U32,
  +bs: Bytes(), h1: Array<F32>) -> Array<F32>:
  tfm.ffn2(dT, fn, gw, uw, dw, fsc, bs, Array.fork(F32, h1))

def tfm.att2(+dT: Nat, +dH: Nat, +win: U32, +qw: U32, +kw: U32, +vw: U32,
  +ow: U32, +asc: U32, +fn: U32, +gw: U32, +uw: U32, +dw: U32, +fsc: U32,
  +bs: Bytes(), hr: Array<F32>,
  lns: Array<F32> & (Array<F32> & Array<F32>)) -> Array<F32>:
  (l1, (l2, l3)) = lns
  q = w.rg(dT, dH, 0, qw, bs, l1)
  kc = w.rg(dT, dH, 0, kw, bs, l2)
  vc = w.gv(dT, 10n, 9n, 512, 1024, vw, bs, l3)
  att = attn.all(dT, 0, dT, dH, win, q, kc, vc)
  tfm.ffn(dT, fn, gw, uw, dw, fsc, bs,
    K.vadd(hr, w.vm(dT, 9n, asc, bs,
      w.gv(dT, 9n, 10n, 1024, 512, ow, bs, att))))

def tfm.att(+dT: Nat, +dH: Nat, +win: U32, +an: U32, +qw: U32, +kw: U32,
  +vw: U32, +ow: U32, +asc: U32, +fn: U32, +gw: U32, +uw: U32, +dw: U32,
  +fsc: U32, +bs: Bytes(), hh: Array<F32> & Array<F32>) -> Array<F32>:
  (h, hr) = hh
  ln1 = w.rm(dT, an, bs, h)
  tfm.att2(dT, dH, win, qw, kw, vw, ow, asc, fn, gw, uw, dw, fsc, bs, hr,
    tfm.f3(Array.fork(F32, ln1)))

def tfm.blk(+dT: Nat, +dH: Nat, +win: U32,
  offs: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  +bs: Bytes(), h: Array<F32>) -> Array<F32>:
  (an, (qw, (kw, (vw, (ow, (asc, (fn, (gw, (uw, (dw, fsc)))))))))) = offs
  tfm.att(dT, dH, win, an, qw, kw, vw, ow, asc, fn, gw, uw, dw, fsc, bs,
    Array.fork(F32, h))

def tfm.go(+dT: Nat, +dH: Nat, +win: U32, +bs: Bytes(),
  b0: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  b1: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  b2: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  b3: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  b4: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  b5: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  b6: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  b7: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  h: Array<F32>) -> Array<F32>:
  tfm.blk(dT, dH, win, b7, bs, tfm.blk(dT, dH, win, b6, bs, tfm.blk(dT, dH, win, b5, bs, tfm.blk(dT, dH, win, b4, bs, tfm.blk(dT, dH, win, b3, bs, tfm.blk(dT, dH, win, b2, bs, tfm.blk(dT, dH, win, b1, bs, tfm.blk(dT, dH, win, b0, bs, h))))))))

# ---- erf GELU (Abramowitz-Stegun 7.1.26, as tok_oracle) ------------------


# ---- depthwise causal conv (C,K) f16 rows, correlation ------------------
# w[c,k] at at + c*(K*2) + k*2; file tap k pairs input lag (K-1-k).
# taps/rows thread x through serially (dot.right protocol): each returns
# its value AND x, so no clone is needed.

def dw.taps.lf(+ok: Bool, +w: F32, got: Array<F32> & F32) ->
  F32 & Array<F32>:
  (x, v) = got
  (Bool.pick(F32, ok, (w * v : F32), 0.0), x)

def dw.taps(dk: Nat, +k0: U32, +c: U32, +dT: Nat, +dC: Nat,
  x: Array<F32>, +t: U32, +at: U32, +kw: U32, +nk: U32,
  +bs: Bytes()) -> F32 & Array<F32>:
  match dk:
    case 0n:
      +ok = Bool.and((k0 < nk : U32), (k0 <= t : U32))
      +src = (t - k0 : U32)
      dw.taps.lf(ok,
        DG.f16.at(bs, (at + (c * kw : U32) +
          (((nk - 1 - k0) : U32) * 2 : U32) : U32)),
        Array.get(F32, x, ((src << dC) + c : U32)))
    case 1n+pp:
      +p = pp
      +h = (1 << p : U32)
      DG.f16t.dot.right(
        x2 => dw.taps(p, (k0 + h : U32), c, dT, dC, x2, t, at, kw, nk,
          bs),
        dw.taps(p, k0, c, dT, dC, x, t, at, kw, nk, bs))

def dw.row.lf(+bv: F32, got: F32 & Array<F32>) ->
  Array<F32> & Array<F32>:
  (v, x) = got
  (ALeaf{(bv + v : F32)}, x)

def dw.row.jn(l: Array<F32>, got: Array<F32> & Array<F32>) ->
  Array<F32> & Array<F32>:
  (r, x) = got
  (ANode{l, r}, x)

def dw.row.rt(k: Array<F32> -> Array<F32> & Array<F32>,
  got: Array<F32> & Array<F32>) -> Array<F32> & Array<F32>:
  (l, x) = got
  dw.row.jn(l, k(x))

def dw.row(d: Nat, +i0: U32, +dT: Nat, +dk: Nat, +dC: Nat,
  x: Array<F32>, +t: U32, +at: U32, +kw: U32, +nk: U32,
  +bs: Bytes(), b: Array<F32>) -> Array<F32> & Array<F32>:
  match d b:
    case 0n ALeaf{bv}:
      dw.row.lf(bv, dw.taps(dk, 0, i0, dT, dC, x, t, at, kw, nk, bs))
    case 1n+pp ANode{bl, br}:
      +p = pp
      +h = (1 << p : U32)
      dw.row.rt(
        x2 => dw.row(p, (i0 + h : U32), dT, dk, dC, x2, t, at, kw, nk,
          bs, br),
        dw.row(p, i0, dT, dk, dC, x, t, at, kw, nk, bs, bl))
    case _ _:
      (ALeaf{0.0}, x)

def dw.chunk.lf(got: Array<F32> & Array<F32>) -> Array<F32>:
  (b, x) = got
  b

def dw.chunk(dTo: Nat, +dT: Nat, +dk: Nat, +dC: Nat, +at: U32,
  +kw: U32, +nk: U32, +bt: U32, +bs: Bytes(), x: Array<F32>,
  +t0: U32) -> Array<F32>:
  match dTo:
    case 0n:
      dw.chunk.lf(dw.row(dC, 0, dT, dk, dC, x, t0, at, kw, nk, bs,
        DS.wbs.vec(dC, bt, bs)))
    case 1n+pp:
      +p = pp
      +h = (1 << p : U32)
      DS.wbs.gemv.tr(
        xx => dw.chunk(p, dT, dk, dC, at, kw, nk, bt, bs, xx, t0),
        xx => dw.chunk(p, dT, dk, dC, at, kw, nk, bt, bs, xx,
          (t0 + h : U32)),
        Array.fork(F32, x))

# ---- upsample stage ------------------------------------------------------
# offs = (tcw, tcb, dww, dwb, nw, nb, p1w, p1b, p2w, p2b, gm)

def up.stage.go(+dT: Nat, +dC: Nat, +dww: U32, +dwb: U32, +nw: U32,
  +nb: U32, +p1w: U32, +p1b: U32, +p2w: U32, +p2b: U32, +gm: U32,
  +bs: Bytes(), yr: Array<F32> & Array<F32>) -> Array<F32>:
  (y2, r) = yr
  y3 = dw.chunk(Nat.add(dT, 1n), Nat.add(dT, 1n), 3n, dC, dww, 14, 7, dwb,
    bs, y2, 0)
  y4 = w.ln(Nat.add(dT, 1n), dC, nw, nb, bs, y3)
  y5 = w.li(Nat.add(dT, 1n), 12n, dC, 1024, 4096, p1w, p1b, bs, y4)
  y6 = gelu(y5)
  y7 = w.li(Nat.add(dT, 1n), dC, 12n, 4096, 1024, p2w, p2b, bs, y6)
  K.vadd(r, w.vm(Nat.add(dT, 1n), dC, gm, bs, y7))

def up.stage(+dT: Nat, +dC: Nat,
  offs: U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32,
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  (tcw, (tcb, (dww, (dwb, (nw, (nb, (p1w, (p1b, (p2w, (p2b, gm)))))))))) = offs
  up.stage.go(dT, dC, dww, dwb, nw, nb, p1w, p1b, p2w, p2b, gm, bs,
    Array.fork(F32, up.tc.chunk(Nat.add(dT, 1n), dT, dC, tcw, tcb, bs, x,
      0)))

# ---- the whole decode: codes + gguf -> waveform --------------------------
# rvq   = cb0_off + cbs[15] + (p0_off, p1_off)  (F32 codebooks + projs)
# blk   = (an, q, k, v, o, ascale, fn, gate, up, down, fscale)  x8
# up    = (tcw, tcb, dww, dwb, nw, nb, p1w, p1b, p2w, p2b, gm)  x2
# dac_* = the dec.decode.gg tuple arguments, verbatim

# -- offsets blob: one Bytes arg instead of ~300 flattened tuple leaves ---
# (the emitted continuation frame caps at 255; the u32le table keeps every
# weight offset one pointer wide). Layout, byte offsets:
#   [0]cb0 [4..64)cbs[15] [64]p0 [68]p1 [72]pre_w [76]pre_b [80]ipw [84]ipb
#   [88+i*44]blk_i (11 u32) x8   [440]nw0 [444]opw [448]opb
#   [452]up0 (11 u32) [496]up1   [540]dpre(4)   [556+i*168]db_i(42) x4
#   [1228]dpost(2) [1236]dtail(4)                              -> 1252 bytes

def ow(+o: Bytes(), +i: Nat) -> U32:
  Bytes.word_le(o, i)

def o.cbs(+k: Nat, +o: Bytes(), +i: Nat) -> List<&2, U32>:
  match k:
    case 0n: Nil{}
    case 1n+j: Con{ow(o, i), o.cbs(j, o, Nat.add(i, 4n))}

def o.snd(+o: Bytes(), +i: Nat) -> U32 & U32:
  (ow(o, i), ow(o, Nat.add(i, 4n)))

def o.cv(+o: Bytes(), +i: Nat) -> U32 & U32 & U32 & U32:
  (ow(o, i), ow(o, Nat.add(i, 4n)), ow(o, Nat.add(i, 8n)),
    ow(o, Nat.add(i, 12n)))

def o.blk(+o: Bytes(), +i: Nat) ->
    U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32 & U32:
  (ow(o, i), ow(o, Nat.add(i, 4n)), ow(o, Nat.add(i, 8n)),
    ow(o, Nat.add(i, 12n)), ow(o, Nat.add(i, 16n)),
    ow(o, Nat.add(i, 20n)), ow(o, Nat.add(i, 24n)),
    ow(o, Nat.add(i, 28n)), ow(o, Nat.add(i, 32n)),
    ow(o, Nat.add(i, 36n)), ow(o, Nat.add(i, 40n)))

def o.ru(+o: Bytes(), +i: Nat) ->
    (U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
    (U32 & U32 & U32 & U32):
  (o.snd(o, i), o.cv(o, Nat.add(i, 8n)), o.snd(o, Nat.add(i, 24n)),
    o.cv(o, Nat.add(i, 32n)))

def o.db(+o: Bytes(), +i: Nat) ->
    (U32 & U32) & (U32 & U32 & U32 & U32) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)):
  (o.snd(o, i), o.cv(o, Nat.add(i, 8n)), o.ru(o, Nat.add(i, 24n)),
    o.ru(o, Nat.add(i, 72n)), o.ru(o, Nat.add(i, 120n)))

def dec.tok.gg(+dT: Nat, +T: U32, +codes: Bytes(), +bs: Bytes(),
  +ofb: Bytes(),
  +ds0: Nat, +ds1: Nat, +ds2: Nat, +ds3: Nat,
  +dc0: Nat, +dc1: Nat, +dc2: Nat, +dc3: Nat, +dc4: Nat) -> Array<F32>:
  h = rvq.chunk(dT, 8n, 9n, ow(ofb, 0n), o.cbs(15n, ofb, 4n),
    ow(ofb, 64n), ow(ofb, 68n), bs, codes, T, 0)
  h2 = DG.conv.f16t.chunk(dT, 2n, dT, 10n, 9n, ow(ofb, 72n), 512, 1024, bs,
    DS.wbs.vec(10n, ow(ofb, 76n), bs), (1 : U32), (1 : U32), h, 0, 3)
  h3 = w.li(dT, 9n, 10n, 1024, 512, ow(ofb, 80n), ow(ofb, 84n), bs, h2)
  h4 = tfm.go(dT, 4n, 72, bs,
    o.blk(ofb, 88n), o.blk(ofb, 132n), o.blk(ofb, 176n), o.blk(ofb, 220n),
    o.blk(ofb, 264n), o.blk(ofb, 308n), o.blk(ofb, 352n), o.blk(ofb, 396n),
    h3)
  h5 = w.rm(dT, ow(ofb, 440n), bs, h4)
  h6 = w.li(dT, 10n, 9n, 512, 1024, ow(ofb, 444n), ow(ofb, 448n), bs, h5)
  h7 = up.stage(dT, 10n, o.blk(ofb, 452n), bs, h6)
  h8 = up.stage(Nat.add(dT, 1n), 10n, o.blk(ofb, 496n), bs, h7)
  wav = DG.dec.decode.gg(Nat.add(dT, 2n), 10n, 3n, ds0, ds1, ds2, ds3,
    1n, dc0, dc1, dc2, dc3, dc4,
    o.cv(ofb, 540n), o.db(ofb, 556n), o.db(ofb, 724n), o.db(ofb, 892n),
    o.db(ofb, 1060n), o.snd(ofb, 1228n), o.cv(ofb, 1236n), bs, h8)
  Array.map(~F32, ~F32, ~clamp1, wav)
