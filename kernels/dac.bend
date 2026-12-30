# dac.bend - Qwen3-TTS codec ops (DAC decoder, SEANet/encoder side) in the
# ops.bend idiom: pure F32 over Array<F32>, every reduction a balanced tree.
#
# A codec chunk is one flat tree of T*C leaves, T-major: the top dT levels
# index the frame, the low dC the channel; both padded to 2^d. A conv weight
# is one tree [K, OC, IC], tap-major: top dk levels pick tap k, then dout the
# output channel row [IC]. Stride and dilation only choose input positions.
#
# Both conv shapes of the codec share one kernel:
#   causal conv1d:      y_t = b + sum_k W_k . x[t*s - k*dil]
#   causal transposed:  y_u = b + sum_j W[r,j] . x[(u-r)/s - j], r = u mod s -
#   store the transconv pack per phase r as a [J,OC,IC] tree; it is then the
#   same op with dilation 1 over the phase subtree.
#
# (A match scrutinizes parameters only and a self-call's decreasing argument
# must come from the enclosing scope, so every pair destructure or branch on a
# computed flag is its own small def; where both halves recurse, the halves
# arrive as two separate single-use continuations.)
import Base
import ./ops.bend as K

# Helpers
# -------

# a full 2^d tree of zeros (pad taps / out-of-window frames contribute this)
def zerov(d: Nat) -> Array<F32>:
  match d:
    case 0n:
      ALeaf{0.0}
    case 1n+p0:
      +p = p0
      ANode{zerov(p), zerov(p)}

# the two branches of the subtree pick, one continuation each
def sub.pick(fl: Array<F32> -> U32 -> Array<F32>,
  fr: Array<F32> -> U32 -> Array<F32>, in_l: Bool,
  l: Array<F32>, r: Array<F32>, +h: U32, +i: U32) -> Array<F32>:
  match in_l:
    case True{}:
      fl(l, i)
    case False{}:
      fr(r, (i - h : U32))

# the subtree whose first leaf is index i*2^(depth-d) of x: frame i of a
# T-major chunk, tap k of a weight, phase r of a transconv pack.
def sub(d: Nat, x: Array<F32>, +i: U32) -> Array<F32>:
  match d x:
    case 0n _:
      x
    case 1n+p0 ANode{l, r}:
      +p = p0
      +h = (1 << p : U32)
      sub.pick(xx => ii => sub(p, xx, ii), xx => ii => sub(p, xx, ii),
        (i < h : U32), l, r, h, i)
    case _ _:
      ALeaf{0.0}

# Convolution
# -----------

# one tap's output: [OC,IC] rows dotted with the input frame
def conv.out(d: Nat, w: Array<F32>, x: Array<F32>) -> Array<F32>:
  match d w:
    case 0n _:
      ALeaf{K.fst(K.dot(w, x))}
    case 1n+p0 ANode{l, r}:
      +p = p0
      K.both(Array.clone(F32, x),
        xa => conv.out(p, l, xa), xb => conv.out(p, r, xb))
    case _ _:
      ALeaf{0.0}

# tap kb's contribution: W_kb . x[anchor - kb*dil], zero past the chunk start
def conv.tap.go(have: Bool, +dout: Nat, +dT: Nat, w: Array<F32>, x: Array<F32>,
  +pos: U32) -> Array<F32>:
  match have:
    case True{}:
      conv.out(dout, w, sub(dT, x, pos))
    case False{}:
      zerov(dout)

def conv.tap(+dout: Nat, +dT: Nat, w: Array<F32>, x: Array<F32>, +anchor: U32,
  +lag: U32) -> Array<F32>:
  conv.tap.go((lag <= anchor : U32), dout, dT, w, x, (anchor - lag : U32))

# unpacks a clone pair, applies fa/fb once each, vadds the halves
def conv.tp(fa: Array<F32> -> Array<F32>, fb: Array<F32> -> Array<F32>,
  xx: Array<F32> & Array<F32>) -> Array<F32>:
  (xa, xb) = xx
  K.vadd(fa(xa), fb(xb))

# descend the 2^dk tap levels; kb is this subtree's first tap index. The tap
# sum is balanced over the tap range, so every lane's bits agree.
def conv.taps(dk: Nat, +kb: U32, +dout: Nat, +dT: Nat, w: Array<F32>, +dil: U32,
  x: Array<F32>, +anchor: U32) -> Array<F32>:
  match dk w:
    case 0n _:
      conv.tap(dout, dT, w, x, anchor, (kb * dil : U32))
    case 1n+p0 ANode{wl, wr}:
      +p = p0
      +h = (1 << p : U32)
      conv.tp(xa => conv.taps(p, kb, dout, dT, wl, dil, xa, anchor),
        xb => conv.taps(p, (kb + h : U32), dout, dT, wr, dil, xb, anchor),
        Array.clone(F32, x))
    case _ _:
      zerov(dout)

# output frame at anchor = bias + the tap sum
def conv.frame(dk: Nat, +dout: Nat, +dT: Nat, w: Array<F32>, b: Array<F32>,
  +dil: U32, x: Array<F32>, +anchor: U32) -> Array<F32>:
  K.vadd(b, conv.taps(dk, 0, dout, dT, w, dil, x, anchor))

# unpacks three clone pairs, applies fa/fb once each into an ANode
def conv.tri(fa: Array<F32> -> Array<F32> -> Array<F32> -> Array<F32>,
  fb: Array<F32> -> Array<F32> -> Array<F32> -> Array<F32>,
  ww: Array<F32> & Array<F32>, bb: Array<F32> & Array<F32>,
  xx: Array<F32> & Array<F32>) -> Array<F32>:
  (wa, wb) = ww
  (ba, bj) = bb
  (xa, xb) = xx
  ANode{fa(wa, ba, xa), fb(wb, bj, xb)}

# the whole output chunk as a T-major tree: 2^dTo frames, frame t reads the
# input window anchored at t*s. x stays whole down the recursion — with
# s != 1 output frames don't align to input-frame subtrees, so each leaf
# indexes the full input at its absolute anchor.
def conv.chunk(dTo: Nat, +dk: Nat, +dout: Nat, +dT: Nat, w: Array<F32>, b: Array<F32>,
  +s: U32, +dil: U32, x: Array<F32>, +t0: U32) -> Array<F32>:
  match dTo:
    case 0n:
      conv.frame(dk, dout, dT, w, b, dil, x, (t0 * s : U32))
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      conv.tri(
        wa => ba => xa => conv.chunk(p, dk, dout, dT, wa, ba, s, dil, xa, t0),
        wb => bj => xb => conv.chunk(p, dk, dout, dT, wb, bj, s, dil, xb, (t0 + h : U32)),
        Array.clone(F32, w), Array.clone(F32, b), Array.clone(F32, x))

# probe: emit each leaf's anchor (t0*s) — isolates chunk recursion plumbing
def probe.anchors(dTo: Nat, +s: U32, +t0: U32) -> Array<F32>:
  match dTo:
    case 0n:
      ALeaf{F32.from_nat(U32.to_nat((t0 * s : U32)))}
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      ANode{probe.anchors(p, s, t0), probe.anchors(p, s, (t0 + h : U32))}

# probe2: same recursion shape as conv.chunk (tri + clones + lambdas)
def probe.anchors2(dTo: Nat, +s: U32, +t0: U32) -> Array<F32>:
  match dTo:
    case 0n:
      ALeaf{F32.from_nat(U32.to_nat((t0 * s : U32)))}
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      conv.tri(
        a => b => c => probe.anchors2(p, s, t0),
        a2 => b2 => c2 => probe.anchors2(p, s, (t0 + h : U32)),
        Array.clone(F32, ALeaf{0.0}), Array.clone(F32, ALeaf{0.0}),
        Array.clone(F32, ALeaf{0.0}))

# probe3: conv.taps at a fixed anchor — isolates the tap path below chunk
def probe.taps(dk: Nat, +dout: Nat, +dT: Nat, w: Array<F32>, +dil: U32,
  x: Array<F32>, +anchor: U32) -> Array<F32>:
  conv.taps(dk, 0, dout, dT, w, dil, x, anchor)

# Transposed conv (col2im shape)
# ------------------------------
# W is [S, J, OC, IC]: ds phase levels over dj tap levels. Output frame u:
# r = u mod s, q = (u-r)/s; y_u = b + sum_j W[r,j] . x[q-j] - dilation 1 over
# the phase subtree. Pad tap levels are zero and never affect the sum.
def tconv.frame(+ds: Nat, +dj: Nat, +dout: Nat, +dT: Nat, w: Array<F32>, b: Array<F32>,
  +s: U32, x: Array<F32>, +u: U32) -> Array<F32>:
  +r = U32.mod(u, s)
  +q = U32.div((u - r : U32), s)
  conv.frame(dj, dout, dT, sub(ds, w, r), b, 1, x, q)

# the whole output chunk over 2^dTo OUTPUT frames; u0 is the first output
# index. x stays whole — each frame's tap window lands anywhere in it.
def tconv.chunk(dTo: Nat, +ds: Nat, +dj: Nat, +dout: Nat, +dT: Nat, w: Array<F32>,
  b: Array<F32>, +s: U32, x: Array<F32>, +u0: U32) -> Array<F32>:
  match dTo:
    case 0n:
      tconv.frame(ds, dj, dout, dT, w, b, s, x, u0)
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      conv.tri(
        wa => ba => xa => tconv.chunk(p, ds, dj, dout, dT, wa, ba, s, xa, u0),
        wb => bj => xb => tconv.chunk(p, ds, dj, dout, dT, wb, bj, s, xb, (u0 + h : U32)),
        Array.clone(F32, w), Array.clone(F32, b), Array.clone(F32, x))

# SnakeBeta: y = x + sin^2(a*x) * inv_b  (a = exp(alpha), inv_b = 1/(exp(beta)+1e-9),
# both [C] broadcast over frames, de-logged once at pack load)
# --------------------------------------------------------------------------------

def snake1(+x: F32, +a: F32, +ib: F32) -> F32:
  +s = K.sin32((a * x : F32))
  (x + ((s * s : F32) * ib : F32) : F32)

# one frame's channels against the [C] params, lockstep
def snake.c(d: Nat, x: Array<F32>, a: Array<F32>, ib: Array<F32>) -> Array<F32>:
  match d x a ib:
    case 0n _ _ _:
      match x a ib:
        case ALeaf{xv} ALeaf{av} ALeaf{bv}:
          ALeaf{snake1(xv, av, bv)}
        case _ _ _:
          x
    case 1n+p0 ANode{xl, xr} ANode{al, ar} ANode{bl, br}:
      +p = p0
      ANode{snake.c(p, xl, al, bl), snake.c(p, xr, ar, br)}
    case _ _ _ _:
      x

# unpacks two clone pairs, applies fa/fb once each into an ANode
def snake.bi(fa: Array<F32> -> Array<F32> -> Array<F32> -> Array<F32>,
  fb: Array<F32> -> Array<F32> -> Array<F32> -> Array<F32>,
  aa: Array<F32> & Array<F32>, ibib: Array<F32> & Array<F32>,
  xl: Array<F32>, xr: Array<F32>) -> Array<F32>:
  (a1, a2) = aa
  (b1, b2) = ibib
  ANode{fa(xl, a1, b1), fb(xr, a2, b2)}

# over a T-major chunk: descend dT frames, the [C] params clone per half
def snake(dT: Nat, +dC: Nat, x: Array<F32>, a: Array<F32>, ib: Array<F32>) -> Array<F32>:
  match dT x:
    case 0n _:
      snake.c(dC, x, a, ib)
    case 1n+p0 ANode{xl, xr}:
      +p = p0
      snake.bi(
        xx2 => a2 => b2 => snake(p, dC, xx2, a2, b2),
        xx3 => a3 => b3 => snake(p, dC, xx3, a3, b3),
        Array.clone(F32, a), Array.clone(F32, ib), xl, xr)
    case _ _:
      x

# ELU (SEANet residual nonlinearity): x > 0 ? x : exp(x) - 1, alpha 1
# ------------------------------------------------------------------

def elu1(+x: F32) -> F32:
  Bool.pick(F32, F32.is_lt(0.0, x), x, (K.exp32(x) - 1.0 : F32))

def elu(x: Array<F32>) -> Array<F32>:
  match x:
    case ALeaf{v}:
      ALeaf{elu1(v)}
    case ANode{l, r}:
      ANode{elu(l), elu(r)}

# LayerNorm (ConvNeXt / tokenizer blocks): y = (x - mean) * rsqrt(var + e) * w + b
# mean and var over the channel leaves of one frame, ggml_norm's order:
# mean = tsum(x)/n; var = tsum((x-mean)^2)/n; scale = 1/sqrt(var+e).
# -----------------------------------------------------------------------------

def ssd.go(+m: F32, x: Array<F32>) -> F32:
  match x:
    case ALeaf{v}:
      +d = (v - m : F32)
      (d * d : F32)
    case ANode{l, r}:
      (ssd.go(m, l) + ssd.go(m, r) : F32)

def ln.norm(+m: F32, +r: F32, x: Array<F32>, w: Array<F32>, b: Array<F32>) -> Array<F32>:
  match x w b:
    case ALeaf{xv} ALeaf{wv} ALeaf{bv}:
      ALeaf{((((xv - m : F32) * r : F32) * wv : F32) + bv : F32)}
    case ANode{xl, xr} ANode{wl, wr} ANode{bl, br}:
      ANode{ln.norm(m, r, xl, wl, bl), ln.norm(m, r, xr, wr, br)}
    case _ _ _:
      ALeaf{0.0}

# x is read three times (mean, var, normalize), so the clones chain through
# defs that destructure the pairs
def layernorm.fin(+m: F32, +n: F32, +e: F32, yz: Array<F32> & Array<F32>,
  w: Array<F32>, b: Array<F32>) -> Array<F32>:
  (x2, x3) = yz
  +var = ((ssd.go(m, x2) / n : F32) + e : F32)
  +r = (1.0 / F32.sqrt(var) : F32)
  ln.norm(m, r, x3, w, b)

def layernorm.go(+n: F32, +e: F32, xx: Array<F32> & Array<F32>,
  w: Array<F32>, b: Array<F32>) -> Array<F32>:
  (x1, x2) = xx
  +m = (K.tsum(x1) / n : F32)
  layernorm.fin(m, n, e, Array.clone(F32, x2), w, b)

def layernorm(x: Array<F32>, w: Array<F32>, b: Array<F32>, +n: F32, +e: F32) -> Array<F32>:
  layernorm.go(n, e, Array.clone(F32, x), w, b)

# unpacks two clone pairs, applies fa/fb once each into an ANode
def layernorm.bi(fa: Array<F32> -> Array<F32> -> Array<F32> -> F32 -> F32 -> Array<F32>,
  fb: Array<F32> -> Array<F32> -> Array<F32> -> F32 -> F32 -> Array<F32>,
  ww: Array<F32> & Array<F32>, bb: Array<F32> & Array<F32>,
  xl: Array<F32>, xr: Array<F32>, +n: F32, +e: F32) -> Array<F32>:
  (wa, wb) = ww
  (ba, bj) = bb
  ANode{fa(xl, wa, ba, n, e), fb(xr, wb, bj, n, e)}

# layernorm over every frame of a chunk; w,b are [C]
def layernorm.t(dT: Nat, +dC: Nat, x: Array<F32>, w: Array<F32>, b: Array<F32>,
  +n: F32, +e: F32) -> Array<F32>:
  match dT x:
    case 0n _:
      layernorm(x, w, b, n, e)
    case 1n+p0 ANode{xl, xr}:
      +p = p0
      layernorm.bi(
        xx2 => w2 => b2 => n2 => e2 => layernorm.t(p, dC, xx2, w2, b2, n2, e2),
        xx3 => w3 => b3 => n3 => e3 => layernorm.t(p, dC, xx3, w3, b3, n3, e3),
        Array.clone(F32, w), Array.clone(F32, b), xl, xr, n, e)
    case _ _:
      x
