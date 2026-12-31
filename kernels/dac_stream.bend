# dac_stream.bend: the DAC ops over a Bytes-resident weight pack, so real
# codec weights (44 MB conv_pre and friends) never materialize as byte
# lists. Layout (tools/dac_pack.py):
#   conv    rows OCp, each Kp*ICp f32le: row[oc] = concat_k w[k,oc,:] taps
#   conv_t  Sp phase regions; phase r holds Jp blocks of (OCp x ICp) rows
#   vectors (bias, snake a/ib, codebook rows): 2^d f32le each
# Per output frame the op walks taps and dots each weight row against the
# channel subtree — same math as dac.bend, weights read by byte offset.
import Base
import ./ops.bend as K
import ./order.bend as O
import ./io.bend as I
import ./dac.bend as D

# a 2^d-float f32le region of bs as a tree (pack always writes pow2-padded)
def wbs.vec(d: Nat, +at: U32, +bs: Bytes()) -> Array<F32>:
  match d:
    case 0n:
      ALeaf{K.f32_from_bits(Bytes.word_le(bs, U32.to_nat(at)))}
    case 1n+p0:
      +p = p0
      ANode{wbs.vec(p, at, bs),
        wbs.vec(p, (at + (4 << p : U32) : U32), bs)}

# one dot product against the v1/v2 order like io.buf.dot
def wbs.dot(v2: Bool, +d: Nat, +cols: U32, +at: U32, +bs: Bytes(), x: Array<F32>) ->
  F32 & Array<F32>:
  match v2:
    case True{}:
      K.bdot_buf(cols, at, bs, x)
    case False{}:
      K.dot_buf(Nat.sub(d, 2n), 0, cols, at, bs, x)

# shared-x split: fork hands each half a read handle
def wbs.gemv.tr(fa: Array<F32> -> Array<F32>, fb: Array<F32> -> Array<F32>,
  xx: Array<F32> & Array<F32>) -> Array<F32>:
  (xa, xb) = xx
  y0 y1 = fa(xa) fb(xb)
  ANode{y0, y1}

# the (2^d, ICp) block at byte off `at` dotted against x -> channel tree
def wbs.gemv.go(d: Nat, +dCi: Nat, +rb: U32, +at: U32, +bs: Bytes(),
  x: Array<F32>) -> Array<F32>:
  match d:
    case 0n:
      ALeaf{K.fst(wbs.dot(O.order.v2(), dCi, (rb / 4 : U32), at, bs, x))}
    case 1n+p0:
      +p = p0
      +h = (rb * (1 << p : U32) : U32)
      wbs.gemv.tr(
        xa => wbs.gemv.go(p, dCi, rb, at, bs, xa),
        xb => wbs.gemv.go(p, dCi, rb, (at + h : U32), bs, xb),
        Array.fork(F32, x))

def wbs.gemv(+dout: Nat, +dCi: Nat, +rb: U32, +at: U32, +bs: Bytes(),
  x: Array<F32>) -> Array<F32>:
  wbs.gemv.go(dout, dCi, rb, at, bs, x)

# one tap with the causal guard as a real match arm
def wbs.tap.go(ok: Bool, +dT: Nat, +dCi: Nat, +dout: Nat, +rb: U32, +at: U32,
  +bs: Bytes(), x: Array<F32>, +src: U32) -> Array<F32>:
  match ok:
    case True{}:
      wbs.gemv(dout, dCi, rb, at, bs, D.sub(dT, x, src))
    case False{}:
      D.zerov(dout)

def wbs.tap(+dT: Nat, +dCi: Nat, +dout: Nat, +rb: U32, +at: U32, +bs: Bytes(),
  x: Array<F32>, +anchor: U32, +k: U32, +dil: U32) -> Array<F32>:
  +lag = (k * dil : U32)
  wbs.tap.go((lag <= anchor : U32), dT, dCi, dout, rb, at, bs, x,
    (anchor - lag : U32))

def wbs.taps.pair(fa: Array<F32> -> Array<F32>, fb: Array<F32> -> Array<F32>,
  xx: Array<F32> & Array<F32>) -> Array<F32>:
  (xa, xb) = xx
  a b = fa(xa) fb(xb)
  K.vadd(a, b)

# sum over 2^dk taps starting at k0; tap block k sits at at + k*OCp*rb
def wbs.taps(dk: Nat, +k0: U32, +dT: Nat, +dCi: Nat, +dout: Nat, +rb: U32,
  +at: U32, +bs: Bytes(), x: Array<F32>, +anchor: U32, +dil: U32) -> Array<F32>:
  match dk:
    case 0n:
      wbs.tap(dT, dCi, dout, rb, at, bs, x, anchor, k0, dil)
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      wbs.taps.pair(
        xa => wbs.taps(p, k0, dT, dCi, dout, rb, at, bs, xa, anchor, dil),
        xb => wbs.taps(p, (k0 + h : U32), dT, dCi, dout, rb,
          (at + (rb * ((1 << dout : U32) * h : U32) : U32) : U32), bs, xb,
          anchor, dil),
        Array.fork(F32, x))

# ---- streaming conv -------------------------------------------------------

# one output frame anchored at t: y = b + sum_k W_k . x[t - k*dil]
def conv.buf.frame(+dk: Nat, +dT: Nat, +dout: Nat, +dCi: Nat, +at: U32,
  +rb: U32, +bs: Bytes(), b: Array<F32>, +dil: U32, x: Array<F32>, +t: U32) ->
  Array<F32>:
  K.vadd(b, wbs.taps(dk, 0, dT, dCi, dout, rb, at, bs, x, t, dil))

def conv.buf.tri(fa: Array<F32> -> Array<F32> -> Array<F32>,
  fb: Array<F32> -> Array<F32> -> Array<F32>,
  bb: Array<F32> & Array<F32>, xx: Array<F32> & Array<F32>) -> Array<F32>:
  (ba, bj) = bb
  (xa, xb) = xx
  y0 y1 = fa(ba, xa) fb(bj, xb)
  ANode{y0, y1}

# 2^dTo output frames; output frame i anchors at t0*s + i*s input frames
def conv.buf.chunk(dTo: Nat, +dk: Nat, +dT: Nat, +dout: Nat, +dCi: Nat,
  +at: U32, +rb: U32, +bs: Bytes(), b: Array<F32>, +s: U32, +dil: U32,
  x: Array<F32>, +t0: U32) -> Array<F32>:
  match dTo x:
    case 0n _:
      conv.buf.frame(dk, dT, dout, dCi, at, rb, bs, b, dil, x, (t0 * s : U32))
    case 1n+p0 ANode{xl, xr}:
      +p = p0
      +h = (1 << p : U32)
      conv.buf.tri(
        bb => xx => conv.buf.chunk(p, dk, dT, dout, dCi, at, rb, bs, bb, s, dil,
          xx, t0),
        bj => xj => conv.buf.chunk(p, dk, dT, dout, dCi, at, rb, bs, bj, s, dil,
          xj, (t0 + h : U32)),
        Array.fork(F32, b), Array.fork(F32, x))
    case _ _:
      x

# ---- streaming transposed conv --------------------------------------------

# output frame u: r = u mod s, q = u/s; y_u = b + sum_j W[r,j] . x[q-j]
# phase region = J blocks of (OC x IC) rows, phases contiguous.
def tconv.buf.frame(+ds: Nat, +dj: Nat, +dT: Nat, +dout: Nat, +dCi: Nat,
  +at: U32, +rb: U32, +bs: Bytes(), b: Array<F32>, +s: U32, x: Array<F32>,
  +u: U32) -> Array<F32>:
  +r = U32.mod(u, s)
  +q = U32.div((u - r : U32), s)
  +ph = (at + (r * (rb * ((1 << dout : U32) * (1 << dj : U32) : U32) : U32) : U32) : U32)
  K.vadd(b, wbs.taps(dj, 0, dT, dCi, dout, rb, ph, bs, x, q, (1 : U32)))

def tconv.buf.chunk(dTo: Nat, +ds: Nat, +dj: Nat, +dT: Nat, +dout: Nat,
  +dCi: Nat, +at: U32, +rb: U32, +bs: Bytes(), b: Array<F32>, +s: U32,
  x: Array<F32>, +u0: U32) -> Array<F32>:
  match dTo x:
    case 0n _:
      tconv.buf.frame(ds, dj, dT, dout, dCi, at, rb, bs, b, s, x, u0)
    case 1n+p0 ANode{xl, xr}:
      +p = p0
      +h = (1 << p : U32)
      conv.buf.tri(
        bb => xx => tconv.buf.chunk(p, ds, dj, dT, dout, dCi, at, rb, bs, bb,
          s, xx, u0),
        bj => xj => tconv.buf.chunk(p, ds, dj, dT, dout, dCi, at, rb, bs, bj,
          s, xj, (u0 + h : U32)),
        Array.fork(F32, b), Array.fork(F32, x))
    case _ _:
      x

# pack loader: whole blob into one Bytes buffer (no byte-list lane)
def wbs.close(got: File & Bytes()) -> IO(Bytes()):
  (f, bs) = got
  do IO<Bytes()>:
    File.close(f)
    IO.pure(Bytes(), bs)

def wbs.load(+path: String, +n: U32) -> IO(Bytes()):
  do IO<Bytes()>:
    f : File <- IO.try(File, File.open(path, "r"))
    got : File & Bytes() <- I.io.buf.read(f, n)
    wbs.close(got)

# ---- assembled decoder over offsets ---------------------------------------
# Offset bundles mirror dac_decode's weight bundles:
#   SndO = (a_off, ib_off)  CvO = (w_off, b_off)
#   ResO = SndO & CvO & SndO & CvO   BlkO = SndO & CvO & ResO & ResO & ResO

def dec.res.buf.go(+dT: Nat, +dC: Nat, +dk: Nat, +dil: U32, +rb: U32,
  ru: (U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32),
  +bs: Bytes(), xx: Array<F32> & Array<F32>) -> Array<F32>:
  ((a1o, ib1o), (c1o, c1bo), (a2o, ib2o), (c2o, c2bo)) = ru
  (xs, xp) = xx
  K.vadd(xs, conv.buf.chunk(dT, 0n, dT, dC, dC, c2o, rb, bs,
    wbs.vec(dC, c2bo, bs), (1 : U32), (1 : U32),
    D.snake(dT, dC,
      conv.buf.chunk(dT, dk, dT, dC, dC, c1o, rb, bs,
        wbs.vec(dC, c1bo, bs), (1 : U32), dil,
        D.snake(dT, dC, xp, wbs.vec(dC, a1o, bs), wbs.vec(dC, ib1o, bs)),
        (0 : U32)),
      wbs.vec(dC, a2o, bs), wbs.vec(dC, ib2o, bs)), (0 : U32)))

def dec.res.buf(+dT: Nat, +dC: Nat, +dk: Nat, +dil: U32, +rb: U32,
  ru: (U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32),
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  dec.res.buf.go(dT, dC, dk, dil, rb, ru, bs, Array.fork(F32, x))

def dec.blk.ru.buf(+dT: Nat, +dC: Nat, +dk: Nat, +rb: U32,
  r0: (U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32),
  r1: (U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32),
  r2: (U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32),
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  z0 = dec.res.buf(dT, dC, dk, (1 : U32), rb, r0, bs, x)
  z1 = dec.res.buf(dT, dC, dk, (3 : U32), rb, r1, bs, z0)
  dec.res.buf(dT, dC, dk, (9 : U32), rb, r2, bs, z1)

def dec.blk.buf(+dTo: Nat, +dTi: Nat, +dCi: Nat, +ds: Nat, +dj: Nat,
  +dout: Nat, +dk: Nat, +s: U32, bw: (U32 & U32) & (U32 & U32) &
  ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
  ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
  ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)),
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  ((sao, sibo), (tco, tcbo), ru0, ru1, ru2) = bw
  y0 = D.snake(dTi, dCi, x, wbs.vec(dCi, sao, bs), wbs.vec(dCi, sibo, bs))
  y1 = tconv.buf.chunk(dTo, ds, dj, dTi, dout, dCi, tco, (4 << dCi : U32), bs,
    wbs.vec(dout, tcbo, bs), s, y0, (0 : U32))
  dec.blk.ru.buf(dTo, dout, dk, (4 << dout : U32), ru0, ru1, ru2, bs, y1)

def dec.decode.buf(+dT0: Nat, +dCi0: Nat, +dk: Nat, +ds0: Nat, +ds1: Nat,
  +ds2: Nat, +ds3: Nat, +dj: Nat, +dc1: Nat, +dc2: Nat, +dc3: Nat,
  +dc4: Nat, +dc5: Nat, pre: (U32 & U32),
  b0: (U32 & U32) & (U32 & U32) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)),
  b1: (U32 & U32) & (U32 & U32) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)),
  b2: (U32 & U32) & (U32 & U32) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)),
  b3: (U32 & U32) & (U32 & U32) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)) &
    ((U32 & U32) & (U32 & U32) & (U32 & U32) & (U32 & U32)),
  post: (U32 & U32), tail: (U32 & U32), +bs: Bytes(),
  x: Array<F32>) -> Array<F32>:
  (pw, pb) = pre
  (pa, pib) = post
  (tw, tb) = tail
  y0 = conv.buf.chunk(dT0, dk, dT0, dc1, dCi0, pw, (4 << dCi0 : U32), bs,
    wbs.vec(dc1, pb, bs), (1 : U32), (1 : U32), x, (0 : U32))
  y1 = dec.blk.buf(Nat.add(dT0, 3n), dT0, dc1, ds0, dj, dc2, dk, (8 : U32),
    b0, bs, y0)
  y2 = dec.blk.buf(Nat.add(dT0, 6n), Nat.add(dT0, 3n), dc2, ds1, dj, dc3,
    dk, (5 : U32), b1, bs, y1)
  y3 = dec.blk.buf(Nat.add(dT0, 8n), Nat.add(dT0, 6n), dc3, ds2, dj, dc4,
    dk, (4 : U32), b2, bs, y2)
  +dT4 = Nat.add(dT0, 9n)
  y4 = dec.blk.buf(dT4, Nat.add(dT0, 8n), dc4, ds3, dj, dc5, dk, (3 : U32),
    b3, bs, y3)
  y5 = D.snake(dT4, dc5, y4, wbs.vec(dc5, pa, bs), wbs.vec(dc5, pib, bs))
  conv.buf.chunk(dT4, dk, dT4, 0n, dc5, tw, (4 << dc5 : U32), bs,
    wbs.vec(0n, tb, bs), (1 : U32), (1 : U32), y5, (0 : U32))
