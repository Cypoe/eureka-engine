# dac_gguf.bend: the DAC decoder reading a GGUF byte-for-byte. Conv and
# conv_t weights are F16 (K,IC,OC) / (IC,OC,K) in the file — for one tap
# that is an (IC x OC) block, which is the TRANSPOSE of the (OC x IC)
# matrix the conv math wants, so the dot walks columns strided instead of
# a contiguous row: y[oc] = sum_ic W[ic][oc] * x[ic], element ic of row oc
# at base + oc*2 + ic*(OC*2). flat.bend's q8.f16 does the half->float
# conversion; biases and snake params are plain F32 regions (wbs.vec).
import Base
import ./ops.bend as K
import ./order.bend as O
import ./io.bend as I
import ./dac.bend as D
import ./dac_stream.bend as DS

# half -> float, as flat.bend's q8.f16 (that file needs the GPU-build's
# Array.peek_f32 patch, so the conversion is inlined here)
def f16.of(+h: U32) -> F32:
  +e = ((h >> 10n) .&. 31 : U32)
  +m = (h .&. 1023 : U32)
  +s = (((h >> 15n) : U32) << 31n : U32)
  +p = ((Bool.pick(U32, U32.is_eq(e, 0), 1, e) + 102 : U32) << 23n : U32)
  +mag = (U32.to_f32(Bool.pick(U32, U32.is_eq(e, 0), m, (m + 1024 : U32)))
    * K.f32_from_bits(p) : F32)
  K.f32_from_bits(Bool.pick(U32, U32.is_eq(e, 31),
    ((s .|. 2139095040 : U32) .|. (m << 13n : U32) : U32),
    (F32.bits(mag) .|. s : U32)))

# one F32 from the f16 halfword at byte off (any alignment)
def f16.at(+wb: Bytes(), +off: U32) -> F32:
  +w = Bytes.word_le(wb, U32.to_nat((off .&. 4294967292 : U32)))
  f16.of(Bool.pick(U32, U32.is_eq((off .&. 2 : U32), 0),
    (w .&. 65535 : U32), (w >> 16n : U32)))

# four columns of one row at element stride st, as dot_buf's leaf/fin
def f16t.fin(+wb: Bytes(), +r: U32, +st: U32,
  got: Array<F32> & (F32 & (F32 & (F32 & F32)))) -> F32 & Array<F32>:
  (x, (w, (v, (u, t)))) = got
  ((((f16.at(wb, r) * w : F32) +
      (f16.at(wb, (r + st : U32)) * v : F32) : F32) +
    ((f16.at(wb, (r + (st * 2 : U32) : U32)) * u : F32) +
      (f16.at(wb, (r + (st * 3 : U32) : U32)) * t : F32) : F32) : F32), x)

def f16t.zero(got: Array<F32> & (F32 & (F32 & (F32 & F32)))) -> F32 & Array<F32>:
  (x, q) = got
  (0.0, x)

def f16t.leaf(in_row: Bool, +wb: Bytes(), +r: U32, +st: U32,
  x: Array<F32>, +i: U32) -> F32 & Array<F32>:
  match in_row:
    case True{}:
      f16t.fin(wb, r, st, Array.get4(F32, x, i))
    case False{}:
      f16t.zero(Array.get4(F32, x, i))

def f16t.dot.join(a: F32, got: F32 & Array<F32>) -> F32 & Array<F32>:
  (b, x) = got
  ((a + b : F32), x)

def f16t.dot.right(k: Array<F32> -> F32 & Array<F32>,
  got: F32 & Array<F32>) -> F32 & Array<F32>:
  (a, x) = got
  f16t.dot.join(a, k(x))

# row dot over cols elements, element i at r + i*st (the K.dot_buf order)
def f16t.dot(d: Nat, +i: U32, +cols: U32, +r: U32, +st: U32,
  +wb: Bytes(), x: Array<F32>) -> F32 & Array<F32>:
  match d:
    case 0n:
      f16t.leaf((i < cols : U32), wb, (r + (i * st : U32) : U32), st, x, i)
    case 1n+p0:
      +p = p0
      f16t.dot.right(
        x2 => f16t.dot(p, (i + (4 << p : U32) : U32), cols, r, st, wb, x2),
        f16t.dot(p, i, cols, r, st, wb, x))

def f16t.row.bad(got: Array<F32> & (F32 & (F32 & (F32 & F32)))) -> F32:
  (x, q) = got
  K.fst((0.0, x))

def f16t.row(valid: Bool, +dCi: Nat, +wb: Bytes(), x: Array<F32>,
  +r: U32, +st: U32, +c: U32) -> F32:
  match valid:
    case True{}:
      K.fst(f16t.dot(Nat.sub(dCi, 2n), 0, c, r, st, wb, x))
    case False{}:
      f16t.row.bad(Array.get4(F32, x, 0))

# the 2^dout rows at `at`; row i0's elements stride st bytes, row bases
# stride rst bytes; only oc < n are real file rows
def f16t.gemv.go(d: Nat, +dCi: Nat, +rst: U32, +st: U32, +c: U32,
  +n: U32, +at: U32, +bs: Bytes(), x: Array<F32>, +i0: U32) -> Array<F32>:
  match d:
    case 0n:
      ALeaf{f16t.row((i0 < n : U32), dCi, bs, x, at, st, c)}
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      DS.wbs.gemv.tr(
        xa => f16t.gemv.go(p, dCi, rst, st, c, n, at, bs, xa, i0),
        xb => f16t.gemv.go(p, dCi, rst, st, c, n,
          (at + (h * rst : U32) : U32), bs, xb, (i0 + h : U32)),
        Array.fork(F32, x))

def f16t.gemv(+dout: Nat, +dCi: Nat, +rst: U32, +st: U32, +c: U32,
  +n: U32, +at: U32, +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  f16t.gemv.go(dout, dCi, rst, st, c, n, at, bs, x, 0)

# ---- strided-tap convs over raw f16 rows -------------------------------
# tap k's dot base is at + (kb + k*ks)*2 bytes; conv: kb=0 ks=1 st=K*2
# rst=IC*K*2;  conv_t: kb=phase ks=stride st=OC*K*2 rst=K*2

def conv.f16t.tap.go(ok: Bool, +dT: Nat, +dCi: Nat, +dout: Nat, +rst: U32,
  +st: U32, +c: U32, +n: U32, +at: U32, +bs: Bytes(), x: Array<F32>,
  +src: U32) -> Array<F32>:
  match ok:
    case True{}:
      f16t.gemv(dout, dCi, rst, st, c, n, at, bs, D.sub(dT, x, src))
    case False{}:
      D.zerov(dout)

def conv.f16t.tap(+dT: Nat, +dCi: Nat, +dout: Nat, +rst: U32, +st: U32,
  +c: U32, +n: U32, +at: U32, +bs: Bytes(), x: Array<F32>, +anchor: U32,
  +k: U32, +kb: U32, +ks: U32, +dil: U32, +nk: U32, +rev: Bool) -> Array<F32>:
  +lag = (k * dil : U32)
  +wk = Bool.pick(U32, rev, ((nk - 1 - k) : U32), (k : U32))
  conv.f16t.tap.go(Bool.and((lag <= anchor : U32), (k < nk : U32)),
    dT, dCi, dout, rst, st, c, n,
    (at + ((kb + (wk * ks : U32)) * 2 : U32) : U32), bs, x,
    (anchor - lag : U32))

def conv.f16t.taps(dk: Nat, +k0: U32, +dT: Nat, +dCi: Nat, +dout: Nat,
  +rst: U32, +st: U32, +c: U32, +n: U32, +at: U32, +bs: Bytes(),
  x: Array<F32>, +anchor: U32, +kb: U32, +ks: U32, +dil: U32,
  +nk: U32, +rev: Bool) -> Array<F32>:
  match dk:
    case 0n:
      conv.f16t.tap(dT, dCi, dout, rst, st, c, n, at, bs, x, anchor, k0,
        kb, ks, dil, nk, rev)
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      DS.wbs.taps.pair(
        xa => conv.f16t.taps(p, k0, dT, dCi, dout, rst, st, c, n, at, bs,
          xa, anchor, kb, ks, dil, nk, rev),
        xb => conv.f16t.taps(p, (k0 + h : U32), dT, dCi, dout, rst, st, c,
          n, at, bs, xb, anchor, kb, ks, dil, nk, rev),
        Array.fork(F32, x))

def conv.f16t.frame(+dk: Nat, +dT: Nat, +dout: Nat, +dCi: Nat, +at: U32,
  +c: U32, +n: U32, +bs: Bytes(), b: Array<F32>, +dil: U32, x: Array<F32>,
  +t: U32, +nk: U32) -> Array<F32>:
  K.vadd(b, conv.f16t.taps(dk, 0, dT, dCi, dout,
    ((c * nk : U32) * 2 : U32), (nk * 2 : U32), c, n, at, bs, x, t,
    (0 : U32), (1 : U32), dil, nk, True{}))

def conv.f16t.chunk(dTo: Nat, +dk: Nat, +dT: Nat, +dout: Nat, +dCi: Nat,
  +at: U32, +c: U32, +n: U32, +bs: Bytes(), b: Array<F32>, +s: U32,
  +dil: U32, x: Array<F32>, +t0: U32, +nk: U32) -> Array<F32>:
  match dTo:
    case 0n:
      conv.f16t.frame(dk, dT, dout, dCi, at, c, n, bs, b, dil, x,
        (t0 * s : U32), nk)
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      DS.conv.buf.tri(
        bb => xx => conv.f16t.chunk(p, dk, dT, dout, dCi, at, c, n, bs, bb,
          s, dil, xx, t0, nk),
        bj => xj => conv.f16t.chunk(p, dk, dT, dout, dCi, at, c, n, bs, bj,
          s, dil, xj, (t0 + h : U32), nk),
        Array.fork(F32, b), Array.fork(F32, x))

# ---- conv_t over raw (IC,OC,K) f16: st = OC*K*2, rst = K*2 ------------
# output frame u: phase r = u%s, source q = u/s, tap j reads x[q-j]
# against kernel tap k_src = r + j*s at byte +k_src*2

def tconv.f16t.frame(+ds: Nat, +dj: Nat, +dT: Nat, +dout: Nat, +dCi: Nat,
  +at: U32, +c: U32, +n: U32, +bs: Bytes(), b: Array<F32>, +s: U32,
  x: Array<F32>, +u: U32) -> Array<F32>:
  +r = U32.mod(u, s)
  +q = U32.div((u - r : U32), s)
  +j = (1 << dj : U32)
  K.vadd(b, conv.f16t.taps(dj, 0, dT, dCi, dout,
    ((j * s : U32) * 2 : U32), (((n * j : U32) * s : U32) * 2 : U32),
    c, n, at, bs, x, q, r, s, (1 : U32), j, False{}))

def tconv.f16t.chunk(dTo: Nat, +ds: Nat, +dj: Nat, +dT: Nat, +dout: Nat,
  +dCi: Nat, +at: U32, +c: U32, +n: U32, +bs: Bytes(), b: Array<F32>,
  +s: U32, x: Array<F32>, +u0: U32) -> Array<F32>:
  match dTo:
    case 0n:
      tconv.f16t.frame(ds, dj, dT, dout, dCi, at, c, n, bs, b, s, x, u0)
    case 1n+p0:
      +p = p0
      +h = (1 << p : U32)
      DS.conv.buf.tri(
        bb => xx => tconv.f16t.chunk(p, ds, dj, dT, dout, dCi, at, c, n,
          bs, bb, s, xx, u0),
        bj => xj => tconv.f16t.chunk(p, ds, dj, dT, dout, dCi, at, c, n,
          bs, bj, s, xj, (u0 + h : U32)),
        Array.fork(F32, b), Array.fork(F32, x))

# a tensor's region of the GGUF as Bytes (skip reads forward, never lists)
def gg.load_at(+path: String, +off: U32, +n: U32) -> IO(Bytes()):
  do IO<Bytes()>:
    f0 : File <- IO.try(File, File.open(path, "r"))
    f : File <- I.io.buf.skip(U32.to_nat(off), U32.to_nat(off), f0)
    got : File & Bytes() <- I.io.buf.read(f, n)
    DS.wbs.close(got)

# ---- assembled decoder, whole-file Bytes + (off, ic, oc) triples ------
# CvO = (w_off, b_off, ic, oc)   SndO = (a_off, ib_off)

def gg.ib1(b: F32) -> F32:
  (1.0 / (K.exp32(b) + 0.000000001 : F32) : F32)

def gg.a(+d: Nat, +at: U32, +bs: Bytes()) -> Array<F32>:
  K.expmap(DS.wbs.vec(d, at, bs))

def gg.ib(+d: Nat, +at: U32, +bs: Bytes()) -> Array<F32>:
  Array.map(~F32, ~F32, ~gg.ib1, DS.wbs.vec(d, at, bs))

def dec.res.gg.go(+dT: Nat, +dC: Nat, +dk: Nat, +dil: U32,
  ru: (U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
    (U32 & U32 & U32 & U32),
  +bs: Bytes(), xx: Array<F32> & Array<F32>) -> Array<F32>:
  ((a1o, ib1o), (c1o, c1b, c1i, c1n), (a2o, ib2o), (c2o, c2b, c2i, c2n)) = ru
  (xs, xp) = xx
  K.vadd(xs, conv.f16t.chunk(dT, 0n, dT, dC, dC, c2o, c2i, c2n, bs,
    DS.wbs.vec(dC, c2b, bs), (1 : U32), (1 : U32),
    D.snake(dT, dC,
      conv.f16t.chunk(dT, dk, dT, dC, dC, c1o, c1i, c1n, bs,
        DS.wbs.vec(dC, c1b, bs), (1 : U32), dil,
        D.snake(dT, dC, xp, gg.a(dC, a1o, bs), gg.ib(dC, ib1o, bs)),
        (0 : U32), (7 : U32)),
      gg.a(dC, a2o, bs), gg.ib(dC, ib2o, bs)), (0 : U32),
    (1 : U32)))

def dec.res.gg(+dT: Nat, +dC: Nat, +dk: Nat, +dil: U32,
  ru: (U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
    (U32 & U32 & U32 & U32),
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  dec.res.gg.go(dT, dC, dk, dil, ru, bs, Array.fork(F32, x))

def dec.blk.ru.gg(+dT: Nat, +dC: Nat, +dk: Nat,
  r0: (U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
    (U32 & U32 & U32 & U32),
  r1: (U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
    (U32 & U32 & U32 & U32),
  r2: (U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
    (U32 & U32 & U32 & U32),
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  z0 = dec.res.gg(dT, dC, dk, (1 : U32), r0, bs, x)
  z1 = dec.res.gg(dT, dC, dk, (3 : U32), r1, bs, z0)
  dec.res.gg(dT, dC, dk, (9 : U32), r2, bs, z1)

def dec.blk.gg(+dTo: Nat, +dTi: Nat, +dCi: Nat, +ds: Nat, +dj: Nat,
  +dout: Nat, +dk: Nat, +s: U32,
  bw: (U32 & U32) & (U32 & U32 & U32 & U32) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)),
  +bs: Bytes(), x: Array<F32>) -> Array<F32>:
  ((sao, sibo), (tco, tcbo, tci, tcn), ru0, ru1, ru2) = bw
  y0 = D.snake(dTi, dCi, x, gg.a(dCi, sao, bs), gg.ib(dCi, sibo, bs))
  y1 = tconv.f16t.chunk(dTo, ds, dj, dTi, dout, dCi, tco, tci, tcn, bs,
    DS.wbs.vec(dout, tcbo, bs), s, y0, (0 : U32))
  dec.blk.ru.gg(dTo, dout, dk, ru0, ru1, ru2, bs, y1)

def dec.decode.gg(+dT0: Nat, +dCi0: Nat, +dk: Nat, +ds0: Nat, +ds1: Nat,
  +ds2: Nat, +ds3: Nat, +dj: Nat, +dc1: Nat, +dc2: Nat, +dc3: Nat,
  +dc4: Nat, +dc5: Nat,
  pre: U32 & U32 & U32 & U32,
  b0: (U32 & U32) & (U32 & U32 & U32 & U32) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)),
  b1: (U32 & U32) & (U32 & U32 & U32 & U32) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)),
  b2: (U32 & U32) & (U32 & U32 & U32 & U32) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)),
  b3: (U32 & U32) & (U32 & U32 & U32 & U32) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)) &
    ((U32 & U32) & (U32 & U32 & U32 & U32) & (U32 & U32) &
      (U32 & U32 & U32 & U32)),
  post: U32 & U32, tail: U32 & U32 & U32 & U32, +bs: Bytes(),
  x: Array<F32>) -> Array<F32>:
  (pw, pb, pic, pon) = pre
  (pa, pib) = post
  (tw, tb, tic, ton) = tail
  y0 = conv.f16t.chunk(dT0, dk, dT0, dc1, dCi0, pw, pic, pon, bs,
    DS.wbs.vec(dc1, pb, bs), (1 : U32), (1 : U32), x, (0 : U32),
    (7 : U32))
  y1 = dec.blk.gg(Nat.add(dT0, 3n), dT0, dc1, ds0, dj, dc2, dk, (8 : U32),
    b0, bs, y0)
  y2 = dec.blk.gg(Nat.add(dT0, 6n), Nat.add(dT0, 3n), dc2, ds1, dj, dc3,
    dk, (5 : U32), b1, bs, y1)
  y3 = dec.blk.gg(Nat.add(dT0, 8n), Nat.add(dT0, 6n), dc3, ds2, dj, dc4,
    dk, (4 : U32), b2, bs, y2)
  +dT4 = Nat.add(dT0, 9n)
  y4 = dec.blk.gg(dT4, Nat.add(dT0, 8n), dc4, ds3, dj, dc5, dk, (3 : U32),
    b3, bs, y3)
  y5 = D.snake(dT4, dc5, y4, gg.a(dc5, pa, bs), gg.ib(dc5, pib, bs))
  conv.f16t.chunk(dT4, dk, dT4, 0n, dc5, tw, tic, ton, bs,
    DS.wbs.vec(0n, tb, bs), (1 : U32), (1 : U32), y5, (0 : U32),
    (7 : U32))
