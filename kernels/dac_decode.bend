# dac_decode.bend: the Qwen3-TTS DAC acoustic decoder assembled from
# dac.bend ops. Mirrors dac_decoder_forward in qwentts.cpp:
#   x [T,1024] -> conv_pre k7 -> 4x (snake -> conv_t -> 3 res units,
#   dil 1/3/9) -> snake_post -> conv_post k7 -> [T*480, 1]
# Weight bundles ride nested pairs:
#   Snd  = (a, ib)                SnakeBeta params
#   CvW  = (w, b)                 conv or conv_t weights
#   ResW = (Snd, CvW, Snd, CvW)   act1, conv1, act2, conv2
#   BlkW = (Snd, CvW, ResW, ResW, ResW)
import Base
import ./ops.bend as K
import ./dac.bend as D

def Snd() -> Type:
  Array<F32> & Array<F32>

def CvW() -> Type:
  Array<F32> & Array<F32>

def ResW() -> Type:
  Snd & CvW & Snd & CvW

def BlkW() -> Type:
  Snd & CvW & ResW & ResW & ResW

# residual unit: skip + conv2(k=1)(snake2(conv1(k,dil)(snake1(x))))
def dec.res.go(+dT: Nat, +dC: Nat, +dk: Nat, +dil: U32, ru: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)),
  xx: Array<F32> & Array<F32>) -> Array<F32>:
  ((sa1, ib1), ((c1w, c1b), ((sa2, ib2), (c2w, c2b)))) = ru
  (xs, xp) = xx
  K.vadd(xs, D.conv.chunk(dT, 0n, dC, dT, c2w, c2b, (1 : U32), (1 : U32),
    D.snake(dT, dC,
      D.conv.chunk(dT, dk, dC, dT, c1w, c1b, (1 : U32), dil,
        D.snake(dT, dC, xp, sa1, ib1), (0 : U32)),
      sa2, ib2), (0 : U32)))

def dec.res(+dT: Nat, +dC: Nat, +dk: Nat, +dil: U32, ru: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)),
  x: Array<F32>) -> Array<F32>:
  dec.res.go(dT, dC, dk, dil, ru, Array.fork(F32, x))

# the three res units at dilations 1 / 3 / 9 (fixed by the architecture)
def dec.blk.ru(+dT: Nat, +dC: Nat, +dk: Nat, r0: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)), r1: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)), r2: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)),
  x: Array<F32>) -> Array<F32>:
  z0 = dec.res(dT, dC, dk, (1 : U32), r0, x)
  z1 = dec.res(dT, dC, dk, (3 : U32), r1, z0)
  dec.res(dT, dC, dk, (9 : U32), r2, z1)

# decoder block: snake1 -> conv_t(s) -> res(dil) x3, at the new rate dTo
def dec.blk(+dTo: Nat, +dTi: Nat, +dCi: Nat, +ds: Nat, +dj: Nat,
  +dout: Nat, +dk: Nat, +s: U32, bw: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>))),
  x: Array<F32>) -> Array<F32>:
  ((sa, ib), (tcw, tcb), ru0, ru1, ru2) = bw
  y0 = D.snake(dTi, dCi, x, sa, ib)
  y1 = D.tconv.chunk(dTo, ds, dj, dout, dTi, tcw, tcb, s, y0, (0 : U32))
  dec.blk.ru(dTo, dout, dk, ru0, ru1, ru2, y1)

# full decoder: x [2^dT0, 2^dCi0] T-major -> [2^(dT0+10), 1] audio.
# tconvs add +3/+3/+2/+2 to the frame depth (s = 8/5/4/3);
# channel depths dc1..dc5 = 2048/1024/512/256/128-padded trees.
def dec.decode(+dT0: Nat, +dCi0: Nat, +dk: Nat, +ds0: Nat, +ds1: Nat,
  +ds2: Nat, +ds3: Nat, +dj: Nat, +dc1: Nat, +dc2: Nat, +dc3: Nat,
  +dc4: Nat, +dc5: Nat, pre: (Array<F32> & Array<F32>), b0: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>))), b1: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>))), b2: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>))), b3: ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>)) & ((Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>) & (Array<F32> & Array<F32>))),
  post: (Array<F32> & Array<F32>), tail: (Array<F32> & Array<F32>), x: Array<F32>) -> Array<F32>:
  (pw, pb) = pre
  (pa, pib) = post
  (tw, tb) = tail
  y0 = D.conv.chunk(dT0, dk, dc1, dT0, pw, pb, (1 : U32), (1 : U32), x, (0 : U32))
  y1 = dec.blk(Nat.add(dT0, 3n), dT0, dc1, ds0, dj, dc2, dk, (8 : U32), b0, y0)
  y2 = dec.blk(Nat.add(dT0, 6n), Nat.add(dT0, 3n), dc2, ds1, dj, dc3, dk,
    (5 : U32), b1, y1)
  y3 = dec.blk(Nat.add(dT0, 8n), Nat.add(dT0, 6n), dc3, ds2, dj, dc4, dk,
    (4 : U32), b2, y2)
  +dT4 = Nat.add(dT0, 10n)
  y4 = dec.blk(dT4, Nat.add(dT0, 8n), dc4, ds3, dj, dc5, dk, (3 : U32), b3, y3)
  y5 = D.snake(dT4, dc5, y4, pa, pib)
  D.conv.chunk(dT4, dk, 0n, dT4, tw, tb, (1 : U32), (1 : U32), y5, (0 : U32))
