# dac_test <op> <files...> <dims...>: oracle driver for the codec ops in dac.bend.
#
#   dac_test 1 <x.bin> <w.bin> <b.bin> <dTo> <dk> <dout> <dIn> <dTi> <s> <dil>
#     conv: x [2^dTi frames, 2^dIn ch] T-major; w tap-major [2^dk, 2^dout, 2^dIn];
#     b [2^dout]. Emits [2^dTo, 2^dout] T-major bits.
#   dac_test 2 <x.bin> <w.bin> <b.bin> <dTo> <ds> <dj> <dout> <dIn> <dTi> <s>
#     tconv: w [2^ds phases, 2^dj taps, 2^dout, 2^dIn]; x [2^dTi frames, 2^dIn];
#     emits 2^dTo OUTPUT frames of 2^dout channels.
#   dac_test 3 <x.bin> <a.bin> <ib.bin> <dT> <dC>
#   dac_test 4 <x.bin> <d>
#   dac_test 5 <x.bin> <w.bin> <b.bin> <dT> <dC>   (ln, eps = 1e-5)
import Base
import ./ops.bend as K
import ./io.bend as I
import ./dac.bend as D

def emit_chunk(+dF: Nat, +dC: Nat, a: Array<F32>) -> IO(Unit):
  I.io.emit_vec(U32.to_nat((1 << Nat.add(dF, dC) : U32)), a)

def run.conv(xp: String, wp: String, bp: String, +dTo: U32, +dk: U32, +dout: U32,
  +dIn: U32, +dTi: U32, +s: U32, +dil: U32) -> IO(Unit):
  do IO<Unit>:
    +dto : Nat = U32.to_nat(dTo)
    +doutn : Nat = U32.to_nat(dout)
    +din : Nat = U32.to_nat(dIn)
    x : Array<F32> <- I.io.load(xp, Nat.add(U32.to_nat(dTi), din), 0.0)
    w : Array<F32> <- I.io.load(wp, Nat.add(U32.to_nat(dk), Nat.add(doutn, din)), 0.0)
    b : Array<F32> <- I.io.load(bp, doutn, 0.0)
    emit_chunk(dto, doutn,
      D.conv.chunk(dto, U32.to_nat(dk), doutn, U32.to_nat(dTi), w, b, s, dil, x, 0))

def run.tconv(xp: String, wp: String, bp: String, +dTo: U32, +ds: U32, +dj: U32,
  +dout: U32, +dIn: U32, +dTi: U32, +s: U32) -> IO(Unit):
  do IO<Unit>:
    +dto : Nat = U32.to_nat(dTo)
    +doutn : Nat = U32.to_nat(dout)
    +din : Nat = U32.to_nat(dIn)
    x : Array<F32> <- I.io.load(xp, Nat.add(U32.to_nat(dTi), din), 0.0)
    w : Array<F32> <- I.io.load(wp,
      Nat.add(U32.to_nat(ds), Nat.add(U32.to_nat(dj), Nat.add(doutn, din))), 0.0)
    b : Array<F32> <- I.io.load(bp, doutn, 0.0)
    emit_chunk(dto, doutn,
      D.tconv.chunk(dto, U32.to_nat(ds), U32.to_nat(dj), doutn, U32.to_nat(dTi), w, b, s, x, 0))

def run.snake(xp: String, ap: String, bp: String, +dT: U32, +dC: U32) -> IO(Unit):
  do IO<Unit>:
    +dt : Nat = U32.to_nat(dT)
    +dc : Nat = U32.to_nat(dC)
    x : Array<F32> <- I.io.load(xp, Nat.add(dt, dc), 0.0)
    a : Array<F32> <- I.io.load(ap, dc, 0.0)
    b : Array<F32> <- I.io.load(bp, dc, 0.0)
    emit_chunk(dt, dc, D.snake(dt, dc, x, a, b))

def run.elu(xp: String, +d: U32) -> IO(Unit):
  do IO<Unit>:
    +dn : Nat = U32.to_nat(d)
    x : Array<F32> <- I.io.load(xp, dn, 0.0)
    I.io.emit_vec(U32.to_nat((1 << dn : U32)), D.elu(x))

def run.ln(xp: String, wp: String, bp: String, +dT: U32, +dC: U32) -> IO(Unit):
  do IO<Unit>:
    +dt : Nat = U32.to_nat(dT)
    +dc : Nat = U32.to_nat(dC)
    x : Array<F32> <- I.io.load(xp, Nat.add(dt, dc), 0.0)
    w : Array<F32> <- I.io.load(wp, dc, 0.0)
    b : Array<F32> <- I.io.load(bp, dc, 0.0)
    emit_chunk(dt, dc,
      D.layernorm.t(dt, dc, x, w, b,
        F32.from_nat(U32.to_nat((1 << dc : U32))), 0.00001))

# arg-shape dispatch (numeric op avoids string matching)
def go.conv(xp: String, wp: String, bp: String, ns: List<String>) -> IO(Unit):
  match ns:
    case Con{a, Con{b, Con{c, Con{d, Con{e, Con{f, Con{g, Nil{}}}}}}}}:
      do IO<Unit>:
        n1 : U32 <- I.io.u32(a)
        n2 : U32 <- I.io.u32(b)
        n3 : U32 <- I.io.u32(c)
        n4 : U32 <- I.io.u32(d)
        n5 : U32 <- I.io.u32(e)
        n6 : U32 <- I.io.u32(f)
        n7 : U32 <- I.io.u32(g)
        run.conv(xp, wp, bp, n1, n2, n3, n4, n5, n6, n7)
    case _:
      IO.die(Unit, 2, "usage: dac_test 1 <x> <w> <b> <dTo> <dk> <dout> <dIn> <dTi> <s> <dil>")

def go.tconv(xp: String, wp: String, bp: String, ns: List<String>) -> IO(Unit):
  match ns:
    case Con{a, Con{b, Con{c, Con{d, Con{e, Con{f, Con{g, Nil{}}}}}}}}:
      do IO<Unit>:
        n1 : U32 <- I.io.u32(a)
        n2 : U32 <- I.io.u32(b)
        n3 : U32 <- I.io.u32(c)
        n4 : U32 <- I.io.u32(d)
        n5 : U32 <- I.io.u32(e)
        n6 : U32 <- I.io.u32(f)
        n7 : U32 <- I.io.u32(g)
        run.tconv(xp, wp, bp, n1, n2, n3, n4, n5, n6, n7)
    case _:
      IO.die(Unit, 2, "usage: dac_test 2 <x> <w> <b> <dTo> <ds> <dj> <dout> <dIn> <dTi> <s>")

def go.snake(xp: String, ap: String, bp: String, ns: List<String>) -> IO(Unit):
  match ns:
    case Con{a, Con{b, Nil{}}}:
      do IO<Unit>:
        n1 : U32 <- I.io.u32(a)
        n2 : U32 <- I.io.u32(b)
        run.snake(xp, ap, bp, n1, n2)
    case _:
      IO.die(Unit, 2, "usage: dac_test 3 <x> <a> <ib> <dT> <dC>")

def go.ln(xp: String, wp: String, bp: String, ns: List<String>) -> IO(Unit):
  match ns:
    case Con{a, Con{b, Nil{}}}:
      do IO<Unit>:
        n1 : U32 <- I.io.u32(a)
        n2 : U32 <- I.io.u32(b)
        run.ln(xp, wp, bp, n1, n2)
    case _:
      IO.die(Unit, 2, "usage: dac_test 5 <x> <w> <b> <dT> <dC>")

# op 6: emit the subtree sub(dT, x, i) — direct indexing probe
def run.sub(xp: String, +dF: U32, +dC: U32, +i: U32) -> IO(Unit):
  do IO<Unit>:
    +df : Nat = U32.to_nat(dF)
    +dc : Nat = U32.to_nat(dC)
    x : Array<F32> <- I.io.load(xp, Nat.add(df, dc), 0.0)
    emit_chunk(0n, dc, D.sub(df, x, i))

def go.sub(xp: String, ns: List<String>) -> IO(Unit):
  match ns:
    case Con{a, Con{b, Con{c, Nil{}}}}:
      do IO<Unit>:
        n1 : U32 <- I.io.u32(a)
        n2 : U32 <- I.io.u32(b)
        n3 : U32 <- I.io.u32(c)
        run.sub(xp, n1, n2, n3)
    case _:
      IO.die(Unit, 2, "usage: dac_test 6 <x> <dT> <dC> <i>")

# op 7: emit probe.anchors leaf values — no files needed
def run.anchors(+dTo: U32, +s: U32) -> IO(Unit):
  do IO<Unit>:
    +d : Nat = U32.to_nat(dTo)
    I.io.emit_vec(U32.to_nat((1 << d : U32)),
      D.probe.anchors2(d, s, 0))

def go.anchors(ns: List<String>) -> IO(Unit):
  match ns:
    case Con{a, Con{b, Nil{}}}:
      do IO<Unit>:
        n1 : U32 <- I.io.u32(a)
        n2 : U32 <- I.io.u32(b)
        run.anchors(n1, n2)
    case _:
      IO.die(Unit, 2, "usage: dac_test 7 <dTo> <s>")

# op 8: probe.taps <x> <w> <dk> <dout> <dIn> <dTi> <dil> <anchor>
def run.taps(xp: String, wp: String, +dk: U32, +dout: U32, +dIn: U32,
  +dTi: U32, +dil: U32, +anchor: U32) -> IO(Unit):
  do IO<Unit>:
    +doutn : Nat = U32.to_nat(dout)
    +din : Nat = U32.to_nat(dIn)
    x : Array<F32> <- I.io.load(xp, Nat.add(U32.to_nat(dTi), din), 0.0)
    w : Array<F32> <- I.io.load(wp, Nat.add(U32.to_nat(dk), Nat.add(doutn, din)), 0.0)
    emit_chunk(0n, doutn,
      D.probe.taps(U32.to_nat(dk), doutn, U32.to_nat(dTi), w, dil, x, anchor))

def go.taps(xp: String, wp: String, ns: List<String>) -> IO(Unit):
  match ns:
    case Con{a, Con{b, Con{c, Con{d, Con{e, Con{f, Nil{}}}}}}}:
      do IO<Unit>:
        n1 : U32 <- I.io.u32(a)
        n2 : U32 <- I.io.u32(b)
        n3 : U32 <- I.io.u32(c)
        n4 : U32 <- I.io.u32(d)
        n5 : U32 <- I.io.u32(e)
        n6 : U32 <- I.io.u32(f)
        run.taps(xp, wp, n1, n2, n3, n4, n5, n6)
    case _:
      IO.die(Unit, 2, "usage: dac_test 8 <x> <w> <dk> <dout> <dIn> <dTi> <dil> <anchor>")

def go.elu(xp: String, ns: List<String>) -> IO(Unit):
  match ns:
    case Con{a, Nil{}}:
      do IO<Unit>:
        n1 : U32 <- I.io.u32(a)
        run.elu(xp, n1)
    case _:
      IO.die(Unit, 2, "usage: dac_test 4 <x> <d>")

# conv and tconv share the 11-arg shape; the op picks which
def go11(is2: Bool, f1: String, f2: String, f3: String, ns: List<String>) -> IO(Unit):
  match is2:
    case True{}:
      go.tconv(f1, f2, f3, ns)
    case False{}:
      go.conv(f1, f2, f3, ns)

# 9-arg ops share os + 2 files + 6-name tail; op picks the parse
def go9(is8: Bool, f1: String, f2: String, ns: List<String>) -> IO(Unit):
  match is8:
    case True{}:
      go.taps(f1, f2, ns)
    case False{}:
      match ns:
        case Con{f3, Con{n1, Con{n2, Con{n3, Con{n4, Con{n5, Nil{}}}}}}}:
          go.tconv(f1, f2, f3,
            Con{n1, Con{n2, Con{n3, Con{n4, Con{n5, Nil{}}}}}})
        case _:
          IO.die(Unit, 2, "usage: dac_test <op> <files> <dims>")

# snake and ln share the 6-arg shape; the op picks which
def go5(is5: Bool, f1: String, f2: String, f3: String, n1: String, n2: String) -> IO(Unit):
  match is5:
    case True{}:
      go.ln(f1, f2, f3, Con{n1, Con{n2, Nil{}}})
    case False{}:
      go.snake(f1, f2, f3, Con{n1, Con{n2, Nil{}}})

def go3(is7: Bool, f1: String, n1: String) -> IO(Unit):
  match is7:
    case True{}:
      go.anchors(Con{f1, Con{n1, Nil{}}})
    case False{}:
      go.elu(f1, Con{n1, Nil{}})

# op dispatch for shared arities
def go(args: List<String>) -> IO(Unit):
  match args:
    case Con{os, Con{f1, Con{f2, Con{f3, Con{n1, Con{n2, Con{n3, Con{n4, Con{n5, Con{n6, Con{n7, Nil{}}}}}}}}}}}}:
      do IO<Unit>:
        op : U32 <- I.io.u32(os)
        go11(U32.is_eq(op, 2), f1, f2, f3,
          Con{n1, Con{n2, Con{n3, Con{n4, Con{n5, Con{n6, Con{n7, Nil{}}}}}}}})
    case Con{os, Con{f1, Con{f2, Con{n1, Con{n2, Con{n3, Con{n4, Con{n5, Con{n6, Nil{}}}}}}}}}}:
      do IO<Unit>:
        op : U32 <- I.io.u32(os)
        go9(U32.is_eq(op, 8), f1, f2,
          Con{n1, Con{n2, Con{n3, Con{n4, Con{n5, Con{n6, Nil{}}}}}}})
    case Con{os, Con{f1, Con{f2, Con{f3, Con{n1, Con{n2, Nil{}}}}}}}:
      do IO<Unit>:
        op : U32 <- I.io.u32(os)
        go5(U32.is_eq(op, 5), f1, f2, f3, n1, n2)
    case Con{os, Con{f1, Con{n1, Con{n2, Con{n3, Nil{}}}}}}:
      go.sub(f1, Con{n1, Con{n2, Con{n3, Nil{}}}})
    case Con{os, Con{f1, Con{n1, Nil{}}}}:
      do IO<Unit>:
        op : U32 <- I.io.u32(os)
        go3(U32.is_eq(op, 7), f1, n1)
    case _:
      IO.die(Unit, 2, "usage: dac_test <op> <files> <dims>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    go(args)
