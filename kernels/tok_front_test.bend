# bisect driver: codes + gguf -> h8 (post both upsamples, 1024 x 1024)
import Base
import ./io.bend as I
import ./dac_stream.bend as DS
import ./tok_gguf.bend as T
import ./dac_gguf.bend as DG

def probe(+bs: Bytes(), +codes: Bytes(), +ofb: Bytes()) -> Array<F32>:
  T.up.stage(9n, 10n, T.o.blk(ofb, 496n), bs,
    T.up.stage(8n, 10n, T.o.blk(ofb, 452n), bs,
      T.w.li(8n, 10n, 9n, 512, 1024, T.ow(ofb, 444n), T.ow(ofb, 448n), bs,
        T.w.rm(8n, T.ow(ofb, 440n), bs,
          T.tfm.go(8n, 4n, 72, bs,
            T.o.blk(ofb, 88n), T.o.blk(ofb, 132n), T.o.blk(ofb, 176n),
            T.o.blk(ofb, 220n), T.o.blk(ofb, 264n), T.o.blk(ofb, 308n),
            T.o.blk(ofb, 352n), T.o.blk(ofb, 396n),
            T.w.li(8n, 9n, 10n, 1024, 512, T.ow(ofb, 80n), T.ow(ofb, 84n),
              bs,
              DG.conv.f16t.chunk(8n, 2n, 8n, 10n, 9n, T.ow(ofb, 72n), 512,
                1024, bs, DS.wbs.vec(10n, T.ow(ofb, 76n), bs), (1 : U32),
                (1 : U32),
                T.rvq.chunk(8n, 8n, 9n, T.ow(ofb, 0n),
                  T.o.cbs(15n, ofb, 4n), T.ow(ofb, 64n), T.ow(ofb, 68n),
                  bs, codes, 215, 0),
                0, 3)))))))

def run(+gguf: String, +cp: String, +op: String) -> IO(Unit):
  do IO<Unit>:
    bs : Bytes() <- DS.wbs.load(gguf, 291150624)
    codes : Bytes() <- DS.wbs.load(cp, 13760)
    ofb : Bytes() <- DS.wbs.load(op, 1252)
    hb : Array<F32> <- IO.pure(Array<F32>, probe(bs, codes, ofb))
    I.io.emit_vec(1048576n, hb)

def go(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{x, Con{o, Nil{}}}}:
      run(p, x, o)
    case _:
      IO.die(Unit, 2, "usage: tok_front_test <gguf> <codes.bin> <tokoffs.bin>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    go(args)
