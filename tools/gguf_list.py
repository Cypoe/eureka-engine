#!/usr/bin/env python3
# Minimal GGUF v3 reader: lists tensor names, ggml types and shapes.
# Usage: gguf_list.py <file.gguf> [name-filter]
import struct, sys

GT = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
      8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
      13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
      18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
      22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
      27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}

KVT = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32",
       6: "f32", 7: "bool", 8: "str", 9: "arr", 10: "u64", 11: "i64",
       12: "f64"}


def rstr(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def rkv(f, t):
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
           6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
    if t == 8:
        return rstr(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return [rkv(f, et) for _ in range(n)]
    return struct.unpack(fmt[t], f.read(struct.calcsize(fmt[t])))[0]


def infos(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    kv = {}
    for _ in range(nkv):
        k = rstr(f)
        t = struct.unpack("<I", f.read(4))[0]
        kv[k] = rkv(f, t)
    ts = []
    for _ in range(nt):
        name = rstr(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        typ, off = struct.unpack("<IQ", f.read(12))
        ts.append((name, dims, typ, off))
    return f, kv, ts


if __name__ == "__main__":
    pat = sys.argv[2] if len(sys.argv) > 2 else ""
    f, kv, ts = infos(sys.argv[1])
    print(f"# {len(ts)} tensors, {len(kv)} kv")
    for name, dims, typ, off in ts:
        if pat in name:
            print(f"{name:64s} {GT.get(typ, typ):6s} {dims} @{off}")
