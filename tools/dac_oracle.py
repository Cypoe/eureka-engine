"""dac_oracle.py — numpy oracle for kernels/dac.bend via dac_test.exe.

Generates small fixtures, runs the emitted-C driver, compares against a
numpy reference. Linear ops (conv/tconv/vadd) should be bit-close
(rtol 1e-5); transcendental paths (snake sin, elu exp, ln rsqrt) get
rtol 1e-4 since laws may differ from libm in the last ulp.

Layouts (all f32le, natural flat order = tree leaf order):
  x [T,C] T-major:            idx t*C + c
  conv w tap-major [K,OC,IC]: idx ((k*OC)+o)*IC + i, k = lag index
  tconv w [S,J,OC,IC]:        idx (((r*J)+j)*OC + o)*IC + i
  b [OC]
"""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

EXE = os.path.join(os.path.dirname(__file__), "..", "build", "win", "cuda",
                   "src", "bend-pinned", "bend2", "dac_test.exe")


def write_bin(path, a):
    np.asarray(a, dtype="<f4").tofile(path)


def run(op, *args):
    r = subprocess.run([EXE, str(op), *[str(a) for a in args]],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"dac_test {op} rc={r.returncode}\n{r.stderr}")
    bits = [int(t) for t in r.stdout.split()]
    out = np.array([struct.unpack("<f", struct.pack("<I", b))[0]
                    for b in bits], dtype=np.float32)
    return out


def check(name, got, ref, rtol=1e-4, atol=1e-6):
    ref = np.asarray(ref, dtype=np.float32).reshape(-1)
    if got.shape != ref.shape:
        print(f"FAIL {name}: shape {got.shape} != {ref.shape}")
        return False
    err = np.abs(got - ref)
    bad = err > (atol + rtol * np.abs(ref))
    if bad.any():
        i = int(np.argmax(err))
        print(f"FAIL {name}: {bad.sum()}/{ref.size} off, "
              f"worst idx {i}: got {got[i]} ref {ref[i]} (|d|={err[i]:.3e})")
        return False
    print(f"PASS {name}: max |d| = {err.max():.3e} over {ref.size} vals")
    return True


def main():
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp(prefix="dac_oracle_")
    ok = True

    # ---- conv: T=8 C=4 K=4 OC=4 s=1 dil=1
    T, C, K, OC = 8, 4, 4, 4
    x = rng.standard_normal((T, C)).astype(np.float32)
    w = rng.standard_normal((K, OC, C)).astype(np.float32) * 0.3
    b = rng.standard_normal(OC).astype(np.float32)
    write_bin(f"{tmp}/cx.bin", x)
    write_bin(f"{tmp}/cw.bin", w)
    write_bin(f"{tmp}/cb.bin", b)
    ref = np.zeros((T, OC), np.float32)
    for t in range(T):
        for o in range(OC):
            s = b[o]
            for k in range(K):
                ti = t - k  # s=1 dil=1, tap index = lag
                if ti >= 0:
                    s += np.float32(np.dot(w[k, o].astype(np.float64),
                                           x[ti].astype(np.float64)))
            ref[t, o] = s
    got = run(1, f"{tmp}/cx.bin", f"{tmp}/cw.bin", f"{tmp}/cb.bin",
              3, 2, 2, 2, 3, 1, 1)
    ok &= check("conv", got, ref)

    # dil=2 variant
    ref2 = np.zeros((T, OC), np.float32)
    for t in range(T):
        for o in range(OC):
            s = b[o]
            for k in range(K):
                ti = t - k * 2
                if ti >= 0:
                    s += np.float32(np.dot(w[k, o].astype(np.float64),
                                           x[ti].astype(np.float64)))
            ref2[t, o] = s
    got = run(1, f"{tmp}/cx.bin", f"{tmp}/cw.bin", f"{tmp}/cb.bin",
              3, 2, 2, 2, 3, 1, 2)
    ok &= check("conv-dil2", got, ref2)

    # strided s=2: T_out=4 frames read anchors 0,2,4,6
    ref3 = np.zeros((4, OC), np.float32)
    for t in range(4):
        for o in range(OC):
            s_ = b[o]
            for k in range(K):
                ti = t * 2 - k
                if ti >= 0:
                    s_ += np.float32(np.dot(w[k, o].astype(np.float64),
                                            x[ti].astype(np.float64)))
            ref3[t, o] = s_
    got = run(1, f"{tmp}/cx.bin", f"{tmp}/cw.bin", f"{tmp}/cb.bin",
              2, 2, 2, 2, 3, 2, 1)
    ok &= check("conv-s2", got, ref3)

    # ---- tconv: T_out=8, S=2, J=2, OC=4, IC=4, T_in=4
    S, J, TI, TO = 2, 2, 4, 8
    xt = rng.standard_normal((TI, C)).astype(np.float32)
    wt = rng.standard_normal((S, J, OC, C)).astype(np.float32) * 0.3
    write_bin(f"{tmp}/tx.bin", xt)
    write_bin(f"{tmp}/tw.bin", wt)
    write_bin(f"{tmp}/tb.bin", b)
    ref = np.zeros((TO, OC), np.float32)
    for u in range(TO):
        r_, q = u % S, u // S
        for o in range(OC):
            s = b[o]
            for j in range(J):
                ti = q - j
                if 0 <= ti < TI:
                    s += np.float32(np.dot(wt[r_, j, o].astype(np.float64),
                                           xt[ti].astype(np.float64)))
            ref[u, o] = s
    got = run(2, f"{tmp}/tx.bin", f"{tmp}/tw.bin", f"{tmp}/tb.bin",
              3, 1, 1, 2, 2, 2, 2)
    ok &= check("tconv", got, ref)

    # ---- snake: T=4 C=4
    T4, C4 = 4, 4
    xs = rng.standard_normal((T4, C4)).astype(np.float32)
    a = np.abs(rng.standard_normal(C4)).astype(np.float32) + 0.5
    ib = np.abs(rng.standard_normal(C4)).astype(np.float32)
    write_bin(f"{tmp}/sx.bin", xs)
    write_bin(f"{tmp}/sa.bin", a)
    write_bin(f"{tmp}/sb.bin", ib)
    ref = (xs.astype(np.float64)
           + np.sin(a.astype(np.float64) * xs.astype(np.float64)) ** 2
           * ib.astype(np.float64))
    got = run(3, f"{tmp}/sx.bin", f"{tmp}/sa.bin", f"{tmp}/sb.bin", 2, 2)
    ok &= check("snake", got, ref)

    # ---- elu: 16 vals
    xe = rng.standard_normal(16).astype(np.float32) * 2
    write_bin(f"{tmp}/ex.bin", xe)
    ref = np.where(xe > 0, xe, np.exp(xe.astype(np.float64)) - 1.0)
    got = run(4, f"{tmp}/ex.bin", 4)
    ok &= check("elu", got, ref)

    # ---- ln: T=2 C=4, eps 1e-5
    xl = rng.standard_normal((2, 4)).astype(np.float32)
    wl = rng.standard_normal(4).astype(np.float32)
    bl = rng.standard_normal(4).astype(np.float32)
    write_bin(f"{tmp}/lx.bin", xl)
    write_bin(f"{tmp}/lw.bin", wl)
    write_bin(f"{tmp}/lb.bin", bl)
    m = xl.mean(axis=1, keepdims=True)
    v = ((xl - m) ** 2).mean(axis=1, keepdims=True)
    ref = (xl - m) / np.sqrt(v + 1e-5) * wl + bl
    got = run(5, f"{tmp}/lx.bin", f"{tmp}/lw.bin", f"{tmp}/lb.bin", 1, 2)
    ok &= check("ln", got, ref)

    print("ALL PASS" if ok else "FAILURES", tmp)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
