#!/usr/bin/env python3
"""Compara a aritmetica field.cl executada na GPU com inteiros exatos Python.

Testa as duas inversoes disponiveis: stable (padrao) e chain (opcional).
Use: python selftest_field_gpu.py 0
"""
import os
import sys
import numpy as np
import pyopencl as cl

P = 2**256 - 2**32 - 977

TEST_KERNEL = r"""
__kernel void field_test(__global const uint *A, __global const uint *B,
                         __global uint *out)
{
    size_t g = get_global_id(0);
    fe a, b, r;
    for (int i = 0; i < 8; i++) { a.v[i] = A[g*8+i]; b.v[i] = B[g*8+i]; }
    r = fe_add(a,b); for (int i=0;i<8;i++) out[(g*5+0)*8+i]=r.v[i];
    r = fe_sub(a,b); for (int i=0;i<8;i++) out[(g*5+1)*8+i]=r.v[i];
    r = fe_mul(a,b); for (int i=0;i<8;i++) out[(g*5+2)*8+i]=r.v[i];
    r = fe_sqr(a);   for (int i=0;i<8;i++) out[(g*5+3)*8+i]=r.v[i];
    r = fe_inv(a);   for (int i=0;i<8;i++) out[(g*5+4)*8+i]=r.v[i];
}
"""


def limbs(value):
    return np.frombuffer(int(value).to_bytes(32, "little"), dtype=np.uint32).copy()


def value(words):
    return int.from_bytes(np.asarray(words, dtype=np.uint32).tobytes(), "little")


def test_variant(context, queue, field_source, A, B, option_name, options):
    program = cl.Program(context, field_source + "\n" + TEST_KERNEL).build(options=options)
    n = len(A)
    a_h = np.concatenate([limbs(v) for v in A])
    b_h = np.concatenate([limbs(v) for v in B])
    out_h = np.zeros(n * 5 * 8, dtype=np.uint32)
    mf = cl.mem_flags
    a_d = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a_h)
    b_d = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b_h)
    out_d = cl.Buffer(context, mf.WRITE_ONLY, size=out_h.nbytes)
    program.field_test(queue, (n,), None, a_d, b_d, out_d)
    cl.enqueue_copy(queue, out_h, out_d, is_blocking=True)

    errors = {"add": 0, "sub": 0, "mul": 0, "sqr": 0, "inv": 0}
    names = list(errors)
    for i, (a, b) in enumerate(zip(A, B)):
        expected = [(a+b) % P, (a-b) % P, (a*b) % P, (a*a) % P, pow(a, -1, P)]
        for j, name in enumerate(names):
            got = value(out_h[(i*5+j)*8:(i*5+j+1)*8])
            if got != expected[j]:
                errors[name] += 1
    ok = not any(errors.values())
    print("%-8s %s %s" % (option_name, "OK" if ok else "FALHOU", errors))
    return ok


def main():
    devices = [(p, d) for p in cl.get_platforms() for d in p.get_devices()]
    if not devices:
        raise RuntimeError("Nenhum dispositivo OpenCL encontrado.")
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if idx < 0 or idx >= len(devices):
        raise ValueError("Indice de dispositivo invalido.")
    platform, device = devices[idx]
    print("Dispositivo: %s | %s | driver %s" %
          (platform.name.strip(), device.name.strip(), device.driver_version.strip()))

    rng = np.random.default_rng(20261222)
    edges = [1, 2, 3, P-1, P-2, P-3, 1 << 255, (1 << 224) + 5,
             (1 << 128) - 1, (1 << 192) + 123]
    A = edges + [int(x) for x in rng.integers(1, 2**63, size=300, dtype=np.uint64)]
    A = [x % P or 1 for x in A]
    B = list(reversed(edges)) + [int(x) for x in rng.integers(0, 2**63, size=300, dtype=np.uint64)]
    B = [x % P for x in B]

    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "field.cl"), "r", encoding="utf-8") as handle:
        field_source = handle.read()
    context = cl.Context([device])
    queue = cl.CommandQueue(context)

    stable_ok = test_variant(context, queue, field_source, A, B, "stable", [])
    chain_ok = test_variant(context, queue, field_source, A, B, "chain", ["-DSTABLEPLUS2_INV_CHAIN"])
    print("\nUse --inverse-mode stable: %s" % ("OK" if stable_ok else "FALHOU"))
    print("Use --inverse-mode chain : %s" % ("OK" if chain_ok else "FALHOU"))
    print("Nao use uma variante que falhar. O resultado tambem depende do driver OpenCL.")
    return 0 if stable_ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("FALHA NO SELFTEST DE CAMPO: %s" % exc)
        raise
