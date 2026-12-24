#!/usr/bin/env python3
"""Autoteste real do kernel batch (largura 32 ou 64) no dispositivo OpenCL selecionado.

Uso: python selftest_batch_gpu.py [dispositivo] [largura] [stable|chain]
  Padrao: dispositivo 0, largura 64, inversao stable.

Verifica uma rodada com N cangurus (N = largura), incluindo duplicacao, pontos opostos,
ponto no infinito, distancias e registros DP. Requer numpy + pyopencl.
"""
import os
import sys
import numpy as np
import pyopencl as cl
import kangaroo as kg


def main():
    devices = []
    for platform in cl.get_platforms():
        for device in platform.get_devices():
            devices.append((platform, device))
    if not devices:
        raise RuntimeError("Nenhum dispositivo OpenCL encontrado.")

    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    width = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    inverse_mode = sys.argv[3] if len(sys.argv) > 3 else "stable"
    if width not in (32, 64):
        raise ValueError("Largura deve ser 32 ou 64.")
    if inverse_mode not in ("stable", "chain"):
        raise ValueError("Modo de inversao deve ser stable ou chain.")
    if index < 0 or index >= len(devices):
        raise ValueError("Indice OpenCL invalido: %d" % index)
    platform, device = devices[index]
    print("Dispositivo: %s | %s | inversao: %s" %
          (platform.name.strip(), device.name.strip(), inverse_mode))

    jump_scalar = 7
    jump_point = kg.py_mul(jump_scalar, kg.G)
    rng = np.random.default_rng(20261222)

    points = []
    for i in range(width):
        if i == 0:
            points.append(jump_point)       # P + P: dobramento
        elif i == 1:
            points.append(kg.py_neg(jump_point))  # P + (-P): infinito
        elif i == 2:
            points.append(None)             # infinito + P: identidade
        else:
            scalar = int(rng.integers(1, 1 << 40))
            points.append(kg.py_mul(scalar, kg.G))

    distances = [1000 + i * 13 for i in range(width)]
    pts_h = kg.pts_to_arr(points)
    dist_h = kg.to_limbs(distances)
    jump_pts_h = kg.pts_to_arr([jump_point])
    jump_dist_h = kg.to_limbs([jump_scalar])

    source_parts = []
    for filename in ("field.cl", "curve.cl", "kangaroo_batch.cl"):
        path = os.path.join(kg.HERE, filename)
        with open(path, "r", encoding="utf-8") as handle:
            source_parts.append(handle.read())
    build_options = ["-DSTABLEPLUS2_INV_CHAIN"] if inverse_mode == "chain" else []
    build_options.append("-DSTABLEPLUS2_BATCH_WIDTH=%d" % width)
    program = cl.Program(cl.Context([device]), "\n".join(source_parts)).build(options=build_options)
    queue = cl.CommandQueue(program.context)
    kernel = cl.Kernel(program, "kangaroo_jump_batch")
    mf = cl.mem_flags

    pts_d = cl.Buffer(program.context, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=pts_h)
    dist_d = cl.Buffer(program.context, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=dist_h)
    jp_d = cl.Buffer(program.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=jump_pts_h)
    jd_d = cl.Buffer(program.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=jump_dist_h)
    out_h = np.zeros(width * 17, dtype=np.uint32)
    out_d = cl.Buffer(program.context, mf.WRITE_ONLY, size=out_h.nbytes)
    count_h = np.zeros(1, dtype=np.uint32)
    count_d = cl.Buffer(program.context, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=count_h)
    prefix_d = cl.Buffer(program.context, mf.READ_WRITE, size=width * 8 * 4)

    kernel(queue, (1,), None, pts_d, dist_d, jp_d, jd_d,
           np.uint32(1), np.uint32(0), out_d, count_d, np.uint32(0),
           prefix_d, np.uint32(width))

    cl.enqueue_copy(queue, pts_h, pts_d, is_blocking=True)
    cl.enqueue_copy(queue, dist_h, dist_d, is_blocking=True)
    cl.enqueue_copy(queue, count_h, count_d, is_blocking=True)
    count = int(count_h[0])
    if count > width:
        raise AssertionError("contador DP excedeu %d" % width)
    records = np.empty(count * 17, dtype=np.uint32)
    if count:
        cl.enqueue_copy(queue, records, out_d, is_blocking=True)
        records = records.reshape(count, 17)

    expected_points = [kg.py_add(point, jump_point) for point in points]
    for i, expected in enumerate(expected_points):
        got = kg.arr_to_pt(pts_h, i)
        if got != expected:
            raise AssertionError("ponto divergente no canguru %d" % i)
        got_dist = kg.from_limbs_one(dist_h, i)
        if got_dist != distances[i] + jump_scalar:
            raise AssertionError("distancia divergente no canguru %d" % i)

    records_by_kid = {}
    for rec in records:
        token = int(rec[16])
        kid = token & 0x7FFFFFFF
        parity = (token >> 31) & 1
        x = int.from_bytes(rec[:8].tobytes(), "little")
        d = int.from_bytes(rec[8:16].tobytes(), "little")
        records_by_kid[kid] = (x, parity, d)

    expected_dp_ids = {i for i, point in enumerate(expected_points) if point is not None}
    if set(records_by_kid) != expected_dp_ids:
        raise AssertionError("conjunto de registros DP divergente")
    for kid, point in enumerate(expected_points):
        if point is None:
            continue
        x, y = point
        if records_by_kid[kid] != (x, y & 1, distances[kid] + jump_scalar):
            raise AssertionError("conteudo DP divergente no canguru %d" % kid)

    print("COMPILACAO OPENCL: OK")
    print("%d cangurus: pontos e distancias conferidos contra Python." % width)
    print("Casos excepcionais: duplicacao, pontos opostos e infinito: OK")
    print("Registros DP: %d/%d conferidos, incluindo X, paridade Y e distancia." %
          (count, len(expected_dp_ids)))
    print("RESULTADO: BATCH%d GPU OK (%s)" % (width, inverse_mode))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("FALHA NO SELFTEST BATCH: %s" % exc)
        raise
