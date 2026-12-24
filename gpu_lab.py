#!/usr/bin/env python3
# StablePlus2 GPU Lab - benchmark experimental de largura Batch Inversion,
# quantidade de cangurus, batch_rounds e work-group.
# Nao altera kangaroo.py nem kangaroo_autotune.json.

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone

try:
    import numpy as np
    import pyopencl as cl
    import kangaroo as kg
except Exception as exc:
    print("ERRO importando dependencias/projeto: %s: %s" % (type(exc).__name__, exc))
    print("Execute este arquivo na mesma pasta de kangaroo.py e instale requirements.txt.")
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = ("field.cl", "curve.cl", "kangaroo_batch.cl")
DP_RECORD_BYTES = 17 * 4


def mib(n):
    return n / (1024.0 * 1024.0)


def devices():
    found = []
    for platform in cl.get_platforms():
        try:
            for device in platform.get_devices():
                found.append((platform, device))
        except Exception:
            pass
    return found


def source_text():
    chunks = []
    for name in KERNELS:
        path = os.path.join(HERE, name)
        if not os.path.isfile(path):
            raise FileNotFoundError("Arquivo ausente: " + path)
        with open(path, "r", encoding="utf-8") as f:
            chunks.append(f.read())
    return "\n".join(chunks)


class LabBench:
    def __init__(self, platform, device, width, dp_bits, seed):
        self.platform, self.device = platform, device
        self.width, self.dp_bits, self.seed = width, dp_bits, seed
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(
            self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        src = source_text()
        self.program = cl.Program(self.ctx, src).build(
            options=["-DSTABLEPLUS2_BATCH_WIDTH=%d" % width])
        self.kernel = cl.Kernel(self.program, "kangaroo_jump_batch")
        self.kernel_max_wg = int(self.kernel.get_work_group_info(
            cl.kernel_work_group_info.WORK_GROUP_SIZE, device))
        self.table_bits = 7
        self.table_size = 1 << self.table_bits
        dists, pts = kg.montar_tabela_saltos(40, self.table_bits, seed)
        self.jump_pts_h = kg.pts_to_arr(pts)
        self.jump_dist_h = kg.to_limbs(dists)
        self.pts_tab = pts
        mf = cl.mem_flags
        self.jp_d = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                              hostbuf=self.jump_pts_h)
        self.jd_d = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                              hostbuf=self.jump_dist_h)
        self.dp_mask = np.uint32((1 << dp_bits) - 1)

    def measure(self, n, rounds, wg, repetitions):
        if n % self.width:
            raise ValueError("kangaroos precisa ser multiplo da largura %d" % self.width)
        mf = cl.mem_flags
        points0 = [kg.py_add(self.pts_tab[i % self.table_size],
                             self.pts_tab[(i // self.table_size) % self.table_size])
                   for i in range(n)]
        pts_h = kg.pts_to_arr(points0)
        dist_h = kg.to_limbs([0] * n)
        pts_d = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=pts_h)
        dist_d = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=dist_h)
        dp_d = cl.Buffer(self.ctx, mf.WRITE_ONLY, size=rounds * n * DP_RECORD_BYTES)
        counts_h = np.zeros(rounds, dtype=np.uint32)
        counts_d = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=counts_h)
        prefix_d = cl.Buffer(self.ctx, mf.READ_WRITE, size=n * 8 * 4)
        local = None if wg is None else (wg,)
        global_items = n // self.width

        def launch(slot):
            self.kernel(self.queue, (global_items,), local,
                        pts_d, dist_d, self.jp_d, self.jd_d,
                        np.uint32(self.table_size), self.dp_mask,
                        dp_d, counts_d, np.uint32(slot), prefix_d, np.uint32(n))

        # Aquecimento; nao entra nas amostras.
        launch(0)
        self.queue.finish()
        samples = []
        for _ in range(repetitions):
            cl.enqueue_copy(self.queue, pts_d, pts_h)
            cl.enqueue_copy(self.queue, dist_d, dist_h)
            counts_h.fill(0)
            cl.enqueue_copy(self.queue, counts_d, counts_h)
            self.queue.finish()
            t0 = time.perf_counter()
            for slot in range(rounds):
                launch(slot)
            self.queue.finish()
            elapsed = time.perf_counter() - t0
            if elapsed > 0:
                samples.append(rounds * n / elapsed)

        median = statistics.median(samples)
        cv = statistics.pstdev(samples) / median if len(samples) > 1 and median else 0.0
        score = median / (1.0 + 2.0 * cv)
        # Soltar buffers antes da proxima combinacao.
        del pts_d, dist_d, dp_d, counts_d, prefix_d
        gc.collect()
        return {"median": median, "cv": cv, "score": score, "samples": samples}


def safe_config(n, rounds, device, fraction):
    dp_bytes = rounds * n * DP_RECORD_BYTES
    extra = n * (17 + 8 + 8) * 4
    total = dp_bytes + extra
    return dp_bytes <= int(device.max_mem_alloc_size) and total <= int(device.global_mem_size * fraction)


def run_width(platform, device, width, args):
    print("\n" + "=" * 72)
    print("LARGURA BATCH INVERSION = %d" % width)
    print("=" * 72)
    bench = LabBench(platform, device, width, args.dp_bits, args.seed)
    print("Kernel compilado OK | limite work-group do kernel: %d" % bench.kernel_max_wg)

    ns = args.n_values
    rounds_values = args.round_values
    wg_values = [None] + args.work_groups

    # Etapa 1: capacidade/escala com numero fixo de rodadas.
    probe_rounds = args.probe_rounds
    valid_ns = [n for n in ns if n % width == 0 and safe_config(n, probe_rounds, device, args.memory_fraction)]
    if not valid_ns:
        raise RuntimeError("Nenhum N coube na memoria para largura %d" % width)
    print("\n[1/3] Escala de N; rounds=%d" % probe_rounds)
    n_results = []
    for n in valid_ns:
        try:
            s = bench.measure(n, probe_rounds, None, args.repetitions)
            n_results.append((n, s))
            print("N=%-7d %8.2f M/s | variacao %.2f%% | score %.2f M/s" %
                  (n, s["median"] / 1e6, s["cv"] * 100, s["score"] / 1e6))
        except Exception as exc:
            print("N=%-7d FALHOU: %s" % (n, exc))
    if not n_results:
        raise RuntimeError("Todos os testes de N falharam")
    best_n, _ = max(n_results, key=lambda x: x[1]["score"])

    # Etapa 2: numero de launches enfileirados por lote.
    valid_rounds = [r for r in rounds_values if safe_config(best_n, r, device, args.memory_fraction)]
    if not valid_rounds:
        valid_rounds = [probe_rounds]
    print("\n[2/3] Batch rounds; N=%d" % best_n)
    r_results = []
    for rounds in valid_rounds:
        try:
            s = bench.measure(best_n, rounds, None, args.repetitions)
            r_results.append((rounds, s))
            print("rounds=%-4d %8.2f M/s | variacao %.2f%% | score %.2f M/s | DP %.1f MiB" %
                  (rounds, s["median"] / 1e6, s["cv"] * 100, s["score"] / 1e6,
                   mib(rounds * best_n * DP_RECORD_BYTES)))
        except Exception as exc:
            print("rounds=%-4d FALHOU: %s" % (rounds, exc))
    if not r_results:
        raise RuntimeError("Todos os testes de batch_rounds falharam")
    best_rounds, _ = max(r_results, key=lambda x: x[1]["score"])

    # Etapa 3: work-group.
    global_items = best_n // width
    valid_wgs = [None] + [w for w in args.work_groups
                          if w <= bench.kernel_max_wg
                          and w <= int(device.max_work_group_size)
                          and global_items % w == 0]
    print("\n[3/3] Work-group; N=%d, rounds=%d" % (best_n, best_rounds))
    wg_results = []
    for wg in valid_wgs:
        try:
            s = bench.measure(best_n, best_rounds, wg, args.repetitions)
            wg_results.append((wg, s))
            print("work-group=%-5s %8.2f M/s | variacao %.2f%% | score %.2f M/s" %
                  ("auto" if wg is None else wg, s["median"] / 1e6,
                   s["cv"] * 100, s["score"] / 1e6))
        except Exception as exc:
            print("work-group=%-5s FALHOU: %s" % ("auto" if wg is None else wg, exc))
    if not wg_results:
        raise RuntimeError("Todos os testes de work-group falharam")
    best_wg, best_stats = max(wg_results, key=lambda x: x[1]["score"])

    return {
        "batch_width": width,
        "kangaroos": best_n,
        "batch_rounds": best_rounds,
        "work_group": "auto" if best_wg is None else best_wg,
        "median_jumps_per_second": best_stats["median"],
        "stable_score": best_stats["score"],
        "variation_percent": best_stats["cv"] * 100,
        "dp_bits_benchmark": args.dp_bits,
        "note": "Benchmark apenas; nao altera o perfil usado pelo kangaroo.py.",
    }


def main():
    ap = argparse.ArgumentParser(description="Laboratorio experimental de desempenho OpenCL do StablePlus2.")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--widths", default="16,32,64,128",
                    help="Larguras Batch Inversion a compilar e medir (padrao: 16,32,64,128)")
    ap.add_argument("--dp-bits", type=int, default=18,
                    help="DP bits usados no benchmark (padrao 18; pode testar 13)")
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--probe-rounds", type=int, default=8)
    ap.add_argument("--memory-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--quick", action="store_true", help="Grade menor e mais rapida")
    ap.add_argument("--output", default="gpu_lab_resultados.json")
    args = ap.parse_args()

    all_devices = devices()
    if args.list_devices:
        for i, (p, d) in enumerate(all_devices):
            print("[%d] %s | %s | driver %s" % (i, p.name.strip(), d.name.strip(), d.driver_version.strip()))
        return 0
    if not all_devices:
        print("Nenhum dispositivo OpenCL encontrado.")
        return 2
    if args.device < 0 or args.device >= len(all_devices):
        print("Indice de dispositivo invalido; use --list-devices.")
        return 2
    if not (1 <= args.repetitions <= 10):
        ap.error("--repetitions deve ficar entre 1 e 10")
    if not (1 <= args.dp_bits <= 30):
        ap.error("--dp-bits deve ficar entre 1 e 30")
    if not (0.05 <= args.memory_fraction <= 0.50):
        ap.error("--memory-fraction deve ficar entre 0.05 e 0.50")

    platform, device = all_devices[args.device]
    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    if args.quick:
        widths = [w for w in widths if w in (16, 32, 64)] or [32]
        args.n_values = [65536, 131072, 262144]
        args.round_values = [4, 8, 16, 32]
        args.work_groups = [64, 128, 256, 512]
        args.repetitions = min(args.repetitions, 2)
    else:
        args.n_values = [65536, 131072, 196608, 262144, 393216, 524288]
        args.round_values = [2, 4, 8, 16, 32, 64]
        args.work_groups = [32, 64, 128, 256, 512, 1024]
    if any(w < 1 or w > 256 for w in widths):
        ap.error("Larguras devem estar entre 1 e 256")

    print("STABLEPLUS2 GPU LAB - SOMENTE BENCHMARK")
    print("GPU: %s | %s | driver %s" % (device.name.strip(), platform.name.strip(), device.driver_version.strip()))
    print("Memoria %.0f MiB | CUs %d | DP bits %d | repeticoes %d" %
          (mib(device.global_mem_size), device.max_compute_units, args.dp_bits, args.repetitions))
    print("Larguras: %s" % widths)
    print("AVISO: nenhum arquivo do motor principal/perfil autotune sera alterado.")

    results, failures = [], []
    started = time.time()
    for width in widths:
        try:
            results.append(run_width(platform, device, width, args))
        except Exception as exc:
            failures.append({"batch_width": width, "error": "%s: %s" % (type(exc).__name__, exc)})
            print("\nLargura %d nao concluiu: %s" % (width, exc))
        gc.collect()

    results.sort(key=lambda x: x["stable_score"], reverse=True)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": device.name.strip(),
        "platform": platform.name.strip(),
        "driver": device.driver_version.strip(),
        "results_ranked_by_stable_score": results,
        "failures": failures,
        "elapsed_seconds": round(time.time() - started, 1),
        "important": "Resultados experimentais. Largura diferente de 32 exige selftest e validacao end-to-end antes de uso em kangaroo.py.",
    }
    output_path = os.path.join(HERE, args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("RANKING FINAL (score estavel)")
    for i, r in enumerate(results, 1):
        print("%d) width=%d | N=%d | rounds=%d | WG=%s | mediana=%.2f M/s | score=%.2f M/s | variacao=%.2f%%" %
              (i, r["batch_width"], r["kangaroos"], r["batch_rounds"], r["work_group"],
               r["median_jumps_per_second"] / 1e6, r["stable_score"] / 1e6,
               r["variation_percent"]))
    print("\nRelatorio salvo em: %s" % output_path)
    print("O kangaroo_autotune.json nao foi modificado.")
    return 0 if results else 5


if __name__ == "__main__":
    sys.exit(main())
