#!/usr/bin/env python3
"""
gpu_autotune.py - Ferramenta unica: diagnostico da GPU + busca adaptativa
dos melhores parametros (kangaroos, batch_rounds, work_group) para o
kernel real do Kangaroo (Scalar ou Batch32), em qualquer GPU OpenCL.
O perfil e salvo separadamente por motor para nao misturar desempenhos.

Gera "kangaroo_autotune.json" (nome fixo, na mesma pasta), que o
kangaroo.py pode ler para se auto-ajustar. O arquivo guarda os melhores
parametros encontrados PARA ESTE DISPOSITIVO ESPECIFICO (identificado
por nome + driver), entao e seguro ter varios computadores/GPUs
compartilhando a mesma pasta de projeto: cada um grava sua propria
entrada, sem sobrescrever a dos outros.

Por que busca em ETAPAS (grosseira -> fina), em vez de testar tudo:
  - Numa GPU fraca, testar uma grade grande inteira poderia levar
    minutos ou horas. Numa GPU forte, uma grade pequena desperdica a
    capacidade dela. A busca adaptativa converge rapido nos dois casos:
    1) Acha a melhor ordem de grandeza de 'kangaroos' (grosseiro, 1
       repeticao, batch fixo pequeno).
    2) Ao redor do melhor 'kangaroos', acha o melhor 'batch_rounds'
       (mais repeticoes, mais confiavel).
    3) Ao redor do melhor par, acha o melhor 'work_group'.
  - Cada combinacao e medida varias vezes. A mediana representa a
    velocidade e a variacao entre amostras penaliza resultados instaveis.
  - O programa prefere a menor quantidade de cangurus que alcance pelo
    menos 98.5% do melhor desempenho estavel, evitando gastar memoria
    para ganhos marginais. Para batch, prefere o menor que fique a 99%
    do melhor. O work_group e escolhido pela melhor pontuacao estavel.

Uso basico (recomendado para a maioria dos casos):
    python gpu_autotune.py

Uso avancado:
    python gpu_autotune.py --device 0 --rapido
    python gpu_autotune.py --listar-dispositivos
    python gpu_autotune.py --memoria-fracao 0.25 --dp-bits 18

Este script mede os kernels; kangaroo.py le os perfis separados por motor.
"""

import argparse
import gc
import json
import os
import platform as host_platform
import statistics
import sys
import time
from datetime import datetime, timezone

try:
    import numpy as np
    import pyopencl as cl
except Exception as exc:
    print("ERRO: nao foi possivel importar numpy/PyOpenCL.")
    print("Instale com: python -m pip install numpy pyopencl")
    print("Detalhe: %s: %s" % (type(exc).__name__, exc))
    sys.exit(1)

try:
    import kangaroo as kg
except Exception as exc:
    print("ERRO: nao encontrei kangaroo.py na mesma pasta.")
    print("Detalhe: %s: %s" % (type(exc).__name__, exc))
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_FILES = ("field.cl", "curve.cl", "kangaroo.cl")
BATCH32_KERNEL_FILES = ("field.cl", "curve.cl", "kangaroo_batch.cl")
AUTOTUNE_JSON = os.path.join(HERE, "kangaroo_autotune.json")

# Candidatos "de fabrica". A triagem de memoria (ver memory_screen) e
# que decide quais realmente sao testados em cada GPU -- entao esta
# mesma lista serve para uma GPU de 1 GB ou de 24 GB sem ajuste manual.
KANGAROO_CANDIDATES = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
BATCH_CANDIDATES = [64, 128, 256, 512, 1024, 2048, 4096]  # Scalar
WORKGROUP_CANDIDATES = [None, 32, 64, 128, 256]  # None = "auto" (deixa o driver)

BYTES_PER_DP_RECORD = 17 * 4  # x[8] + dist[8] + indice; contador por slot à parte
REPETICOES = 3
LIMIAR_KANGAROO = 0.985  # aceita ate 1.5% abaixo do melhor, priorizando menos memoria
LIMIAR_BATCH = 0.990     # aceita ate 1% abaixo do melhor, priorizando batch menor


# --------------------------- utilidades gerais ------------------------------

def mib(n):
    return n / (1024.0 ** 2)


def device_identity(device, platform):
    """Chave estavel para identificar ESTE dispositivo entre execucoes,
    mesmo em outra maquina com a mesma GPU (mesmo nome+driver)."""
    return "%s | %s | driver %s" % (
        platform.name.strip(), device.name.strip(), device.driver_version.strip()
    )


def listar_dispositivos():
    out = []
    for p in cl.get_platforms():
        try:
            devs = p.get_devices()
        except Exception:
            continue
        for d in devs:
            out.append((p, d))
    return out


def carregar_programa(ctx):
    fonte = []
    for nome in KERNEL_FILES:
        caminho = os.path.join(HERE, nome)
        if not os.path.isfile(caminho):
            raise FileNotFoundError(
                "Arquivo nao encontrado: %s (deixe os .cl na mesma pasta)" % nome)
        with open(caminho, "r", encoding="utf-8") as f:
            fonte.append(f.read())
    return cl.Program(ctx, "\n".join(fonte)).build()


def estimar_memoria_dp(n, batch):
    return batch * n * BYTES_PER_DP_RECORD + batch * 4


def memory_screen(n, batch, global_mem, max_alloc, fracao, engine="scalar"):
    dp_bytes = estimar_memoria_dp(n, batch)
    # pontos (17 uints) + distancias (8 uints) + prefixos Batch32 (8 uints)
    extra = n * (17 + 8 + (8 if engine == "batch32" else 0)) * 4
    total = dp_bytes + extra
    if dp_bytes > max_alloc:
        return False, dp_bytes, "excede alocacao maxima do dispositivo"
    if total > global_mem * fracao:
        return False, dp_bytes, "excede fracao conservadora da memoria global"
    return True, dp_bytes, None


# --------------------------- o benchmark em si -------------------------------

class Bancada:
    """Mantem o contexto/fila/kernel abertos entre varias medicoes, para
    nao recriar tudo a cada combinacao testada (mais rapido e mais justo)."""

    def __init__(self, device, args):
        self.device = device
        self.args = args
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(
            self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.engine = args.engine
        if self.engine == "batch32":
            fonte = []
            for nome in BATCH32_KERNEL_FILES:
                caminho = os.path.join(HERE, nome)
                if not os.path.isfile(caminho):
                    raise FileNotFoundError("Arquivo nao encontrado: %s" % caminho)
                with open(caminho, "r", encoding="utf-8") as f:
                    fonte.append(f.read())
            self.program = cl.Program(self.ctx, "\n".join(fonte)).build(
                options=["-DSTABLEPLUS2_BATCH_WIDTH=32"])
            self.kernel = cl.Kernel(self.program, "kangaroo_jump_batch")
        else:
            self.program = carregar_programa(self.ctx)
            self.kernel = cl.Kernel(self.program, "kangaroo_jump")
        self.kernel_max_wg = self.kernel.get_work_group_info(
            cl.kernel_work_group_info.WORK_GROUP_SIZE, device)

        self.table_bits = 7
        self.table_size = 1 << self.table_bits
        dists, pts = kg.montar_tabela_saltos(40, self.table_bits, args.seed)
        self.jump_pts_h = kg.pts_to_arr(pts)
        self.jump_dist_h = kg.to_limbs(dists)
        self.pts_tab = pts

        mf = cl.mem_flags
        self.jp_d = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                               hostbuf=self.jump_pts_h)
        self.jd_d = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                               hostbuf=self.jump_dist_h)
        self.dp_mask = np.uint32((1 << args.dp_bits) - 1)

        # Cache de buffers por tamanho de n, para nao realocar toda hora.
        self._cache_n = {}
        self._cache_dp = {}
        self._cache_prefix = {}

    def _buffers_para_n(self, n):
        if n in self._cache_n:
            return self._cache_n[n]
        mf = cl.mem_flags
        pontos0 = [
            kg.py_add(self.pts_tab[i % self.table_size],
                      self.pts_tab[(i // self.table_size) % self.table_size])
            for i in range(n)
        ]
        pts_h = kg.pts_to_arr(pontos0)
        dist_h = kg.to_limbs([0] * n)
        pts_d = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=pts_h)
        dist_d = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=dist_h)
        self._cache_n[n] = (pts_h, dist_h, pts_d, dist_d)
        return self._cache_n[n]

    def _buffer_dp_para(self, n, batch):
        chave = (n, batch)
        if chave in self._cache_dp:
            return self._cache_dp[chave]
        tam = batch * n * 17
        dp_d = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, size=tam * 4)
        counts_h = np.zeros(batch, dtype=np.uint32)
        counts_d = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
                             hostbuf=counts_h)
        self._cache_dp[chave] = (dp_d, counts_d, counts_h)
        return self._cache_dp[chave]

    def medir(self, n, batch, wg, repeticoes=REPETICOES):
        """Mede varias vezes e devolve estatisticas robustas da configuracao."""
        pts_h, dist_h, pts_d, dist_d = self._buffers_para_n(n)
        dp_d, counts_d, counts_h = self._buffer_dp_para(n, batch)
        local_size = None if wg is None else (wg,)
        global_items = n // 32 if self.engine == "batch32" else n
        if self.engine == "batch32":
            if n % 32:
                raise ValueError("Batch32 exige kangaroos multiplo de 32")
            if n not in self._cache_prefix:
                self._cache_prefix[n] = cl.Buffer(
                    self.ctx, cl.mem_flags.READ_WRITE, size=n * 8 * 4)
            prefix_d = self._cache_prefix[n]

        def executar(slot):
            if self.engine == "batch32":
                self.kernel(self.queue, (global_items,), local_size,
                            pts_d, dist_d, self.jp_d, self.jd_d,
                            np.uint32(self.table_size), self.dp_mask,
                            dp_d, counts_d, np.uint32(slot), prefix_d,
                            np.uint32(n))
            else:
                self.kernel(self.queue, (global_items,), local_size,
                            pts_d, dist_d, self.jp_d, self.jd_d,
                            np.uint32(self.table_size), self.dp_mask,
                            dp_d, counts_d, np.uint32(slot))

        # Aquecimento fora da medicao para reduzir o efeito de compilacao/cache.
        cl.enqueue_copy(self.queue, pts_d, pts_h)
        cl.enqueue_copy(self.queue, dist_d, dist_h)
        counts_h.fill(0)
        cl.enqueue_copy(self.queue, counts_d, counts_h)
        executar(0)
        self.queue.finish()

        amostras = []
        for _ in range(repeticoes):
            cl.enqueue_copy(self.queue, pts_d, pts_h)
            cl.enqueue_copy(self.queue, dist_d, dist_h)
            self.queue.finish()

            counts_h.fill(0)
            cl.enqueue_copy(self.queue, counts_d, counts_h)
            t0 = time.perf_counter()
            for slot in range(batch):
                executar(slot)
            self.queue.finish()
            dt = time.perf_counter() - t0
            if dt > 0:
                amostras.append(batch * n / dt)

        if not amostras:
            return {"mediana": 0.0, "cv": 1.0, "minimo": 0.0,
                    "maximo": 0.0, "pontuacao": 0.0, "amostras": []}

        mediana = statistics.median(amostras)
        cv = (statistics.pstdev(amostras) / mediana) if mediana > 0 and len(amostras) > 1 else 0.0
        # Penalizacao moderada: uma configuracao ligeiramente mais lenta,
        # mas repetivel, pode ser melhor para uso prolongado.
        pontuacao = mediana / (1.0 + 2.0 * cv)
        return {
            "mediana": mediana,
            "cv": cv,
            "minimo": min(amostras),
            "maximo": max(amostras),
            "pontuacao": pontuacao,
            "amostras": amostras,
        }

    def fechar(self):
        self._cache_n.clear()
        self._cache_dp.clear()
        self._cache_prefix.clear()
        self.queue.finish()
        gc.collect()


# --------------------------- busca adaptativa --------------------------------

def filtrar_candidatos_memoria(candidatos_n, batch_fixo, global_mem, max_alloc, fracao, engine="scalar"):
    validos = []
    for n in candidatos_n:
        ok, dp_bytes, motivo = memory_screen(n, batch_fixo, global_mem, max_alloc, fracao, engine)
        if ok:
            validos.append(n)
    return validos


def buscar_melhores_parametros(bancada, args, global_mem, max_alloc):
    historico = []

    def medir_registrar(etapa, n, batch, wg):
        stats = bancada.medir(n, batch, wg, repeticoes=REPETICOES)
        memoria = estimar_memoria_dp(n, batch)
        item = {
            "etapa": etapa,
            "kangaroos": n,
            "batch_rounds": batch,
            "work_group": "auto" if wg is None else wg,
            "saltos_por_segundo": stats["mediana"],
            "pontuacao_estavel": stats["pontuacao"],
            "variacao_percentual": stats["cv"] * 100.0,
            "memoria_dp_mib": mib(memoria),
            "amostras_saltos_por_segundo": stats["amostras"],
        }
        historico.append(item)
        return stats

    # Etapa 1: mede escalabilidade e escolhe o menor N proximo do pico.
    batch_sondagem = min(args.batch_sondagem, max(BATCH_CANDIDATES))
    candidatos_n = filtrar_candidatos_memoria(
        KANGAROO_CANDIDATES, batch_sondagem, global_mem, max_alloc,
        args.memoria_fracao, args.engine)
    if not candidatos_n:
        batch_sondagem = min(BATCH_CANDIDATES)
        candidatos_n = filtrar_candidatos_memoria(
            KANGAROO_CANDIDATES, batch_sondagem, global_mem, max_alloc,
            args.memoria_fracao, args.engine)
    if not candidatos_n:
        raise RuntimeError(
            "Nenhuma combinacao coube na memoria nem com os valores minimos. "
            "GPU com memoria muito limitada para este teste.")

    print("\n[Etapa 1/3] Medindo escalabilidade de kangaroos=%s (batch=%d, %d repeticoes)"
          % (candidatos_n, batch_sondagem, REPETICOES))
    resultados_n = []
    for n in candidatos_n:
        try:
            st = medir_registrar("1_escalabilidade", n, batch_sondagem, None)
        except Exception as exc:
            print("  kangaroos=%-7d -> falhou: %s" % (n, exc))
            continue
        resultados_n.append((n, st))
        print("  N=%-7d mediana=%8.1f K/s | variacao=%5.2f%% | score=%8.1f K/s | DP=%6.1f MiB" %
              (n, st["mediana"] / 1000.0, st["cv"] * 100.0,
               st["pontuacao"] / 1000.0,
               mib(estimar_memoria_dp(n, batch_sondagem))))
    if not resultados_n:
        raise RuntimeError("Nenhum candidato de kangaroos concluiu o benchmark.")

    pico_score = max(st["pontuacao"] for _, st in resultados_n)
    elegiveis_n = [(n, st) for n, st in resultados_n
                   if st["pontuacao"] >= pico_score * LIMIAR_KANGAROO]
    # Menor N que preserva pelo menos 98.5% do melhor score estavel.
    melhor_n, stats_n = min(elegiveis_n, key=lambda item: item[0])
    print("  -> Escolhido N=%d (%.1f%% do melhor score; criterio: menos memoria)" %
          (melhor_n, 100.0 * stats_n["pontuacao"] / pico_score))

    # Etapa 2: com N fixo, escolhe o menor batch proximo do melhor score.
    candidatos_batch = filtrar_candidatos_memoria_batch(
        BATCH_CANDIDATES, melhor_n, global_mem, max_alloc, args.memoria_fracao, args.engine)
    print("\n[Etapa 2/3] Testando batch_rounds=%s para N=%d (%d repeticoes)" %
          (candidatos_batch, melhor_n, REPETICOES))
    resultados_batch = []
    for batch in candidatos_batch:
        try:
            st = medir_registrar("2_batch", melhor_n, batch, None)
        except Exception as exc:
            print("  batch=%-5d -> falhou: %s" % (batch, exc))
            continue
        resultados_batch.append((batch, st))
        print("  batch=%-5d mediana=%8.1f K/s | variacao=%5.2f%% | score=%8.1f K/s | DP=%6.1f MiB" %
              (batch, st["mediana"] / 1000.0, st["cv"] * 100.0,
               st["pontuacao"] / 1000.0,
               mib(estimar_memoria_dp(melhor_n, batch))))
    if not resultados_batch:
        raise RuntimeError("Nenhum batch_rounds concluiu o benchmark.")

    pico_batch = max(st["pontuacao"] for _, st in resultados_batch)
    elegiveis_batch = [(batch, st) for batch, st in resultados_batch
                       if st["pontuacao"] >= pico_batch * LIMIAR_BATCH]
    melhor_batch, stats_batch = min(elegiveis_batch, key=lambda item: item[0])
    print("  -> Escolhido batch=%d (%.1f%% do melhor score; criterio: menor buffer DP)" %
          (melhor_batch, 100.0 * stats_batch["pontuacao"] / pico_batch))

    # Etapa 3: compara work_group com N e batch ja escolhidos.
    global_items_melhor = melhor_n // 32 if args.engine == "batch32" else melhor_n
    wg_validos = [None] + [
        w for w in WORKGROUP_CANDIDATES[1:]
        if w <= bancada.kernel_max_wg
        and w <= int(bancada.device.max_work_group_size)
        and global_items_melhor % w == 0
    ]
    print("\n[Etapa 3/3] Testando work_group=%s (N=%d, batch=%d, %d repeticoes)" %
          (["auto" if w is None else w for w in wg_validos],
           melhor_n, melhor_batch, REPETICOES))
    resultados_wg = []
    for wg in wg_validos:
        try:
            st = medir_registrar("3_work_group", melhor_n, melhor_batch, wg)
        except Exception as exc:
            print("  work_group=%-5s -> falhou: %s" %
                  ("auto" if wg is None else wg, exc))
            continue
        resultados_wg.append((wg, st))
        print("  work_group=%-5s mediana=%8.1f K/s | variacao=%5.2f%% | score=%8.1f K/s" %
              ("auto" if wg is None else wg, st["mediana"] / 1000.0,
               st["cv"] * 100.0, st["pontuacao"] / 1000.0))
    if not resultados_wg:
        raise RuntimeError("Nenhum work_group concluiu o benchmark.")

    melhor_wg, stats_wg = max(resultados_wg, key=lambda item: item[1]["pontuacao"])
    resultado = {
        "kangaroos": melhor_n,
        "batch_rounds": melhor_batch,
        "work_group": "auto" if melhor_wg is None else melhor_wg,
        "saltos_por_segundo_medido": stats_wg["mediana"],
        "pontuacao_estavel": stats_wg["pontuacao"],
        "variacao_percentual": stats_wg["cv"] * 100.0,
        "memoria_dp_mib_estimada": round(mib(estimar_memoria_dp(melhor_n, melhor_batch)), 2),
        "criterio": "menor configuracao proxima do pico; mediana com penalidade de variacao",
    }
    return resultado, historico


def filtrar_candidatos_memoria_batch(candidatos_batch, n, global_mem, max_alloc, fracao, engine="scalar"):
    validos = []
    for batch in candidatos_batch:
        ok, _, _ = memory_screen(n, batch, global_mem, max_alloc, fracao, engine)
        if ok:
            validos.append(batch)
    return validos or [min(candidatos_batch)]


# --------------------------- programa principal ------------------------------

def main():
    global KANGAROO_CANDIDATES, BATCH_CANDIDATES
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=("scalar", "batch32"), default="scalar",
                     help="Motor que sera medido: scalar ou batch32")
    ap.add_argument("--device", type=int, default=0,
                     help="Indice do dispositivo OpenCL (padrao 0)")
    ap.add_argument("--listar-dispositivos", action="store_true",
                     help="So lista os dispositivos disponiveis e sai")
    ap.add_argument("--memoria-fracao", type=float, default=0.25,
                     help="Fracao conservadora da memoria global a respeitar (padrao 0.25)")
    ap.add_argument("--dp-bits", type=int, default=18,
                     help="Bits de DP usados so para o benchmark (padrao 18)")
    ap.add_argument("--batch-sondagem", type=int, default=None,
                     help="Batch fixo usado na etapa 1 (padrao: 256 Scalar; 8 Batch32)")
    ap.add_argument("--seed", type=int, default=20261213,
                     help="Semente fixa, para o benchmark ser repetivel")
    ap.add_argument("--rapido", action="store_true",
                     help="Reduz um pouco o numero de candidatos testados (GPUs lentas)")
    ap.add_argument("--saida", default=AUTOTUNE_JSON,
                     help="Caminho do JSON de saida (padrao: kangaroo_autotune.json)")
    args = ap.parse_args()

    dispositivos = listar_dispositivos()
    if not dispositivos:
        print("Nenhum dispositivo OpenCL encontrado.")
        return 2

    if args.listar_dispositivos:
        print("Dispositivos OpenCL disponiveis:")
        for i, (p, d) in enumerate(dispositivos):
            print("  [%d] %s | %s" % (i, p.name.strip(), d.name.strip()))
        return 0

    if args.device < 0 or args.device >= len(dispositivos):
        print("Dispositivo %d invalido. Use --listar-dispositivos para ver as opcoes." %
              args.device)
        return 2
    if not (0.01 <= args.memoria_fracao <= 0.6):
        ap.error("--memoria-fracao deve ficar entre 0.01 e 0.6")

    if args.engine == "batch32":
        # Batch32 processa 32 cangurus por work-item; batches grandes
        # aumentam rapidamente o buffer DP sem melhorar a taxa do kernel.
        BATCH_CANDIDATES = [2, 4, 8, 16, 32, 64]
        if args.batch_sondagem is None:
            args.batch_sondagem = 8
    else:
        if args.batch_sondagem is None:
            args.batch_sondagem = 256
    if args.rapido:
        KANGAROO_CANDIDATES = [1024, 4096, 16384, 65536, 131072]
        BATCH_CANDIDATES = ([2, 8, 32] if args.engine == "batch32" else [128, 512, 2048])

    platform, device = dispositivos[args.device]

    print("=" * 72)
    print("GPU AUTOTUNE - motor %s - busca adaptativa" % args.engine.upper())
    print("=" * 72)
    print("Dispositivo: [%d] %s" % (args.device, device.name.strip()))
    print("Plataforma : %s" % platform.name.strip())
    print("Driver     : %s" % device.driver_version.strip())
    print("OpenCL     : %s" % device.version.strip())
    print("Compute Units: %s | Memoria global: %.0f MiB | Maior alocacao: %.0f MiB"
          % (device.max_compute_units, mib(device.global_mem_size),
             mib(device.max_mem_alloc_size)))

    try:
        bancada = Bancada(device, args)
    except Exception as exc:
        print("\nFalha ao compilar/preparar os kernels:")
        print(exc)
        return 3
    print("Compilacao dos kernels: OK")

    global_mem = int(device.global_mem_size)
    max_alloc = int(device.max_mem_alloc_size)

    t_inicio = time.time()
    try:
        resultado, historico = buscar_melhores_parametros(bancada, args, global_mem, max_alloc)
    except Exception as exc:
        print("\nFalha durante a busca:")
        print(exc)
        bancada.fechar()
        return 4
    duracao = time.time() - t_inicio

    bancada.fechar()

    print("\n" + "=" * 72)
    print("MELHOR CONFIGURACAO ENCONTRADA")
    print("  kangaroos   = %d" % resultado["kangaroos"])
    print("  batch_rounds = %d" % resultado["batch_rounds"])
    print("  work_group  = %s" % resultado["work_group"])
    print("  velocidade (mediana) = %.2f K saltos individuais/s"
          % (resultado["saltos_por_segundo_medido"] / 1000.0))
    print("  variacao das amostras = %.2f%%" % resultado["variacao_percentual"])
    print("  score de estabilidade = %.2f K/s" %
          (resultado["pontuacao_estavel"] / 1000.0))
    print("  memoria estimada do buffer DP = %.2f MiB" %
          resultado["memoria_dp_mib_estimada"])
    print("  tempo total da busca: %.1f s" % duracao)

    # ---- grava/atualiza o JSON canonico, por dispositivo ----
    chave = device_identity(device, platform)
    dados = {}
    if os.path.exists(args.saida):
        try:
            with open(args.saida, "r", encoding="utf-8") as f:
                dados = json.load(f)
        except Exception:
            dados = {}
    dados.setdefault("formato", 3)
    dados["formato"] = 3
    dados.setdefault("dispositivos", {})
    entrada = dados["dispositivos"].setdefault(chave, {})
    entrada.update({
        "device_name": device.name.strip(),
        "platform_name": platform.name.strip(),
        "driver_version": device.driver_version.strip(),
        "compute_units": int(device.max_compute_units),
        "global_memory_mib": round(mib(global_mem), 1),
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "host": host_platform.platform(),
        "memoria_fracao_usada": args.memoria_fracao,
        "dp_bits_benchmark": args.dp_bits,
        "politica_selecao": {
            "repeticoes_por_configuracao": REPETICOES,
            "limiar_kangaroos": LIMIAR_KANGAROO,
            "limiar_batch": LIMIAR_BATCH,
            "score": "mediana / (1 + 2 * coeficiente_de_variacao)",
        },
        "duracao_busca_segundos": round(duracao, 1),
        "historico_%s" % args.engine: historico,
    })
    entrada.setdefault("recomendado_por_engine", {})[args.engine] = resultado
    if args.engine == "scalar":
        entrada["recomendado"] = resultado  # compatibilidade com perfis antigos
    with open(args.saida, "w", encoding="utf-8") as f:
        json.dump(dados, f, indent=2, ensure_ascii=False)

    print("\nSalvo em: %s" % args.saida)
    print("(o kangaroo.py podera' ler este arquivo para se auto-ajustar)")
    print("Perfil %s salvo separadamente; o perfil do outro motor foi preservado." % args.engine.upper())
    return 0


if __name__ == "__main__":
    sys.exit(main())
