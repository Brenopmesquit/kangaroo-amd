#!/usr/bin/env python3
"""
kangaroo.py - Etapa 4: busca Kangaroo na GPU para um puzzle com chave
publica conhecida.

Exemplo (puzzle de teste que voce mesmo cria, veja gerar_teste.py):
    python kangaroo.py --puzzle 32 --pubkey 02ab....  --save teste.bin

Exemplo (puzzle real com chave publica exposta, ex. #135):
    python kangaroo.py --puzzle 135 --pubkey 02...  --address 16RGF... --save p135.bin

Parametros principais: veja --help (python kangaroo.py --help).
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import pickle
import random
import subprocess
import sys
import time
import glob

try:
    import numpy as np
    import pyopencl as cl
except ImportError as e:
    print("Biblioteca faltando:", e)
    print("Rode: pip install numpy pyopencl")
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))

P = 2 ** 256 - 2 ** 32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (GX, GY)

B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
AUTOTUNE_JSON = os.path.join(HERE, "kangaroo_autotune.json")
AUTOTUNE_SCRIPT = os.path.join(HERE, "gpu_autotune.py")
KERNEL_FILES = ("field.cl", "curve.cl", "kangaroo.cl")


def identidade_dispositivo(device, platform):
    return "%s | %s | driver %s" % (
        platform.name.strip(), device.name.strip(), device.driver_version.strip())


def carregar_perfil_autotune(device, platform, engine="scalar", caminho=AUTOTUNE_JSON):
    """Retorna o perfil exato deste dispositivo; nunca reaproveita perfil de outra GPU."""
    try:
        with open(caminho, "r", encoding="utf-8") as f:
            dados = json.load(f)
        chave = identidade_dispositivo(device, platform)
        perfil = dados.get("dispositivos", {}).get(chave, {})
        recomendado = perfil.get("recomendado_por_engine", {}).get(engine, {})
        if not recomendado and engine == "scalar":
            recomendado = perfil.get("recomendado", {})  # formato antigo
        if recomendado.get("kangaroos") and recomendado.get("batch_rounds"):
            return perfil
    except (OSError, ValueError, TypeError):
        pass
    return None


def executar_autotune(device_index, engine="scalar"):
    """Gera o perfil automaticamente quando ainda nao existe perfil para a GPU."""
    if not os.path.isfile(AUTOTUNE_SCRIPT):
        print("Autotune nao encontrado; usando parametros seguros padrao.")
        print("Para calibrar esta GPU, coloque gpu_autotune.py nesta pasta e execute-o.")
        return False
    print("\nNenhum perfil salvo para esta GPU. Iniciando autotune automatico...")
    try:
        resultado = subprocess.run(
            [sys.executable, AUTOTUNE_SCRIPT, "--device", str(device_index),
             "--engine", engine, "--saida", AUTOTUNE_JSON], check=False)
        return resultado.returncode == 0
    except OSError as exc:
        print("Nao foi possivel iniciar o autotune: %s" % exc)
        return False


def localizar_kernel(nome):
    """Aceita os nomes canonicos e nomes com sufixo adicionados no upload."""
    caminho = os.path.join(HERE, nome)
    if os.path.isfile(caminho):
        return caminho
    candidatos = sorted(glob.glob(os.path.join(HERE, nome[:-3] + "*.cl")))
    if len(candidatos) == 1:
        return candidatos[0]
    raise FileNotFoundError("Arquivo %s nao encontrado (ou ha mais de uma versao)." % nome)


# ----------------------- aritmetica de curva (CPU, so para preparo) --------

def py_add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        lam = 3 * x1 * x1 * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    y3 = (lam * (x1 - x3) - y1) % P
    return (x3, y3)


def py_mul(k, pt):
    k %= N
    r = None
    base = pt
    while k:
        if k & 1:
            r = py_add(r, base)
        base = py_add(base, base)
        k >>= 1
    return r


def py_neg(p):
    if p is None:
        return None
    return (p[0], (-p[1]) % P)


# ------------- montagem rapida dos pontos iniciais (tabela + todos os nucleos) -------------
# r*G e calculado por janelas de 8 bits: para cada janela existe uma tabela com
# d * 2^(8*j) * G (d = 1..255), entao cada canguru custa so' ~5 somas de curva
# em vez de dezenas. O resultado e' identico ao de py_mul(r, G).

JANELA_BITS = 8


def tabela_janelas(bits):
    janelas = (bits + JANELA_BITS - 1) // JANELA_BITS
    tabelas = []
    base = G
    for _ in range(janelas):
        linha = [None] * (1 << JANELA_BITS)
        acc = None
        for d in range(1, 1 << JANELA_BITS):
            acc = py_add(acc, base)
            linha[d] = acc
        tabelas.append(linha)
        for _ in range(JANELA_BITS):
            base = py_add(base, base)
    return tabelas


def mul_g_janelas(r, tabelas):
    acc = None
    mascara = (1 << JANELA_BITS) - 1
    for j, linha in enumerate(tabelas):
        d = (r >> (JANELA_BITS * j)) & mascara
        if d:
            acc = py_add(acc, linha[d])
    return acc


def _trabalho_pontos(tarefa):
    base_pt, rs, bits = tarefa
    tabelas = tabela_janelas(bits)
    return [py_add(base_pt, mul_g_janelas(r, tabelas)) for r in rs]


def gerar_pontos_iniciais(rs, metade, ponto_a, ponto_b, bits, processos=None):
    """Retorna [ponto_a + r*G para rs[:metade]] + [ponto_b + r*G para rs[metade:]].

    Usa todos os nucleos do processador (processos=None) ou o numero indicado.
    """
    n = len(rs)
    if processos is None:
        processos = os.cpu_count() or 1
    processos = max(1, int(processos))
    # blocos pequenos o bastante para balancear a carga entre os nucleos
    tam = max(256, -(-n // (processos * 8)))
    tarefas = []
    for ini in range(0, metade, tam):
        tarefas.append((ponto_a, rs[ini:min(ini + tam, metade)], bits))
    for ini in range(metade, n, tam):
        tarefas.append((ponto_b, rs[ini:min(ini + tam, n)], bits))

    t0 = time.time()
    print("Montando %d pontos iniciais (tabela por janelas; %d processo(s))..." % (n, processos))
    resultados = None
    if processos > 1 and len(tarefas) > 1:
        try:
            feitos = 0
            resultados = []
            proximo_aviso = 0.1
            with multiprocessing.Pool(processes=processos) as pool:
                for parte in pool.imap(_trabalho_pontos, tarefas):
                    resultados.append(parte)
                    feitos += 1
                    if feitos / len(tarefas) >= proximo_aviso:
                        print("  %3d%% (%.0f s)" % (round(100.0 * feitos / len(tarefas)), time.time() - t0))
                        proximo_aviso += 0.1
        except Exception as e:
            print("Aviso: montagem paralela falhou (%s); refazendo em um unico processo." % e)
            resultados = None
    if resultados is None:
        resultados = [_trabalho_pontos(t) for t in tarefas]
    pontos = [p for parte in resultados for p in parte]
    print("Pontos iniciais prontos em %.1f s." % (time.time() - t0))
    return pontos


def derivar_chave_colisao(a, d_tame, d_wild, pontos_opostos=False):
    """Deriva k para P_tame=P_wild ou P_tame=-P_wild, respectivamente."""
    if pontos_opostos:
        return (a - d_tame - d_wild) % N
    return (a + d_tame - d_wild) % N


def sqrt_mod_p(a):
    # p % 4 == 3, entao a raiz e a^((p+1)/4)
    return pow(a, (P + 1) // 4, P)


def decompress_pubkey(hexstr):
    """Decodifica e valida uma chave secp256k1 comprimida ou nao comprimida."""
    try:
        b = bytes.fromhex(hexstr)
    except (TypeError, ValueError) as exc:
        raise ValueError("Chave publica nao e hexadecimal valido") from exc

    if len(b) == 33:
        prefix = b[0]
        if prefix not in (0x02, 0x03):
            raise ValueError("Prefixo comprimido invalido (esperado 02 ou 03)")
        x = int.from_bytes(b[1:], "big")
        if x >= P:
            raise ValueError("Coordenada X da chave publica esta fora do campo")
        y2 = (pow(x, 3, P) + 7) % P
        y = sqrt_mod_p(y2)
        if (y * y) % P != y2:
            raise ValueError("A chave publica comprimida nao representa um ponto da curva")
        if (y & 1) != (prefix & 1):
            y = P - y
        if y >= P or (y & 1) != (prefix & 1):
            raise ValueError("Paridade invalida para a coordenada Y")
        return (x, y)

    if len(b) == 65:
        if b[0] != 0x04:
            raise ValueError("Prefixo nao comprimido invalido (esperado 04)")
        x = int.from_bytes(b[1:33], "big")
        y = int.from_bytes(b[33:], "big")
        if x >= P or y >= P:
            raise ValueError("Coordenada da chave publica esta fora do campo")
        if (y * y - x * x * x - 7) % P != 0:
            raise ValueError("A chave publica nao pertence a curva secp256k1")
        return (x, y)

    raise ValueError("Chave publica em formato invalido (esperado 33 ou 65 bytes)")


# ----------------------- endereco (so para conferencia opcional) -----------

def b58check_encode(payload):
    chk = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    data = payload + chk
    n = int.from_bytes(data, "big")
    out = ""
    while n > 0:
        n, r = divmod(n, 58)
        out = B58[r] + out
    pad = 0
    for byte in data:
        if byte == 0:
            pad += 1
        else:
            break
    return "1" * pad + out


def pubkey_to_address(point, compressed=True):
    x, y = point
    if compressed:
        prefix = b"\x02" if y % 2 == 0 else b"\x03"
        pub = prefix + x.to_bytes(32, "big")
    else:
        pub = b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")
    h = hashlib.sha256(pub).digest()
    ripemd = hashlib.new("ripemd160")
    ripemd.update(h)
    h160 = ripemd.digest()
    return b58check_encode(b"\x00" + h160)


# ----------------------- conversao de/para buffers da GPU -------------------

def to_limbs(vals):
    buf = b"".join((v % (2 ** 256)).to_bytes(32, "little") for v in vals)
    return np.frombuffer(buf, dtype=np.uint32).copy()


def from_limbs_one(arr, i=0):
    b = arr[i * 8:(i + 1) * 8].tobytes()
    return int.from_bytes(b, "little")


def pt_to_arr(p):
    arr = np.zeros(17, dtype=np.uint32)
    if p is None:
        arr[16] = 1
    else:
        arr[0:8] = to_limbs([p[0]])
        arr[8:16] = to_limbs([p[1]])
    return arr


def pts_to_arr(pts):
    out = np.zeros(len(pts) * 17, dtype=np.uint32)
    for i, p in enumerate(pts):
        out[i * 17:(i + 1) * 17] = pt_to_arr(p)
    return out


def arr_to_pt(arr, i):
    if arr[i * 17 + 16] != 0:
        return None
    x = from_limbs_one(arr[i * 17:i * 17 + 8])
    y = from_limbs_one(arr[i * 17 + 8:i * 17 + 16])
    return (x, y)


# ----------------------- tabela de saltos -----------------------------------

def montar_tabela_saltos(w_bits, s_bits, seed):
    """S = 2**s_bits saltos. Tamanho medio perto de sqrt(2^w_bits)/2,
    como de costume no Kangaroo (Pollard). d[i] = 2**e, e escolhido
    perto de w_bits/2, variando por salto para nao ciclar."""
    rng = random.Random(seed ^ 0xA5A5A5A5)
    s = 1 << s_bits
    meio = max(2, w_bits // 2)
    exps = [max(1, meio - 2 + (i % 5)) for i in range(s)]
    dists = [rng.getrandbits(exps[i]) | (1 << (exps[i] - 1)) for i in range(s)]
    pts = [py_mul(d, G) for d in dists]
    return dists, pts


# ----------------------- estado salvo em disco ------------------------------

def salvar_estado(path, estado):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(estado, f)
    os.replace(tmp, path)


def carregar_estado(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ----------------------- programa principal ---------------------------------

def main():
    ap = argparse.ArgumentParser(description="Busca Kangaroo na GPU (OpenCL)")
    ap.add_argument("--puzzle", type=int, required=True,
                     help="Numero do puzzle N: intervalo [2^(N-1), 2^N - 1]")
    ap.add_argument("--engine", choices=("scalar", "batch32", "batch64"), default="scalar",
                     help="scalar = kernel original; batch32/batch64 = inversao em lote experimental")
    ap.add_argument("--inverse-mode", choices=("stable", "chain"), default="stable",
                     help="stable = inversao original; chain = cadeia secp256k1 experimental (exige selftest GPU)")
    ap.add_argument("--pubkey", required=True,
                     help="Chave publica em hex (33 bytes comprimida ou 65 nao comprimida)")
    ap.add_argument("--address", default=None,
                     help="Endereco para conferir no final (opcional)")
    ap.add_argument("--start", default=None, help="Inicio do intervalo em hex (opcional)")
    ap.add_argument("--end", default=None, help="Fim do intervalo em hex (opcional)")
    ap.add_argument("--kangaroos", type=int, default=None,
                     help="Quantidade total de cangurus (sobrescreve o autotune)")
    ap.add_argument("--dp-bits", type=int, default=None,
                     help="Bits zerados no x para virar ponto distinguido "
                          "(padrao: calculado a partir do --puzzle)")
    ap.add_argument("--table-bits", type=int, default=None,
                     help="log2 do tamanho da tabela de saltos "
                          "(padrao: calculado a partir do --puzzle)")
    ap.add_argument("--device", type=int, default=0, help="Indice do dispositivo OpenCL")
    ap.add_argument("--work-group", default=None,
                     help="Tamanho local OpenCL (ex.: 64, 128, 256 ou auto; sobrescreve o autotune)")
    ap.add_argument("--no-autotune", action="store_true",
                     help="Nao executa autotune automaticamente se nao houver perfil salvo")
    ap.add_argument("--save", default="kangaroo_estado.bin", help="Arquivo de progresso")
    ap.add_argument("--seed", type=int, default=None, help="Semente (padrao: aleatoria)")
    ap.add_argument("--report-every", type=int, default=500,
                     help="A cada quantas rodadas completas mostrar status e salvar")
    ap.add_argument("--batch-rounds", type=int, default=None,
                     help="Rodadas por lote (sobrescreve o autotune; intervalo 1 a 4096)")
    ap.add_argument("--max-saltos", type=int, default=0,
                     help="Limite de rodadas completas (0 = sem limite; mantido por compatibilidade)")
    args = ap.parse_args()
    batch_width = 64 if args.engine == "batch64" else (32 if args.engine == "batch32" else 1)
    is_batch = args.engine in ("batch32", "batch64")

    # Validacoes para evitar configuracoes que causariam erros ou alocacoes invalidas.
    if args.puzzle < 1:
        ap.error("--puzzle precisa ser maior que zero")
    if args.kangaroos is not None and args.kangaroos < 2:
        ap.error("--kangaroos precisa ser pelo menos 2")
    if args.kangaroos is not None and args.kangaroos > 0x7FFFFFFF:
        ap.error("--kangaroos nao pode exceder 2^31-1 (layout do registro DP)")
    if args.dp_bits is not None and not (1 <= args.dp_bits <= 32):
        ap.error("--dp-bits precisa estar entre 1 e 32")
    if args.table_bits is not None and not (1 <= args.table_bits <= 16):
        ap.error("--table-bits precisa estar entre 1 e 16")
    if args.report_every < 1:
        ap.error("--report-every precisa ser maior que zero")
    if args.batch_rounds is not None and not (1 <= args.batch_rounds <= 4096):
        ap.error("--batch-rounds precisa estar entre 1 e 4096")
    if args.work_group is not None and args.work_group.lower() != "auto":
        try:
            args.work_group = int(args.work_group)
        except ValueError:
            ap.error("--work-group deve ser auto ou um inteiro positivo")
        if args.work_group < 1:
            ap.error("--work-group deve ser positivo")
    if args.max_saltos < 0:
        ap.error("--max-saltos nao pode ser negativo")

    a = (1 << (args.puzzle - 1)) if args.start is None else int(args.start, 16)
    b = ((1 << args.puzzle) - 1) if args.end is None else int(args.end, 16)
    if a < 0 or b < a:
        ap.error("Intervalo invalido: --start precisa ser menor ou igual a --end")
    if b >= N:
        ap.error("O fim do intervalo precisa ser menor que a ordem N da secp256k1")

    w = b - a + 1
    w_bits = w.bit_length()
    print("Puzzle %d | intervalo: 0x%x .. 0x%x (W = %s, %d valores)" % (
        args.puzzle, a, b, hex(w), w))

    # Parametros ligados ao tamanho do problema (independentes da GPU).
    if args.dp_bits is None:
        args.dp_bits = max(6, min(24, w_bits // 2 - 2))
    if args.table_bits is None:
        args.table_bits = 7 if w_bits <= 40 else 6

    try:
        Q = decompress_pubkey(args.pubkey)
    except ValueError as exc:
        print("ERRO na chave publica: %s" % exc)
        return 1
    qx, qy = Q
    if (qy * qy - qx ** 3 - 7) % P != 0:
        print("ERRO: a chave publica informada nao esta na curva secp256k1.")
        return 1

    def finalizar_solucao(k):
        """Mostra e grava o resultado, validando chave e endereco informado."""
        print("\nCOLISAO encontrada!")
        print("Chave privada: 0x%064x" % k)
        ok_curve = (py_mul(k, G) == Q)
        ok_range = (a <= k <= b)
        ok = ok_curve and ok_range
        print("Verificacao k*G == chave publica: %s" % ("OK" if ok_curve else "FALHOU"))
        print("Verificacao dentro do intervalo: %s" % ("OK" if ok_range else "FALHOU"))

        addr_ok = None
        addr_c = pubkey_to_address(Q, compressed=True)
        addr_u = pubkey_to_address(Q, compressed=False)
        if args.address:
            addr_ok = args.address in (addr_c, addr_u)
            print("Endereco calculado: %s / %s  ==  informado (%s): %s"
                  % (addr_c, addr_u, args.address, "OK" if addr_ok else "NAO BATE"))
            ok = ok and addr_ok

        with open("resultado.txt", "w", encoding="utf-8") as f:
            f.write("puzzle=%d\n" % args.puzzle)
            f.write("pubkey=%s\n" % args.pubkey)
            f.write("chave_privada_hex=0x%064x\n" % k)
            f.write("verificacao_ok=%s\n" % ok)
            f.write("endereco_comprimido=%s\n" % addr_c)
            f.write("endereco_nao_comprimido=%s\n" % addr_u)
            if args.address:
                f.write("endereco_informado=%s\n" % args.address)
                f.write("endereco_ok=%s\n" % addr_ok)
        print("Resultado salvo em resultado.txt")
        return 0 if ok else 1

    # Normaliza: Q' = Q - a*G  => k' = k - a, 0 <= k' < W
    aG = py_mul(a, G)
    Qline = py_add(Q, py_neg(aG))

    devs = []
    for platform in cl.get_platforms():
        try:
            for device in platform.get_devices():
                devs.append((platform, device))
        except Exception:
            pass
    if not devs or args.device < 0 or args.device >= len(devs):
        print("Dispositivo OpenCL %d nao encontrado." % args.device)
        return 1
    platform, dev = devs[args.device]
    print("Dispositivo OpenCL: %s | %s" % (platform.name.strip(), dev.name.strip()))
    print("Driver: %s | Compute Units: %s | Memoria: %.0f MiB" % (
        dev.driver_version.strip(), dev.max_compute_units,
        dev.global_mem_size / (1024.0 ** 2)))

    # Cada motor tem perfil proprio: Scalar e Batch32 nunca compartilham
    # parametros. Perfis antigos continuam valendo para Scalar.
    perfil = None if args.inverse_mode == "chain" else carregar_perfil_autotune(
        dev, platform, args.engine)
    precisa_autotune = (args.kangaroos is None or args.batch_rounds is None or
                        args.work_group is None)
    if (args.engine != "batch64" and args.inverse_mode == "stable" and perfil is None and
            not args.no_autotune and precisa_autotune):
        if executar_autotune(args.device, args.engine):
            perfil = carregar_perfil_autotune(dev, platform, args.engine)
    recomendado = {}
    if perfil:
        recomendado = perfil.get("recomendado_por_engine", {}).get(args.engine, {})
        if not recomendado and args.engine == "scalar":
            recomendado = perfil.get("recomendado", {})

    # Prioridade: linha de comando > perfil desta GPU > padrao conservador.
    if args.kangaroos is None:
        padrao_n = 524288 if args.engine == "batch64" else (131072 if args.engine == "batch32" else 4096)
        args.kangaroos = int(recomendado.get("kangaroos", padrao_n))
    if args.batch_rounds is None:
        padrao_rounds = 16 if args.engine == "batch64" else 8
        args.batch_rounds = int(recomendado.get("batch_rounds", padrao_rounds))
    if args.work_group is None:
        wg_json = recomendado.get("work_group", 256 if args.engine == "batch64" else "auto")
        args.work_group = None if wg_json == "auto" else int(wg_json)
    elif isinstance(args.work_group, str) and args.work_group.lower() == "auto":
        args.work_group = None

    if args.kangaroos < 2:
        print("Perfil invalido: kangaroos precisa ser pelo menos 2.")
        return 1
    if not (1 <= args.batch_rounds <= 4096):
        print("Perfil invalido: batch_rounds fora do intervalo 1..4096.")
        return 1
    if is_batch:
        if args.kangaroos < batch_width:
            print("ERRO: %s exige pelo menos %d cangurus." % (args.engine, batch_width))
            return 1
        if args.kangaroos % batch_width:
            novo_total = ((args.kangaroos + batch_width - 1) // batch_width) * batch_width
            print("Ajustando cangurus de %d para %d (multiplo de %d)." %
                  (args.kangaroos, novo_total, batch_width))
            args.kangaroos = novo_total

    global_items = args.kangaroos // batch_width if is_batch else args.kangaroos
    if args.work_group is not None:
        max_wg = int(dev.max_work_group_size)
        if args.work_group > max_wg or global_items % args.work_group != 0:
            print("Aviso: work_group %d nao e compativel com esta GPU/tamanho; usando auto." % args.work_group)
            args.work_group = None

    origem = "perfil autotune %s" % args.engine if recomendado else "padrao conservador"
    print("Configuracao (%s): kangaroos=%d | batch_rounds=%d | work_group=%s" % (
        origem, args.kangaroos, args.batch_rounds,
        "auto" if args.work_group is None else args.work_group))
    print("DP bits: %d | tabela: %d saltos" % (args.dp_bits, 1 << args.table_bits))

    # Evita que um perfil antigo/JSON editado tente alocar um buffer maior
    # que o limite de uma alocacao ou uma fracao excessiva da memoria global.
    dp_buffer_bytes = args.batch_rounds * args.kangaroos * 17 * 4 + args.batch_rounds * 4
    prefix_buffer_bytes = args.kangaroos * 8 * 4 if is_batch else 0
    if prefix_buffer_bytes > int(dev.max_mem_alloc_size):
        print("Buffer auxiliar do motor em lote excede max_mem_alloc_size da GPU.")
        return 1
    if dp_buffer_bytes > int(dev.max_mem_alloc_size):
        print("Configuracao excede max_mem_alloc_size da GPU para o buffer DP.")
        print("Reduza --batch-rounds ou --kangaroos, ou rode o autotune novamente.")
        return 1
    if dp_buffer_bytes + prefix_buffer_bytes > int(dev.global_mem_size * 0.60):
        print("Configuracao exige mais de 60%% da memoria global para buffers de DP/auxiliares.")
        print("Reduza --batch-rounds ou --kangaroos, ou rode o autotune novamente.")
        return 1

    ctx = cl.Context([dev])
    queue = cl.CommandQueue(ctx)

    fonte = ""
    arquivos_kernel = ("field.cl", "curve.cl",
                       "kangaroo_batch.cl" if is_batch else "kangaroo.cl")
    for nome in arquivos_kernel:
        with open(localizar_kernel(nome), "r", encoding="utf-8") as f:
            fonte += f.read() + "\n"
    print("Compilando kernels (%s)..." % args.engine)
    build_options = ["-DSTABLEPLUS2_INV_CHAIN"] if args.inverse_mode == "chain" else []
    if is_batch:
        build_options.append("-DSTABLEPLUS2_BATCH_WIDTH=%d" % batch_width)
    try:
        prg = cl.Program(ctx, fonte).build(options=build_options)
    except Exception as e:
        print("ERRO de compilacao:")
        print(e)
        return 1
    print("Compilacao: ok")

    kernel_name = "kangaroo_jump_batch" if is_batch else "kangaroo_jump"
    k_jump = cl.Kernel(prg, kernel_name)
    if args.work_group is not None:
        kernel_max_wg = int(k_jump.get_work_group_info(
            cl.kernel_work_group_info.WORK_GROUP_SIZE, dev))
        if args.work_group > kernel_max_wg:
            print("Aviso: work_group excede o limite deste kernel; usando auto.")
            args.work_group = None
    mf = cl.mem_flags

    n = args.kangaroos
    if n % 2 != 0:
        n += 1
    if is_batch and n % batch_width:
        n = ((n + batch_width - 1) // batch_width) * batch_width
    if n > 0x7FFFFFFF:
        print("ERRO: total de cangurus excede o limite do campo de indice DP (31 bits).")
        return 1
    kernel_revision = "stableplus2-%s-%s-v1" % (args.engine, args.inverse_mode)
    global_items = n // batch_width if is_batch else n
    if args.work_group is not None and global_items % args.work_group != 0:
        print("Aviso: quantidade de work-items nao e divisivel pelo work_group; usando auto.")
        args.work_group = None
    metade = n // 2
    dp_mask = (1 << args.dp_bits) - 1
    pubkey_fingerprint = "%064x%064x" % (qx, qy)
    dp_dict = {}        # (x << 1) | paridade_y -> (dist, tipo, indice)
    saltos_totais = 0
    seed = args.seed
    estado_carregado = False

    def preservar_checkpoint_incompativel():
        """Nao sobrescreve silenciosamente um progresso que nao pode retomar."""
        if not os.path.isfile(args.save):
            return None
        sufixo = time.strftime("%Y%m%d-%H%M%S")
        backup_base = "%s.incompativel-%s" % (args.save, sufixo)
        backup = backup_base + ".bak"
        indice = 1
        while os.path.exists(backup):
            backup = "%s-%d.bak" % (backup_base, indice)
            indice += 1
        os.replace(args.save, backup)
        return backup

    if os.path.exists(args.save):
        try:
            est = carregar_estado(args.save)
            motivo = None
            if not isinstance(est, dict) or est.get("state_version") != 2:
                motivo = "checkpoint antigo ou sem metadados de seguranca"
            elif est.get("engine", "scalar") != args.engine:
                motivo = "motor (scalar/batch32/batch64) diferente do checkpoint"
            elif est.get("inverse_mode", "stable") != args.inverse_mode:
                motivo = "modo de inversao diferente do checkpoint"
            elif est.get("kernel_revision", "stableplus2-scalar-stable-v1") != kernel_revision:
                motivo = "revisao do kernel diferente do checkpoint"
            elif est.get("puzzle") != args.puzzle or est.get("a") != a or est.get("b") != b:
                motivo = "puzzle/intervalo diferente"
            elif est.get("pubkey_fingerprint") != pubkey_fingerprint:
                motivo = "chave publica diferente"
            elif est.get("kangaroos") != n:
                motivo = "quantidade de cangurus diferente"
            elif est.get("dp_bits") != args.dp_bits or est.get("table_bits") != args.table_bits:
                motivo = "DP bits ou tabela de saltos diferente"

            seed_salva = est.get("seed") if isinstance(est, dict) else None
            if motivo is None and (not isinstance(seed_salva, int) or seed_salva < 0):
                motivo = "semente ausente ou invalida no checkpoint"
            if motivo is None and args.seed is not None and int(args.seed) != seed_salva:
                motivo = "semente informada diferente da semente salva"

            if motivo is None:
                pts_h = np.asarray(est.get("pts"))
                dist_h = np.asarray(est.get("dist"))
                tipo = np.asarray(est.get("tipo"))
                if (pts_h.dtype != np.uint32 or pts_h.ndim != 1 or pts_h.size != n * 17 or
                        dist_h.dtype != np.uint32 or dist_h.ndim != 1 or dist_h.size != n * 8 or
                        tipo.dtype != np.uint32 or tipo.ndim != 1 or tipo.size != n or
                        np.any(tipo[:metade] != 0) or np.any(tipo[metade:] != 1)):
                    motivo = "dimensoes ou tipos dos buffers invalidos"

            if motivo is None:
                dados_dp = est.get("dp_dict", {})
                if not isinstance(dados_dp, dict):
                    motivo = "tabela de pontos distinguidos invalida"
                else:
                    # Confere o formato novo: chave de 257 bits (X + paridade Y).
                    for chave_dp, valor_dp in dados_dp.items():
                        x_dp = (chave_dp >> 1) if isinstance(chave_dp, int) else P
                        if (not isinstance(chave_dp, int) or chave_dp < 0 or chave_dp >= (1 << 257) or
                                x_dp >= P or
                                not isinstance(valor_dp, (tuple, list)) or len(valor_dp) != 3 or
                                not isinstance(valor_dp[0], (int, np.integer)) or int(valor_dp[0]) < 0 or
                                int(valor_dp[0]) >= (1 << 256) or
                                not isinstance(valor_dp[1], (int, np.integer)) or int(valor_dp[1]) not in (0, 1) or
                                not isinstance(valor_dp[2], (int, np.integer)) or not 0 <= int(valor_dp[2]) < n):
                            motivo = "formato da tabela DP incompativel"
                            break

            if motivo is None:
                pts_h = np.ascontiguousarray(pts_h)
                dist_h = np.ascontiguousarray(dist_h)
                tipo = np.ascontiguousarray(tipo)
                dp_dict = dados_dp
                saltos_totais = int(est.get("saltos_totais", 0))
                seed = seed_salva
                estado_carregado = True
                print("Progresso retomado de '%s' (%d rodadas acumuladas)."
                      % (args.save, saltos_totais))
            else:
                print("Checkpoint ignorado: %s. Um novo estado sera iniciado." % motivo)
                backup = preservar_checkpoint_incompativel()
                if backup:
                    print("Checkpoint anterior preservado em '%s'." % backup)
        except Exception as e:
            print("Nao consegui ler o arquivo de save (%s); comecando do zero." % e)
            try:
                backup = preservar_checkpoint_incompativel()
                if backup:
                    print("Arquivo anterior preservado em '%s'." % backup)
            except OSError as backup_error:
                print("ERRO: nao foi possivel preservar o checkpoint: %s" % backup_error)
                return 1

    if not estado_carregado:
        seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 62)
        # domesticados: comecam perto do meio do intervalo; selvagens, perto
        # da chave publica. Cada canguru recebe um deslocamento aleatorio
        # DISTINTO (r_i*G), senao todos os do mesmo tipo fariam o mesmo
        # caminho para sempre (jump depende so' da posicao atual).
        m = w // 2
        mG = py_mul(m, G)
        offset_bits = max(8, min(40, w_bits // 2 + 4))
        rng_init = random.Random(seed ^ 0x51A1)
        rs_init = [rng_init.getrandbits(offset_bits) for _ in range(n)]
        pts0 = gerar_pontos_iniciais(rs_init, metade, mG, Qline, offset_bits)
        dist0 = [m + r for r in rs_init[:metade]] + rs_init[metade:]
        tipo = np.array([0] * metade + [1] * (n - metade), dtype=np.uint32)
        pts_h = pts_to_arr(pts0)
        dist_h = to_limbs(dist0)

    def montar_estado(pts_snapshot, dist_snapshot, solucao=None):
        estado = {
            "state_version": 2,
            "engine": args.engine,
            "inverse_mode": args.inverse_mode,
            "kernel_revision": kernel_revision,
            "puzzle": args.puzzle,
            "a": a,
            "b": b,
            "pubkey_fingerprint": pubkey_fingerprint,
            "kangaroos": n,
            "dp_bits": args.dp_bits,
            "table_bits": args.table_bits,
            "seed": int(seed),
            "pts": pts_snapshot,
            "dist": dist_snapshot,
            "tipo": tipo,
            "dp_dict": dp_dict,
            "saltos_totais": int(saltos_totais),
        }
        if solucao is not None:
            estado["solucao"] = int(solucao)
        return estado

    if estado_carregado and est.get("solucao") is not None:
        solucao_salva = int(est["solucao"])
        if a <= solucao_salva <= b and 0 <= solucao_salva < N and py_mul(solucao_salva, G) == Q:
            print("Checkpoint ja contem uma solucao validada.")
            return finalizar_solucao(solucao_salva)
        print("Aviso: solucao gravada no checkpoint nao passou na validacao; sera ignorada.")

    print("Semente desta sessao: %d" % seed)
    dists_tab, pts_tab = montar_tabela_saltos(w_bits, args.table_bits, seed)
    s = len(dists_tab)
    jumpPts_h = pts_to_arr(pts_tab)
    jumpDist_h = to_limbs(dists_tab)

    # Os kernels recebem as tabelas no espaco __constant__. Evita falha tardia
    # de alocacao em GPUs cujo limite de buffer constante e menor que a tabela.
    max_const = int(getattr(dev, "max_constant_buffer_size", 0) or 0)
    if max_const:
        if jumpPts_h.nbytes > max_const or jumpDist_h.nbytes > max_const:
            print("Tabela de saltos excede max_constant_buffer_size (%d bytes)." % max_const)
            print("Reduza --table-bits.")
            return 1

    if args.work_group is not None and global_items % args.work_group != 0:
        print("Aviso: o estado salvo tem quantidade de work-items incompatível com work_group; usando auto.")
        args.work_group = None
    dp_buffer_bytes_real = args.batch_rounds * n * 17 * 4 + args.batch_rounds * 4
    prefix_buffer_bytes_real = n * 8 * 4 if is_batch else 0
    if (dp_buffer_bytes_real > int(dev.max_mem_alloc_size) or
            prefix_buffer_bytes_real > int(dev.max_mem_alloc_size) or
            dp_buffer_bytes_real + prefix_buffer_bytes_real > int(dev.global_mem_size * 0.60)):
        print("O tamanho do estado retomado exige buffers grandes demais para esta GPU.")
        print("Use --batch-rounds menor ou inicie sem o arquivo de save atual.")
        return 1

    pts_d = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=pts_h)
    dist_d = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=dist_h)
    jp_d = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=jumpPts_h)
    jd_d = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=jumpDist_h)
    # Buffer compacto: cada slot comporta ate n DPs, mas somente os validos
    # sao transferidos. Registro: X[8], distancia[8], indice + paridade Y.
    batch_records_bytes = args.batch_rounds * n * 17 * 4
    batch_records_d = cl.Buffer(ctx, mf.WRITE_ONLY, size=batch_records_bytes)
    dp_counts_h = np.zeros(args.batch_rounds, dtype=np.uint32)
    dp_counts_d = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=dp_counts_h)
    prefix_products_d = None
    if is_batch:
        prefix_products_d = cl.Buffer(ctx, mf.READ_WRITE, size=n * 8 * 4)

    print("Motor: %s | inversao: %s" % (args.engine, args.inverse_mode))
    if is_batch:
        print("Batch inversion: %d cangurus por work-item; 1 inversao por grupo." % batch_width)
    if args.inverse_mode == "chain":
        print("AVISO: cadeia de inversao experimental; use somente apos selftest GPU OK.")
    print("Cangurus: %d (%d domesticados, %d selvagens) | tabela de saltos: %d"
          % (n, metade, n - metade, s))
    print("DP bits: %d | lote: %d rodadas | Ctrl+C para salvar e sair\n"
          % (args.dp_bits, args.batch_rounds))
    print("Medicao: cada rodada movimenta todos os %d cangurus." % n)

    chave_encontrada = None
    t0 = time.perf_counter()
    saltos_desde_status = 0
    saltos_sessao = 0            # so os saltos desta execucao (para a velocidade)
    def processar_registros_dp(quantidade_rodadas, counts, registros_por_slot):
        nonlocal chave_encontrada
        for slot in range(quantidade_rodadas):
            quantidade = int(counts[slot])
            if quantidade == 0:
                continue
            registros = registros_por_slot[slot]
            if quantidade > n:
                raise RuntimeError("Contador DP excedeu a capacidade do slot.")
            for i in range(quantidade):
                rec = i * 17
                x = int.from_bytes(registros[rec:rec + 8].tobytes(), "little")
                d = int.from_bytes(registros[rec + 8:rec + 16].tobytes(), "little")
                token = int(registros[rec + 16])
                paridade_y = (token >> 31) & 1
                indice_canguru = token & 0x7FFFFFFF
                if indice_canguru >= n:
                    raise RuntimeError("Indice de canguru invalido em registro DP.")
                t = int(tipo[indice_canguru])
                chave_dp = (x << 1) | paridade_y

                # Mesma coordenada X pode representar P ou -P. A paridade
                # permite distinguir os dois casos e calcular a chave correta.
                for chave_anterior, colisao_inversa in (
                    (chave_dp, False), (chave_dp ^ 1, True)
                ):
                    anterior = dp_dict.get(chave_anterior)
                    if anterior is None:
                        continue
                    d_prev, t_prev, _ = anterior
                    if t_prev == t:
                        continue
                    if t == 0:
                        d_tame, d_wild = d, d_prev
                    else:
                        d_tame, d_wild = d_prev, d

                    k = derivar_chave_colisao(
                        a, d_tame, d_wild, pontos_opostos=colisao_inversa)
                    if a <= k <= b and py_mul(k, G) == Q:
                        chave_encontrada = k
                        return

                # Mantem o primeiro registro de cada ponto/paridade. Isso
                # limita duplicatas da mesma classe sem descartar a classe -P.
                if chave_dp not in dp_dict:
                    dp_dict[chave_dp] = (d, t, indice_canguru)

    lote_enfileirado = 0
    try:
        while True:
            if args.max_saltos:
                restantes = args.max_saltos - saltos_totais
                if restantes <= 0:
                    print("Limite de rodadas completas atingido sem solucao.")
                    break
                rodadas_lote = min(args.batch_rounds, restantes)
            else:
                rodadas_lote = args.batch_rounds

            lote_enfileirado = 0
            dp_counts_h.fill(0)
            cl.enqueue_copy(queue, dp_counts_d, dp_counts_h)
            for slot in range(rodadas_lote):
                local_size = None if args.work_group is None else (args.work_group,)
                if is_batch:
                    k_jump(queue, (n // batch_width,), local_size, pts_d, dist_d, jp_d, jd_d,
                           np.uint32(s), np.uint32(dp_mask), batch_records_d,
                           dp_counts_d, np.uint32(slot), prefix_products_d, np.uint32(n))
                else:
                    k_jump(queue, (n,), local_size, pts_d, dist_d, jp_d, jd_d,
                           np.uint32(s), np.uint32(dp_mask), batch_records_d,
                           dp_counts_d, np.uint32(slot))
                lote_enfileirado += 1
                saltos_totais += 1
                saltos_sessao += 1
                saltos_desde_status += 1

            # Lê os contadores primeiro e transfere somente os DPs existentes.
            cl.enqueue_copy(queue, dp_counts_h, dp_counts_d, is_blocking=True)
            registros_por_slot = {}
            for slot in range(lote_enfileirado):
                quantidade = int(dp_counts_h[slot])
                if quantidade > n:
                    raise RuntimeError("Contador DP excedeu a capacidade do slot.")
                if quantidade:
                    registros = np.empty(quantidade * 17, dtype=np.uint32)
                    offset = slot * n * 17 * 4
                    cl.enqueue_copy(queue, registros, batch_records_d,
                                    src_offset=offset, is_blocking=False)
                    registros_por_slot[slot] = registros
            if registros_por_slot:
                queue.finish()
            processar_registros_dp(lote_enfileirado, dp_counts_h, registros_por_slot)
            lote_enfileirado = 0

            if chave_encontrada is not None:
                break

            if saltos_desde_status >= args.report_every:
                dt = time.perf_counter() - t0
                rodadas_s = saltos_sessao / dt if dt > 0 else 0.0
                saltos_individuais_s = rodadas_s * n
                print(
                    "[%6.0fs] %.2f K saltos individuais/s | %.2f rodadas/s "
                    "| rodadas acumuladas: %d | DPs: %d"
                    % (
                        dt,
                        saltos_individuais_s / 1000.0,
                        rodadas_s,
                        saltos_totais,
                        len(dp_dict),
                    )
                )
                saltos_desde_status = 0

                cl.enqueue_copy(queue, pts_h, pts_d, is_blocking=True)
                cl.enqueue_copy(queue, dist_h, dist_d, is_blocking=True)
                salvar_estado(args.save, montar_estado(pts_h, dist_h))

            if args.max_saltos and saltos_totais >= args.max_saltos:
                print("Limite de rodadas completas atingido sem solucao.")
                cl.enqueue_copy(queue, pts_h, pts_d, is_blocking=True)
                cl.enqueue_copy(queue, dist_h, dist_d, is_blocking=True)
                salvar_estado(args.save, montar_estado(pts_h, dist_h))
                break

    except KeyboardInterrupt:
        print("\nInterrompido. Salvando progresso...")
        queue.finish()
        if lote_enfileirado > 0:
            cl.enqueue_copy(queue, dp_counts_h, dp_counts_d, is_blocking=True)
            registros_por_slot = {}
            for slot in range(lote_enfileirado):
                quantidade = int(dp_counts_h[slot])
                if quantidade > n:
                    raise RuntimeError("Contador DP excedeu a capacidade do slot.")
                if quantidade:
                    registros = np.empty(quantidade * 17, dtype=np.uint32)
                    offset = slot * n * 17 * 4
                    cl.enqueue_copy(queue, registros, batch_records_d,
                                    src_offset=offset, is_blocking=False)
                    registros_por_slot[slot] = registros
            if registros_por_slot:
                queue.finish()
            processar_registros_dp(lote_enfileirado, dp_counts_h, registros_por_slot)
        cl.enqueue_copy(queue, pts_h, pts_d, is_blocking=True)
        cl.enqueue_copy(queue, dist_h, dist_d, is_blocking=True)
        if chave_encontrada is not None:
            salvar_estado(args.save, montar_estado(pts_h, dist_h, chave_encontrada))
            return finalizar_solucao(chave_encontrada)
        salvar_estado(args.save, montar_estado(pts_h, dist_h))
        print("Progresso salvo em '%s' (%d rodadas, %d DPs)." % (
            args.save, saltos_totais, len(dp_dict)))
        return 0

    if chave_encontrada is None:
        return 0

    cl.enqueue_copy(queue, pts_h, pts_d, is_blocking=True)
    cl.enqueue_copy(queue, dist_h, dist_d, is_blocking=True)
    salvar_estado(args.save, montar_estado(pts_h, dist_h, chave_encontrada))
    return finalizar_solucao(chave_encontrada)


if __name__ == "__main__":
    sys.exit(main())