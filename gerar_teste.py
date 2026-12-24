#!/usr/bin/env python3
"""
gerar_teste.py - Cria um "puzzle" de teste: sorteia uma chave privada
dentro do intervalo do puzzle N e mostra a chave publica correspondente,
para voce usar no kangaroo.py e conferir se ele acha a resposta certa.

Uso:
    python gerar_teste.py --puzzle 32
    python gerar_teste.py --puzzle 40 --seed 123
"""

import argparse
import hashlib
import random
import sys

P = 2 ** 256 - 2 ** 32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (GX, GY)
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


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


def pubkey_to_address(point):
    x, y = point
    prefix = b"\x02" if y % 2 == 0 else b"\x03"
    pub = prefix + x.to_bytes(32, "big")
    h = hashlib.sha256(pub).digest()
    r = hashlib.new("ripemd160")
    r.update(h)
    h160 = r.digest()
    return b58check_encode(b"\x00" + h160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzle", type=int, required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 62)
    rng = random.Random(seed)

    a = 1 << (args.puzzle - 1)
    b = (1 << args.puzzle) - 1
    k = rng.randint(a, b)

    Q = py_mul(k, G)
    x, y = Q
    prefix = "02" if y % 2 == 0 else "03"
    pubkey_hex = prefix + "%064x" % x
    addr = pubkey_to_address(Q)

    print("Puzzle de teste gerado (semente usada: %d)" % seed)
    print("Intervalo : 0x%x .. 0x%x" % (a, b))
    print("Chave privada (NAO passe isso ao kangaroo.py, e so' para conferir):")
    print("  0x%064x" % k)
    print("Chave publica (use esta no --pubkey):")
    print("  %s" % pubkey_hex)
    print("Endereco (opcional, para o --address):")
    print("  %s" % addr)
    print()
    print("Comando sugerido:")
    print("  python kangaroo.py --puzzle %d --pubkey %s --address %s --save teste%d.bin"
          % (args.puzzle, pubkey_hex, addr, args.puzzle))


if __name__ == "__main__":
    sys.exit(main())
