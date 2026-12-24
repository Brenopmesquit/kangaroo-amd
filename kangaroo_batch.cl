// StablePlus2 - caminhada com inversao modular em lote (N pontos por work-item, N = STABLEPLUS2_BATCH_WIDTH).
// A largura e definida na compilacao: -DSTABLEPLUS2_BATCH_WIDTH=32 ou 64 (padrao do arquivo: 32).
// Base matematica: field.cl + curve.cl originais do StablePlus.
//
// Diferenca para o kernel escalar:
//   - Cada work-item processa N cangurus em sequencia.
//   - Os denominadores das N somas sao combinados em um produto.
//   - Uma unica fe_inv() recupera os N inversos por uma passagem reversa.
//
// IMPORTANTE: os casos excepcionais (ponto no infinito, pontos iguais,
// pontos opostos e y=0) sao classificados explicitamente. Denominadores
// que nao precisam de inversao usam 1 apenas como elemento neutro do produto;
// isso NAO substitui a formula matematica desses casos.

#ifndef STABLEPLUS2_BATCH_WIDTH
#define STABLEPLUS2_BATCH_WIDTH 32
#endif

static pt pt_load_jump_batch(__constant const uint *p)
{
    pt r;
    for (int i = 0; i < 8; i++) {
        r.x.v[i] = p[i];
        r.y.v[i] = p[8 + i];
    }
    r.inf = p[16];
    return r;
}

static void add256_raw_batch(__global uint *acc, __constant const uint *add)
{
    uint carry = 0u;
    #pragma unroll 8
    for (int i = 0; i < 8; i++) {
        uint s = acc[i] + add[i];
        uint c1 = (s < acc[i]);
        uint s2 = s + carry;
        uint c2 = (s2 < s);
        acc[i] = s2;
        carry = c1 | c2;
    }
}

// Denominador para a inversao em lote. Quando a soma nao precisa de
// inclinacao (infinito/opostos), devolve 1 para nao zerar o produto.
static fe pt_add_batch_denominator(pt a, pt b)
{
    if (a.inf || b.inf) return fe_one();

    fe dx = fe_sub(b.x, a.x);
    if (!fe_is_zero(dx)) return dx;

    // Mesmo X: duplicacao se Y tambem for igual e diferente de zero.
    if (fe_eq(a.y, b.y) && !fe_is_zero(a.y))
        return fe_add(a.y, a.y);

    // Pontos opostos ou caso degenerado: nao ha inversao necessaria.
    return fe_one();
}

static pt pt_add_with_batch_inverse(pt a, pt b, fe inv_den)
{
    if (a.inf) return b;
    if (b.inf) return a;

    fe dx = fe_sub(b.x, a.x);
    fe lam;

    if (!fe_is_zero(dx)) {
        fe dy = fe_sub(b.y, a.y);
        lam = fe_mul(dy, inv_den);
    } else {
        if (!fe_eq(a.y, b.y) || fe_is_zero(a.y))
            return pt_inf();

        fe xx = fe_sqr(a.x);
        fe num = fe_add(fe_add(xx, xx), xx);
        lam = fe_mul(num, inv_den);
    }

    pt r;
    r.x = fe_sub(fe_sub(fe_sqr(lam), a.x), b.x);
    r.y = fe_sub(fe_mul(lam, fe_sub(a.x, r.x)), a.y);
    r.inf = 0u;
    return r;
}

__kernel void kangaroo_jump_batch(
    __global uint *pts,                 // n * 17, layout original StablePlus
    __global uint *dist,                // n * 8
    __constant const uint *jumpPts,     // S * 17
    __constant const uint *jumpDist,    // S * 8
    uint table_size,
    uint dp_mask,
    __global uint *dp_records,          // batch * n * 17
    volatile __global uint *dp_counts,  // batch counters
    uint batch_slot,
    __global uint *prefix_products,     // n * 8 scratch
    uint total
)
{
    const uint group = (uint)get_global_id(0);
    const uint base = group * STABLEPLUS2_BATCH_WIDTH;

    if (base + STABLEPLUS2_BATCH_WIDTH > total) return;

    // Passagem direta: produto prefixado dos denominadores dos N pontos.
    fe acc = fe_one();
    for (uint k = 0; k < STABLEPLUS2_BATCH_WIDTH; k++) {
        const uint kid = base + k;
        pt p = pt_load(pts + (size_t)kid * 17u);
        const uint jidx = p.x.v[0] & (table_size - 1u);
        pt j = pt_load_jump_batch(jumpPts + (size_t)jidx * 17u);
        fe den = pt_add_batch_denominator(p, j);
        acc = fe_mul(acc, den);
        fe_store(prefix_products + (size_t)kid * 8u, acc);
    }

    // Uma inversao para o produto de todos os denominadores deste grupo.
    fe inv_acc = fe_inv(acc);

    // Passagem reversa: recupera cada inverso e atualiza cada canguru.
    for (int k = (int)STABLEPLUS2_BATCH_WIDTH - 1; k >= 0; k--) {
        const uint kid = base + (uint)k;
        pt p = pt_load(pts + (size_t)kid * 17u);
        const uint jidx = p.x.v[0] & (table_size - 1u);
        pt j = pt_load_jump_batch(jumpPts + (size_t)jidx * 17u);
        fe den = pt_add_batch_denominator(p, j);

        fe previous = fe_one();
        if (k > 0)
            previous = fe_load(prefix_products + (size_t)(kid - 1u) * 8u);

        fe inv_den = fe_mul(inv_acc, previous);
        inv_acc = fe_mul(inv_acc, den);

        pt next = pt_add_with_batch_inverse(p, j, inv_den);

        add256_raw_batch(dist + (size_t)kid * 8u,
                           jumpDist + (size_t)jidx * 8u);
        pt_store(pts + (size_t)kid * 17u, next);

        if (!next.inf && ((next.x.v[0] & dp_mask) == 0u)) {
            uint pos = atomic_inc(dp_counts + batch_slot);
            // Ha no maximo um registro por canguru nesta rodada; a capacidade
            // do slot no host e exatamente 'total'.
            if (pos < total) {
                __global uint *rec = dp_records +
                    ((size_t)batch_slot * (size_t)total + (size_t)pos) * 17u;
                for (int i = 0; i < 8; i++) rec[i] = next.x.v[i];
                for (int i = 0; i < 8; i++) rec[8 + i] = dist[(size_t)kid * 8u + (size_t)i];
                rec[16] = kid | ((next.y.v[0] & 1u) << 31);
            }
        }
    }
}
