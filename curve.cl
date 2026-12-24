// curve.cl - Operacoes de ponto na curva secp256k1:  y^2 = x^3 + 7  (mod p)
//
// Depende de field.cl (concatenado antes deste arquivo).
//
// Pontos em coordenadas afins (x, y) com um indicador de "ponto no infinito".
// Esta versao usa UMA inversao por soma (lenta, mas simples e correta).
// A versao rapida (inversao em lote) vem na etapa 4.
//
// Layout em memoria global (17 palavras de 32 bits por ponto):
//   [0..7]  = x    [8..15] = y    [16] = inf (1 = ponto no infinito)

typedef struct { fe x; fe y; uint inf; } pt;

static int fe_eq(fe a, fe b)
{
    uint d = 0u;
    for (int i = 0; i < 8; i++) d |= (a.v[i] ^ b.v[i]);
    return d == 0u;
}

static int fe_is_zero(fe a)
{
    uint d = 0u;
    for (int i = 0; i < 8; i++) d |= a.v[i];
    return d == 0u;
}

static pt pt_inf(void)
{
    pt r;
    r.x = fe_zero();
    r.y = fe_zero();
    r.inf = 1u;
    return r;
}

// Gerador G da curva
static pt pt_G(void)
{
    pt r;
    r.x.v[0] = 0x16F81798u; r.x.v[1] = 0x59F2815Bu;
    r.x.v[2] = 0x2DCE28D9u; r.x.v[3] = 0x029BFCDBu;
    r.x.v[4] = 0xCE870B07u; r.x.v[5] = 0x55A06295u;
    r.x.v[6] = 0xF9DCBBACu; r.x.v[7] = 0x79BE667Eu;
    r.y.v[0] = 0xFB10D4B8u; r.y.v[1] = 0x9C47D08Fu;
    r.y.v[2] = 0xA6855419u; r.y.v[3] = 0xFD17B448u;
    r.y.v[4] = 0x0E1108A8u; r.y.v[5] = 0x5DA4FBFCu;
    r.y.v[6] = 0x26A3C465u; r.y.v[7] = 0x483ADA77u;
    r.inf = 0u;
    return r;
}

static pt pt_load(__global const uint *p)
{
    pt r;
    for (int i = 0; i < 8; i++) {
        r.x.v[i] = p[i];
        r.y.v[i] = p[8 + i];
    }
    r.inf = p[16];
    return r;
}

static void pt_store(__global uint *p, pt a)
{
    for (int i = 0; i < 8; i++) {
        p[i] = a.x.v[i];
        p[8 + i] = a.y.v[i];
    }
    p[16] = a.inf;
}

// a + b  (trata infinito, dobro e soma de pontos opostos)
static pt pt_add(pt a, pt b)
{
    if (a.inf) return b;
    if (b.inf) return a;

    fe lam;
    if (fe_eq(a.x, b.x)) {
        // mesmo x: ou sao o mesmo ponto (dobro) ou sao opostos (soma = infinito)
        if (!fe_eq(a.y, b.y) || fe_is_zero(a.y)) return pt_inf();
        // lambda = 3*x^2 / (2*y)    (a = 0 na curva)
        fe xx = fe_sqr(a.x);
        fe num = fe_add(fe_add(xx, xx), xx);
        fe den = fe_add(a.y, a.y);
        lam = fe_mul(num, fe_inv(den));
    } else {
        // lambda = (y2 - y1) / (x2 - x1)
        fe num = fe_sub(b.y, a.y);
        fe den = fe_sub(b.x, a.x);
        lam = fe_mul(num, fe_inv(den));
    }

    pt r;
    r.x = fe_sub(fe_sub(fe_sqr(lam), a.x), b.x);
    r.y = fe_sub(fe_mul(lam, fe_sub(a.x, r.x)), a.y);
    r.inf = 0u;
    return r;
}
