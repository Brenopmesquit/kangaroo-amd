// field.cl - Aritmetica modular do campo secp256k1
//
// p = 2^256 - 2^32 - 977
//
// Um numero de 256 bits = 8 palavras de 32 bits, little-endian:
// v[0] e a palavra menos significativa.
// Todas as funcoes esperam entradas ja reduzidas (0 <= x < p)
// e devolvem resultados reduzidos.
//
// Versao experimental: inversao modular com janela fixa de 4 bits + desenrolamento do laco de multiplicacao.
// Multiplicacao com unroll 8 nos dois loops. A primeira dobra da reducao foi
// fundida em uma unica passagem para evitar duas varreduras separadas de H.
// Experimento: tabela reduzida de potencias para os digitos usados por p-2.

typedef struct { uint v[8]; } fe;

// Palavras do primo p
#define PL(i) ((i) == 0 ? 0xFFFFFC2Fu : ((i) == 1 ? 0xFFFFFFFEu : 0xFFFFFFFFu))

static fe fe_zero(void)
{
    fe r;
    for (int i = 0; i < 8; i++) r.v[i] = 0u;
    return r;
}

static fe fe_one(void)
{
    fe r = fe_zero();
    r.v[0] = 1u;
    return r;
}

static fe fe_load(__global const uint *p)
{
    fe r;
    for (int i = 0; i < 8; i++) r.v[i] = p[i];
    return r;
}

static void fe_store(__global uint *p, fe a)
{
    for (int i = 0; i < 8; i++) p[i] = a.v[i];
}

// Se r >= p, devolve r - p. Senao devolve r. (r < 2^256)
static fe fe_cond_sub_p(fe r)
{
    fe d;
    uint borrow = 0u;
    for (int i = 0; i < 8; i++) {
        uint x = r.v[i];
        uint y = PL(i);
        uint s = x - y;
        uint b1 = (x < y);
        uint s2 = s - borrow;
        uint b2 = (s < borrow);
        d.v[i] = s2;
        borrow = b1 | b2;
    }
    if (borrow) return r;
    return d;
}

// (a + b) mod p
static fe fe_add(fe a, fe b)
{
    fe r;
    uint carry = 0u;
    for (int i = 0; i < 8; i++) {
        uint s = a.v[i] + b.v[i];
        uint c1 = (s < a.v[i]);
        uint s2 = s + carry;
        uint c2 = (s2 < s);
        r.v[i] = s2;
        carry = c1 | c2;
    }
    // d = r - p (mod 2^256)
    fe d;
    uint borrow = 0u;
    for (int i = 0; i < 8; i++) {
        uint x = r.v[i];
        uint y = PL(i);
        uint s = x - y;
        uint b1 = (x < y);
        uint s2 = s - borrow;
        uint b2 = (s < borrow);
        d.v[i] = s2;
        borrow = b1 | b2;
    }
    // Se houve vai-um (valor real >= 2^256) ou r >= p, usa d.
    if (carry || !borrow) return d;
    return r;
}

// (a - b) mod p
static fe fe_sub(fe a, fe b)
{
    fe r;
    uint borrow = 0u;
    for (int i = 0; i < 8; i++) {
        uint x = a.v[i];
        uint y = b.v[i];
        uint s = x - y;
        uint b1 = (x < y);
        uint s2 = s - borrow;
        uint b2 = (s < borrow);
        r.v[i] = s2;
        borrow = b1 | b2;
    }
    if (borrow) {
        // resultado negativo: soma p (descarta o vai-um final)
        uint carry = 0u;
        for (int i = 0; i < 8; i++) {
            uint y = PL(i);
            uint s = r.v[i] + y;
            uint c1 = (s < y);
            uint s2 = s + carry;
            uint c2 = (s2 < s);
            r.v[i] = s2;
            carry = c1 | c2;
        }
    }
    return r;
}

// (a * b) mod p
static fe fe_mul(fe a, fe b)
{
    // Produto completo de 512 bits.
    uint t[16];
    for (int i = 0; i < 16; i++) t[i] = 0u;

    #pragma unroll 8
    for (int i = 0; i < 8; i++) {
        uint carry = 0u;
        #pragma unroll 8
        for (int j = 0; j < 8; j++) {
            uint lo = a.v[i] * b.v[j];
            uint hi = mul_hi(a.v[i], b.v[j]);
            uint s = t[i + j] + lo;
            hi += (s < lo);
            uint s2 = s + carry;
            hi += (s2 < s);
            t[i + j] = s2;
            carry = hi;
        }
        t[i + 8] = carry;
    }

    // Experimento de pressao de registradores:
    // reutiliza t[0..7] como acumulador da primeira dobra.
    // A versao anterior criava tambem u[10], mantendo t[16] e u[10]
    // vivos ao mesmo tempo. Aqui evitamos esse segundo vetor.
    uint carry = 0u;
    uint prev_h = 0u;
    #pragma unroll 8
    for (int i = 0; i < 8; i++) {
        uint h = t[8 + i];
        uint lo = h * 977u;
        uint hi = mul_hi(h, 977u);

        uint s = t[i] + lo;
        hi += (s < lo);
        uint s2 = s + prev_h;
        hi += (s2 < s);
        uint s3 = s2 + carry;
        hi += (s3 < s2);

        t[i] = s3;
        carry = hi;
        prev_h = h;
    }

    uint top = t[15] + carry;
    uint top_carry = (top < t[15]) ? 1u : 0u;

    // Segunda dobra dos dois digitos superiores.
    uint h0 = top;
    uint h1 = top_carry;
    uint m0 = h0 * 977u;
    uint m1 = mul_hi(h0, 977u) + h1 * 977u;
    uint w1 = m1 + h0;
    uint wc = (w1 < m1);
    uint w2 = h1 + wc;

    fe r;
    uint s0 = t[0] + m0;
    uint c0 = (s0 < t[0]);
    r.v[0] = s0;

    uint s1a = t[1] + w1;
    uint c1a = (s1a < t[1]);
    uint s1 = s1a + c0;
    uint c1b = (s1 < s1a);
    r.v[1] = s1;
    carry = c1a | c1b;

    uint s2a = t[2] + w2;
    uint c2a = (s2a < t[2]);
    uint s2 = s2a + carry;
    uint c2b = (s2 < s2a);
    r.v[2] = s2;
    carry = c2a | c2b;

    uint s3 = t[3] + carry;
    carry = (s3 < t[3]);
    r.v[3] = s3;
    uint s4 = t[4] + carry;
    carry = (s4 < t[4]);
    r.v[4] = s4;
    uint s5 = t[5] + carry;
    carry = (s5 < t[5]);
    r.v[5] = s5;
    uint s6 = t[6] + carry;
    carry = (s6 < t[6]);
    r.v[6] = s6;
    uint s7 = t[7] + carry;
    carry = (s7 < t[7]);
    r.v[7] = s7;

    if (carry) {
        uint c = 0u;
        #pragma unroll 8
        for (int i = 0; i < 8; i++) {
            uint w = (i == 0) ? 977u : ((i == 1) ? 1u : 0u);
            uint s = r.v[i] + w;
            uint c1 = (s < w);
            uint s2 = s + c;
            uint c2 = (s2 < s);
            r.v[i] = s2;
            c = c1 | c2;
        }
    }

    return fe_cond_sub_p(r);
}

static fe fe_sqr(fe a)
{
    return fe_mul(a, a);
}

#ifdef STABLEPLUS2_INV_CHAIN
// Cadeia de adicao especializada para p-2 da secp256k1.
// A cadeia foi verificada simbolicamente: o expoente final e exatamente p-2.
// O loop de quadraturas fica sem unroll para evitar explosao de codigo/registradores
// em compiladores OpenCL AMD; a variante so e ativada explicitamente pelo usuario.
static fe fe_sqrn_chain(fe a, int n)
{
    #pragma unroll 1
    for (int i = 0; i < n; i++) a = fe_sqr(a);
    return a;
}

static fe fe_inv(fe a)
{
    fe x2 = fe_mul(fe_sqr(a), a);                 // a^3
    fe x3 = fe_mul(fe_sqr(x2), a);                // a^7
    fe x6 = fe_mul(fe_sqrn_chain(x3, 3), x3);     // a^63
    fe x9 = fe_mul(fe_sqrn_chain(x6, 3), x3);     // a^511
    fe x11 = fe_mul(fe_sqrn_chain(x9, 2), x2);    // a^2047
    fe x22 = fe_mul(fe_sqrn_chain(x11, 11), x11);
    fe x44 = fe_mul(fe_sqrn_chain(x22, 22), x22);
    fe x88 = fe_mul(fe_sqrn_chain(x44, 44), x44);
    fe x176 = fe_mul(fe_sqrn_chain(x88, 88), x88);
    fe x220 = fe_mul(fe_sqrn_chain(x176, 44), x44);
    fe x223 = fe_mul(fe_sqrn_chain(x220, 3), x3);
    fe u = fe_mul(fe_sqrn_chain(x223, 23), x22);
    u = fe_mul(fe_sqrn_chain(u, 5), a);
    u = fe_mul(fe_sqrn_chain(u, 3), x2);
    return fe_mul(fe_sqrn_chain(u, 2), a);
}
#else
// Inverso modular: a^(p-2) mod p, usando janela fixa de 4 bits.
// O expoente p-2 e constante para secp256k1. A janela reduz o numero
// de multiplicacoes por a em comparacao com a varredura bit a bit.
// Devolve 0 para entrada zero (mesma convencao da versao anterior).
static fe fe_inv(fe a)
{
    // Cadeia de potencias para os digitos do expoente p-2.
    // Evita o vetor privado table[16] e o acesso dinamico table[nibble],
    // que podem gerar uso de memoria privada/scratch em algumas GPUs.
    fe a2 = fe_sqr(a);
    fe a3 = fe_mul(a2, a);
    fe a6 = fe_sqr(a3);
    fe a12 = fe_sqr(a6);
    fe a13 = fe_mul(a12, a);
    fe a14 = fe_mul(a12, a2);
    fe a15 = fe_mul(a14, a);

    // p-2 = FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2D
    // Todos os digitos hexadecimais pertencem ao conjunto {2,C,D,E,F}.
    fe r = fe_one();
    for (int w = 63; w >= 0; w--) {
        r = fe_sqr(fe_sqr(fe_sqr(fe_sqr(r))));

        int limb = w >> 3;
        int shift = (w & 7) << 2;
        uint e = (limb == 0) ? 0xFFFFFC2Du :
                 ((limb == 1) ? 0xFFFFFFFEu : 0xFFFFFFFFu);
        uint nibble = (e >> shift) & 0xFu;

        // Seleciona somente os cinco valores possiveis, sem array indexado.
        fe factor;
        switch (nibble) {
            case 2u:  factor = a2;  break;
            case 12u: factor = a12; break;
            case 13u: factor = a13; break;
            case 14u: factor = a14; break;
            default:  factor = a15; break; // nibble 15
        }
        r = fe_mul(r, factor);
    }
    return r;
}
#endif // STABLEPLUS2_INV_CHAIN
