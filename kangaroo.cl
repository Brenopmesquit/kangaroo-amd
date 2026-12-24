// kangaroo.cl - Um salto do algoritmo Kangaroo, para TODOS os cangurus
// em paralelo, por chamada de kernel.
//
// Por que um salto por chamada: nos testes da etapa 3, um laco dentro
// do kernel (mesmo de poucas iteracoes, ou so 1 bit por chamada) deu
// resultado errado nesta GPU (gfx803), mas uma unica soma de ponto por
// chamada (kernel ja validado) sempre funcionou. Por seguranca, cada
// chamada deste kernel faz EXATAMENTE UM salto por canguru. O laco de
// muitos saltos fica do lado de fora, no Python (kangaroo.py).
//
// Depende de field.cl + curve.cl (concatenados antes deste arquivo).
//
// Layout dos buffers (um "slot" por canguru, indice g = get_global_id(0)):
//   pts    : 17 palavras por canguru (igual a pt, de curve.cl)
//   dist   : 8 palavras por canguru  (distancia acumulada, inteiro simples,
//            SEM reducao mod p - e so uma soma de 256 bits comum)
//   dp_records: a ultima palavra codifica indice do canguru nos 31 bits
//               baixos e paridade de Y no bit 31.

// Soma de 256 bits comum (sem reducao modular), descarta o vai-um final.
static void add256_raw(__global uint *acc, __constant const uint *add)
{
    uint carry = 0u;
    // Experimento 03: solicitar ao compilador o desenrolamento
    // completo da soma de distancia de 256 bits.
    #pragma unroll 8
    for (int i = 0; i < 8; i++) {
        uint s = acc[i] + add[i];
        uint c1 = (s < acc[i]);
        uint s2 = s + carry;
        uint c2 = (s2 < s);
        acc[i] = s2;
        carry = c1 | c2;
    }
    // vai-um alem de 256 bits e ignorado de proposito: as distancias
    // usadas aqui sao muito menores que 2^256 (ate puzzles de 160 bits).
}

// Experimento 04: tabela de saltos no espaco de enderecamento constant.
// Cada work-item consulta uma entrada; a tabela nao muda durante o kernel.
static pt pt_load_jump_constant(__constant const uint *p)
{
    pt r;
    #pragma unroll 8
    for (int i = 0; i < 8; i++) {
        r.x.v[i] = p[i];
        r.y.v[i] = p[8 + i];
    }
    r.inf = p[16];
    return r;
}

__kernel void kangaroo_jump(
    __global uint *pts,            // n * 17
    __global uint *dist,           // n * 8
    __constant const uint *jumpPts,  // S * 17  (tabela de saltos, fixa)
    __constant const uint *jumpDist, // S * 8
    uint table_size,               // S (potencia de 2)
    uint dp_mask,                  // (1 << dp_bits) - 1
    __global uint *dp_records,     // batch * n * 17: x[8] + dist[8] + kangaroo index
    volatile __global uint *dp_counts, // contador de DPs por slot
    uint batch_slot)               // posicao desta rodada dentro do lote
{
    size_t g = get_global_id(0);

    pt p = pt_load(pts + g * 17);

    // indice do salto: bits baixos do x do ponto atual
    uint idx = p.x.v[0] & (table_size - 1u);

    pt j = pt_load_jump_constant(jumpPts + idx * 17);
    p = pt_add(p, j);

    add256_raw(dist + g * 8, jumpDist + idx * 8);
    pt_store(pts + g * 17, p);

    // Compacta somente os DPs encontrados. Cada work-item reserva
    // uma posicao unica no slot usando contador atomico.
    uint is_dp = (!p.inf && ((p.x.v[0] & dp_mask) == 0u)) ? 1u : 0u;
    if (is_dp) {
        uint pos = atomic_inc(dp_counts + batch_slot);
        size_t rec = ((size_t)batch_slot * get_global_size(0) + (size_t)pos) * 17u;
        for (int i = 0; i < 8; i++) {
            dp_records[rec + (size_t)i] = p.x.v[i];
            dp_records[rec + 8u + (size_t)i] = dist[g * 8u + (size_t)i];
        }
        // X igual pode ser P ou -P. Guardar a paridade de Y permite ao host
        // distinguir a colisao direta da colisao com o ponto oposto.
        dp_records[rec + 16u] = ((uint)g & 0x7FFFFFFFu) |
                               ((p.y.v[0] & 1u) << 31);
    }
}
