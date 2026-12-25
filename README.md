# Kangaroo StablePlus2 — OpenCL

Implementação do algoritmo Kangaroo (Pollard's kangaroo) para resolver chaves privadas de secp256k1 dentro de um intervalo conhecido, rodando em GPU via OpenCL. Pensado para testes em placas AMD (desenvolvido e validado na RX 550).

O StablePlus2 é uma evolução experimental do StablePlus original. Ele preserva as operações matemáticas de `field.cl` e `curve.cl` e oferece três motores:

- **scalar** — motor original do StablePlus (um canguru por work-item). É o padrão do programa e a referência estável.
- **batch32** — 32 cangurus por work-item; uma inversão modular por grupo.
- **batch64** — 64 cangurus por work-item; uma inversão modular por grupo.

Os motores batch usam o mesmo arquivo de kernel (`kangaroo_batch.cl`). A largura (32 ou 64) é definida na compilação pelo próprio `kangaroo.py`.

## Arquivos da pasta

| Arquivo | Função |
|---|---|
| `kangaroo.py` | Programa principal (busca Kangaroo) |
| `field.cl`, `curve.cl` | Aritmética de corpo e curva secp256k1 (comuns a todos os motores) |
| `kangaroo.cl` | Kernel do motor scalar |
| `kangaroo_batch.cl` | Kernel dos motores batch32 e batch64 |
| `selftest_field_gpu.py` | Teste das operações de campo na GPU |
| `selftest_batch_gpu.py` | Teste do kernel batch na GPU (largura 32 ou 64) |
| `gpu_lab.py` | Benchmark experimental (largura, cangurus, rodadas, work-group) |
| `gpu_autotune.py` | Autotune dos motores scalar e batch32 (**não** serve ao batch64) |
| `kangaroo_autotune.json` | Perfis de autotune (scalar e batch32) |
| `requirements.txt` | Dependências Python |

O gerador de casos de teste (`gerar_teste.py`) não faz parte desta pasta; use a sua cópia separada.

## Instalação

No CMD, dentro desta pasta:

```bash
py -m pip install -r requirements.txt
```

Para listar os dispositivos OpenCL (o índice é usado em `--device`):

```bash
python gpu_lab.py --list-devices
```

## Testes iniciais na GPU

Operações de campo e inversão (índice do dispositivo 0 é o padrão):

```bash
python selftest_field_gpu.py 0
```

Kernel batch. Uso: `selftest_batch_gpu.py [dispositivo] [largura] [stable|chain]`. O padrão é dispositivo 0, largura 64, inversão stable:

```bash
python selftest_batch_gpu.py 0 64
python selftest_batch_gpu.py 0 32
```

Se a cadeia opcional passar no teste de campo, valide também com ela:

```bash
python selftest_batch_gpu.py 0 64 chain
```

O teste compara pontos, distâncias e registros DP gerados pela GPU com os calculados em Python, incluindo duplicação, pontos opostos e ponto no infinito. Ele valida o kernel, mas não substitui o teste ponta a ponta da seção seguinte.

## Teste ponta a ponta (caso sintético)

Gere um puzzle pequeno com o seu `gerar_teste.py`:

```bash
python gerar_teste.py --puzzle 33 --seed 123
```

Guarde a chave privada exibida apenas para conferência (não precisa compartilhar). Copie a chave pública e execute, usando um `--save` diferente para cada motor:

```bash
python kangaroo.py --puzzle 33 --pubkey CHAVE_PUBLICA --engine batch64 --kangaroos 524288 --batch-rounds 16 --work-group 256 --seed 12345 --save teste33_batch64.bin
```

O teste termina com "COLISÃO encontrada", verificação k\*G igual à chave pública e verificação dentro do intervalo. Confira também que a compilação do kernel terminou sem erro.

Puzzles pequenos terminam em segundos e servem para validar, não para medir desempenho sustentado.

## Uso dos motores

**Scalar** (padrão). Exemplo, puzzle 30:

```bash
python kangaroo.py --puzzle 30 --pubkey 030d282cf2ff536d2c42f105d0b8588821a915dc3f9a05bd98bb23af67a2e92a5b --address 1LHtnpd8nU5VHEMkG2TMYYNUjjLc992bps --engine scalar --save puzzle30_scalar.bin
```

O scalar pode carregar o perfil de autotune da GPU (`kangaroo_autotune.json`). Use `--no-autotune` para desativar.

**Batch32.** Exemplo, puzzle 30:

```bash
python kangaroo.py --puzzle 30 --pubkey 030d282cf2ff536d2c42f105d0b8588821a915dc3f9a05bd98bb23af67a2e92a5b --address 1LHtnpd8nU5VHEMkG2TMYYNUjjLc992bps --engine batch32 --kangaroos 131072 --batch-rounds 8 --save puzzle30_batch32.bin
```

Sem parâmetros explícitos, carrega o perfil batch32 do autotune, se existir.

**Batch64.** Exemplo, puzzle 30:

```bash
python kangaroo.py --puzzle 30 --pubkey 030d282cf2ff536d2c42f105d0b8588821a915dc3f9a05bd98bb23af67a2e92a5b --address 1LHtnpd8nU5VHEMkG2TMYYNUjjLc992bps --engine batch64 --kangaroos 524288 --batch-rounds 16 --work-group 256 --save puzzle30_batch64.bin
```

Padrão do batch64 (sem parâmetros): 524288 cangurus, 16 rodadas por lote, work-group 256. O autotune **não** é aplicado ao batch64.

Regras dos motores batch:

- O total de cangurus deve ser múltiplo da largura (32 ou 64); o programa arredonda para cima.
- Cada work-item processa N cangurus em sequência e usa uma inversão modular para recuperar os N inversos.
- Ponto no infinito, duplicação e pontos opostos são tratados explicitamente.
- Poucos cangurus subutilizam a GPU: com batch64, 4096 cangurus geram só 64 work-items. Para medir ou usar a GPU de verdade, use muitos cangurus.
- Com muitos cangurus, a montagem dos pontos iniciais é feita na CPU em Python e pode demorar bastante antes de a GPU começar a trabalhar.
- Ajuste `--dp-bits` ao tamanho da busca: cangurus × 2^dp-bits deve ficar bem abaixo do total de saltos esperado (cerca de 2 × raiz da largura do intervalo).

## Opções principais

| Opção | Descrição |
|---|---|
| `--puzzle N` | Número do puzzle (define o intervalo) |
| `--pubkey HEX` | Chave pública comprimida alvo |
| `--address ENDERECO` | Endereço para conferência (opcional) |
| `--engine scalar\|batch32\|batch64` | Seleciona o motor (padrão: scalar) |
| `--inverse-mode stable\|chain` | Inversão original ou cadeia opcional (padrão: stable) |
| `--kangaroos N` | Número total de cangurus |
| `--dp-bits N` | Bits zerados do X para registrar um DP |
| `--table-bits N` | Log2 do número de saltos precomputados |
| `--batch-rounds N` | Rodadas enfileiradas por lote (1..4096) |
| `--work-group N\|auto` | Tamanho local OpenCL |
| `--device N` | Índice do dispositivo OpenCL |
| `--seed N` | Semente reproduzível |
| `--save ARQUIVO` | Arquivo de progresso/checkpoint |
| `--report-every N` | Intervalo de status e salvamento, em rodadas |
| `--max-saltos N` | Limite de rodadas; 0 significa sem limite |
| `--no-autotune` | Desativa o autotune automático |

Use `python kangaroo.py --help` para a lista completa.

## GPU Lab (benchmark experimental)

Compara larguras de lote, quantidade de cangurus, rodadas e work-group. Não altera `kangaroo.py` nem `kangaroo_autotune.json`.

```bash
python gpu_lab.py --quick
python gpu_lab.py --widths 32,64 --dp-bits 13 --repetitions 3
```

O resultado é salvo em `gpu_lab_resultados.json`. Ele mede o kernel isolado; a velocidade de uma busca completa inclui o processamento dos DPs na CPU e pode ser menor. Não confunda os dois números.

## Autotune (scalar e batch32)

Para calibrar manualmente:

```bash
python gpu_autotune.py --engine batch32 --rapido
```

Os perfis scalar e batch32 ficam separados no `kangaroo_autotune.json`. O batch64 não tem autotune: use os valores do exemplo acima ou o `gpu_lab.py` como guia.

## Checkpoints e memória

Os checkpoints guardam pontos, distâncias, seed e tabela de DPs. O motor e a revisão do kernel são identificados para evitar retomada incompatível; um checkpoint incompatível é preservado como backup (`.bak`).

Nunca use o mesmo `--save` para motores diferentes, puzzles diferentes ou outra quantidade de cangurus.

A tabela de DPs fica na RAM e cresce durante a busca; o checkpoint serializa essa tabela inteira. O projeto não usa banco externo nem disco paginado, então buscas enormes podem ficar limitadas pela memória.

> **Arquivos `.bin` usam pickle. Nunca abra checkpoints recebidos de fontes não confiáveis.**

## Status de validação

- **scalar**: motor de referência herdado do StablePlus.
- **batch32**: validado em GPU nos testes anteriores do projeto.
- **batch64**: experimental. Passou no `selftest_batch_gpu.py` na RX 550 e num teste ponta a ponta sintético pequeno (puzzle 33, 4096 cangurus). O teste ponta a ponta com carga cheia (524288 cangurus) e a medição sustentada ainda dependem de execução na GPU.
- A reorganização que unificou os kernels batch e os selftests foi verificada com um OpenCL em CPU (selftest nas larguras 32 e 64; busca ponta a ponta nos três motores). Isso não prova o comportamento do compilador/driver da RX 550: rode de novo `selftest_batch_gpu.py` na GPU antes de confiar.
- **inverse-mode chain**: cadeia opcional; só use se `selftest_field_gpu.py` indicar OK.
- O throughput do autotune ou do gpu_lab não é a velocidade de uma busca completa.
- Não há promessa de resolver puzzles grandes em tempo prático.

Ao enviar um log, inclua o comando completo e a saída desde a compilação do kernel até a primeira medição.

## Exemplo real (puzzle 140)

```bash
python kangaroo.py --puzzle 140 --pubkey 031f6a332d3c5c4f2de2378c012f429cd109ba07d69690c6c701b6bb87860d6640 --address 1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo --engine batch64 --kangaroos 524288 --batch-rounds 16 --work-group 256 --report-every 2000 --save puzzle140_batch64.bin
```

Diferente dos exemplos de teste acima, este é um puzzle grande de verdade (intervalo de 140 bits) — serve como referência de comando, não espere resolver em tempo prático (veja "Status de validação").




❤️ Apoie o projeto
Se este projeto foi útil para você, considere fazer uma doação para ajudar no desenvolvimento.
Sua contribuição ajuda a financiar testes, melhorias de desempenho, pesquisas e futuras otimizações.
Toda contribuição é voluntária e muito bem-vinda. Mesmo que não possa contribuir financeiramente, deixar uma estrela ⭐ no GitHub já ajuda bastante!
Doações:
Bitcoin (BTC): bc1qj7aeq4j0c9e2ycedzrx0v8jw6hgn5krpnlps9c
