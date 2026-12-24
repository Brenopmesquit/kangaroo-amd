KANGAROO STABLEPLUS2 - RX 550 / OPENCL
=====================================

O StablePlus2 e uma evolucao experimental do StablePlus original. Ele preserva
as operacoes matematicas de field.cl e curve.cl e oferece tres motores:

  scalar  : motor original do StablePlus (um canguru por work-item). E o padrao
            do programa e a referencia estavel.
  batch32 : 32 cangurus por work-item; uma inversao modular por grupo.
  batch64 : 64 cangurus por work-item; uma inversao modular por grupo.

Os motores batch usam o mesmo arquivo de kernel (kangaroo_batch.cl). A largura
(32 ou 64) e definida na compilacao pelo proprio kangaroo.py.


1) ARQUIVOS DA PASTA
--------------------
  kangaroo.py            Programa principal (busca Kangaroo).
  field.cl, curve.cl     Aritmetica de corpo e curva secp256k1 (comuns a todos).
  kangaroo.cl            Kernel do motor scalar.
  kangaroo_batch.cl      Kernel dos motores batch32 e batch64.
  selftest_field_gpu.py  Teste das operacoes de campo na GPU.
  selftest_batch_gpu.py  Teste do kernel batch na GPU (largura 32 ou 64).
  gpu_lab.py             Benchmark experimental (largura, cangurus, rodadas, WG).
  gpu_autotune.py        Autotune dos motores scalar e batch32 (NAO serve ao batch64).
  kangaroo_autotune.json Perfis de autotune (scalar e batch32).
  requirements.txt       Dependencias Python.

O gerador de casos de teste (gerar_teste.py) nao faz parte desta pasta; use a
sua copia separada.


2) INSTALACAO
-------------
No CMD, dentro desta pasta:

  py -m pip install -r requirements.txt

Para listar os dispositivos OpenCL (o indice e usado em --device):

  python gpu_lab.py --list-devices


3) TESTES INICIAIS NA GPU
-------------------------
Operacoes de campo e inversao (indice do dispositivo 0 e o padrao):

  python selftest_field_gpu.py 0

Kernel batch. Uso: selftest_batch_gpu.py [dispositivo] [largura] [stable|chain]
O padrao e dispositivo 0, largura 64, inversao stable:

  python selftest_batch_gpu.py 0 64
  python selftest_batch_gpu.py 0 32

Se a cadeia opcional passar no teste de campo, valide tambem com ela:

  python selftest_batch_gpu.py 0 64 chain

O teste compara pontos, distancias e registros DP gerados pela GPU com os
calculados em Python, incluindo duplicacao, pontos opostos e ponto no infinito.
Ele valida o kernel, mas nao substitui o teste ponta a ponta da secao seguinte.


4) TESTE PONTA A PONTA (CASO SINTETICO)
---------------------------------------
Gere um puzzle pequeno com o seu gerar_teste.py:

  python gerar_teste.py --puzzle 33 --seed 123

Guarde a chave privada exibida apenas para conferencia (nao precisa compartilhar).
Copie a chave publica e execute, usando um --save diferente para cada motor:

  python kangaroo.py --puzzle 33 --pubkey CHAVE_PUBLICA --engine batch64 --kangaroos 524288 --batch-rounds 16 --work-group 256 --seed 12345 --save teste33_batch64.bin

O teste termina com "COLISAO encontrada", verificacao k*G igual a chave publica
e verificacao dentro do intervalo. Confira tambem que a compilacao do kernel
terminou sem erro.

Puzzles pequenos terminam em segundos e servem para validar, nao para medir
desempenho sustentado.


5) USO DOS MOTORES
------------------
SCALAR (padrao). Exemplo, puzzle 30:

  python kangaroo.py --puzzle 30 --pubkey 030d282cf2ff536d2c42f105d0b8588821a915dc3f9a05bd98bb23af67a2e92a5b --address 1LHtnpd8nU5VHEMkG2TMYYNUjjLc992bps --engine scalar --save puzzle30_scalar.bin

  O scalar pode carregar o perfil de autotune da GPU (kangaroo_autotune.json).
  Use --no-autotune para desativar.

BATCH32. Exemplo, puzzle 30:

  python kangaroo.py --puzzle 30 --pubkey 030d282cf2ff536d2c42f105d0b8588821a915dc3f9a05bd98bb23af67a2e92a5b --address 1LHtnpd8nU5VHEMkG2TMYYNUjjLc992bps --engine batch32 --kangaroos 131072 --batch-rounds 8 --save puzzle30_batch32.bin

  Sem parametros explicitos, carrega o perfil batch32 do autotune, se existir.

BATCH64. Exemplo, puzzle 30:

  python kangaroo.py --puzzle 30 --pubkey 030d282cf2ff536d2c42f105d0b8588821a915dc3f9a05bd98bb23af67a2e92a5b --address 1LHtnpd8nU5VHEMkG2TMYYNUjjLc992bps --engine batch64 --kangaroos 524288 --batch-rounds 16 --work-group 256 --save puzzle30_batch64.bin

  Padrao do batch64 (sem parametros): 524288 cangurus, 16 rodadas por lote,
  work-group 256. O autotune NAO e aplicado ao batch64.

Regras dos motores batch:
  - O total de cangurus deve ser multiplo da largura (32 ou 64); o programa
    arredonda para cima.
  - Cada work-item processa N cangurus em sequencia e usa uma inversao modular
    para recuperar os N inversos.
  - Ponto no infinito, duplicacao e pontos opostos sao tratados explicitamente.
  - Poucos cangurus subutilizam a GPU: com batch64, 4096 cangurus geram so 64
    work-items. Para medir ou usar a GPU de verdade, use muitos cangurus.
  - Com muitos cangurus, a montagem dos pontos iniciais e feita na CPU em Python
    e pode demorar bastante antes de a GPU comecar a trabalhar.
  - Ajuste --dp-bits ao tamanho da busca: cangurus x 2^dp-bits deve ficar bem
    abaixo do total de saltos esperado (cerca de 2 x raiz da largura do intervalo).


6) OPCOES PRINCIPAIS
--------------------
  --puzzle N                Numero do puzzle (define o intervalo).
  --pubkey HEX              Chave publica comprimida alvo.
  --address ENDERECO        Endereco para conferencia (opcional).
  --engine scalar|batch32|batch64   Seleciona o motor (padrao: scalar).
  --inverse-mode stable|chain       Inversao original ou cadeia opcional (padrao: stable).
  --kangaroos N             Numero total de cangurus.
  --dp-bits N               Bits zerados do X para registrar um DP.
  --table-bits N            Log2 do numero de saltos precomputados.
  --batch-rounds N          Rodadas enfileiradas por lote (1..4096).
  --work-group N|auto       Tamanho local OpenCL.
  --device N                Indice do dispositivo OpenCL.
  --seed N                  Semente reproduzivel.
  --save ARQUIVO            Arquivo de progresso/checkpoint.
  --report-every N          Intervalo de status e salvamento, em rodadas.
  --max-saltos N            Limite de rodadas; 0 significa sem limite.
  --no-autotune             Desativa o autotune automatico.

Use "python kangaroo.py --help" para a lista completa.


7) GPU LAB (BENCHMARK EXPERIMENTAL)
-----------------------------------
Compara larguras de lote, quantidade de cangurus, rodadas e work-group. Nao
altera kangaroo.py nem kangaroo_autotune.json.

  python gpu_lab.py --quick
  python gpu_lab.py --widths 32,64 --dp-bits 13 --repetitions 3

O resultado e salvo em gpu_lab_resultados.json. Ele mede o kernel isolado; a
velocidade de uma busca completa inclui o processamento dos DPs na CPU e pode
ser menor. Nao confunda os dois numeros.


8) AUTOTUNE (SCALAR E BATCH32)
------------------------------
Para calibrar manualmente:

  python gpu_autotune.py --engine batch32 --rapido

Os perfis scalar e batch32 ficam separados no kangaroo_autotune.json. O batch64
nao tem autotune: use os valores acima ou o gpu_lab.py como guia.


9) CHECKPOINTS E MEMORIA
------------------------
Os checkpoints guardam pontos, distancias, seed e tabela de DPs. O motor e a
revisao do kernel sao identificados para evitar retomada incompativel; um
checkpoint incompativel e preservado como backup (.bak).

Nunca use o mesmo --save para motores diferentes, puzzles diferentes ou outra
quantidade de cangurus.

A tabela de DPs fica na RAM e cresce durante a busca; o checkpoint serializa
essa tabela inteira. O projeto nao usa banco externo nem disco paginado, entao
buscas enormes podem ficar limitadas pela memoria.

Arquivos .bin usam pickle. Nunca abra checkpoints recebidos de fontes nao
confiaveis.


10) STATUS DE VALIDACAO
-----------------------
- scalar: motor de referencia herdado do StablePlus.
- batch32: validado em GPU nos testes anteriores do projeto.
- batch64: experimental. Passou no selftest_batch_gpu.py na RX 550 (gfx803) e
  num teste ponta a ponta sintetico pequeno (puzzle 33, 4096 cangurus). O teste
  ponta a ponta com carga cheia (524288 cangurus) e a medicao sustentada ainda
  dependem de execucao na GPU.
- A reorganizacao que unificou os kernels batch e os selftests foi verificada
  com um OpenCL em CPU (selftest nas larguras 32 e 64; busca ponta a ponta nos
  tres motores). Isso nao prova o comportamento do compilador/driver da RX 550:
  rode de novo selftest_batch_gpu.py na GPU antes de confiar.
- inverse-mode chain: cadeia opcional; so use se selftest_field_gpu.py indicar OK.
- O throughput do autotune ou do gpu_lab nao e a velocidade de uma busca completa.
- Nao ha promessa de resolver puzzles grandes em tempo pratico.

Ao enviar um log, inclua o comando completo e a saida desde a compilacao do
kernel ate a primeira medicao.



python kangaroo.py --puzzle 140 --pubkey 031f6a332d3c5c4f2de2378c012f429cd109ba07d69690c6c701b6bb87860d6640 --address 1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo --engine batch64 --kangaroos 524288 --batch-rounds 16 --work-group 256 --report-every 2000 --save puzzle140_batch64.bin
