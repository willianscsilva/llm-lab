# Experimento 003 · Fase 2

A comparação mantém a arquitetura, o vocabulário e o orçamento da fase 1. O treino usa o corpus de 7 milhões e mede o efeito combinado de volume e composição. A validação comum é a mesma nas duas fases. O holdout fica reservado para a avaliação final do Experimento 003.

## Resultado

A execução partiu do merge do PR #3 em `c042729dbcb3deeb03dfd7fc8dfe9c02eb28253c`, na branch `feature/experiment-003-phase-02`. Passaram 42 testes (37 históricos e 5 novos). O preflight confirmou a identidade do conteúdo e dos hashes dos 366 documentos de treino compartilhados, os 416 documentos e 6.526.605 caracteres de treino desta fase, e os 223 documentos e 501.280 caracteres da validação comum. Os pesos e estados aleatórios iniciais coincidiram com os passos zero do Experimento 002 e da fase 1. O AdamW começou vazio.

Foram realizadas **20.000 atualizações**, totalizando **20.480.000 caracteres-alvo**. O encerramento ocorreu pelo limite do orçamento. `best.pt`, `latest.pt`, `final.pt` e o snapshot 20.000 correspondem ao mesmo estado. A loss de validação de quatro minibatches foi de 4,807102 a 1,682872.

Os valores abaixo usam 64 minibatches. As colunas de treino e validação da fase 2 mostram loss e perplexidade por caractere. Os ganhos representam a redução de loss da validação comum em relação ao snapshot anterior.

| Passo | Treino F2 | Validação F2 | Gap F2 | Validação F1 | Ganho em 2.500 passos F1 / F2 |
|---:|---:|---:|---:|---:|---:|
| 0 | 4,783942 / 119,57 | 4,781544 / 119,29 | −0,002398 | 4,781544 | — |
| 2.500 | 2,169376 / 8,75 | 2,203536 / 9,06 | 0,034161 | 2,200709 | 2,580835 / 2,578008 |
| 5.000 | 1,920954 / 6,83 | 1,979292 / 7,24 | 0,058338 | 1,987544 | 0,213165 / 0,224244 |
| 7.500 | 1,784196 / 5,95 | 1,860930 / 6,43 | 0,076734 | 1,868632 | 0,118912 / 0,118362 |
| 10.000 | 1,696894 / 5,46 | 1,779630 / 5,93 | 0,082736 | 1,787131 | 0,081501 / 0,081300 |
| 12.500 | 1,628241 / 5,09 | 1,722724 / 5,60 | 0,094483 | 1,732311 | 0,054820 / 0,056906 |
| 15.000 | 1,581481 / 4,86 | 1,682768 / 5,38 | 0,101287 | 1,691241 | 0,041070 / 0,039956 |
| 17.500 | 1,548474 / 4,70 | 1,649842 / 5,21 | 0,101368 | 1,661980 | 0,029261 / 0,032925 |
| **20.000** | **1,523790 / 4,59** | **1,630293 / 5,11** | **0,106504** | **1,637757** | **0,024223 / 0,019549** |

A diferença final na validação comum foi de 0,007464 a favor da fase 2. Após o passo zero, a fase 2 teve menor loss em 37 das 40 avaliações. O gap interno final da fase 1 foi 0,088413. Os gaps usam treinos distintos e devem ser interpretados junto com a avaliação comum. Os ganhos por intervalo diminuíram, e a validação da fase 2 continuou melhorando até o último snapshot. [Curvas alinhadas nos 41 pontos](phase-curves.csv) · [Quatro minibatches](metrics.csv) · [64 minibatches](evaluation-64.csv)

A primeira sessão e a retomada somaram **1 h 32 min 25 s** de tempo de processo, excluído o intervalo entre elas. A média durante as atualizações foi **3.939 caracteres-alvo/s**, com pico residente de **514,6 MiB**. A configuração manteve 101 entradas, 835.685 parâmetros, 4 camadas e 4 cabeças, dimensão e contexto 128, feed-forward 512, dropout 0,1, AdamW a 0,0003, lote 8, seed 42 e CPU com duas threads. [Preflight](preflight.json) · [Configuração](config.json) · [Testes](tests.txt) · [Encerramento](completion.json)

## Comparação com janelas compartilhadas

Cada célula mostra loss e perplexidade por caractere em 64 minibatches. Os resultados do passo zero coincidiram nos quatro conjuntos. As fases 1 e 2 escolheram o passo 20.000 como melhor e final.

| Checkpoint | Validação comum 003 | Treino histórico 002 | Validação histórica 002 | Lima Barreto |
|---|---:|---:|---:|---:|
| 002 · melhor, 19.500 | 2,2121 / 9,13 | 1,3612 / 3,90 | 1,6789 / 5,36 | 1,7492 / 5,75 |
| 002 · final, 20.000 | 2,2072 / 9,09 | 1,3560 / 3,88 | 1,6820 / 5,38 | 1,7553 / 5,78 |
| 003 · fase 1, 20.000 | 1,6378 / 5,14 | 1,6635 / 5,28 | 1,7019 / 5,48 | 1,6873 / 5,41 |
| 003 · fase 2, 20.000 | 1,6303 / 5,11 | 1,6874 / 5,41 | 1,7082 / 5,52 | 1,6858 / 5,40 |

A fase 2 teve a menor loss na validação comum e em Lima Barreto nessas janelas. A diferença em Lima Barreto entre as fases 1 e 2 foi de 0,001587. O Experimento 002 manteve a menor loss nos seus conjuntos de treino e validação. A diferença entre as fases depende do conjunto avaliado. A execução mantém um orçamento único e um seed por fase, e a composição varia junto com o volume. [Comparação completa](comparative-64.csv)

## Geração e contexto

As 32 gerações no passo zero coincidiram com as da fase 1. O arquivo contém as 120 continuações solicitadas: 72 de 40 caracteres e 48 de 200. No passo 20.000, com seed 42 e temperatura 0,8, “O Brasil” gerou ` pelo Transes de Pará em 1837, o tempo s`, e “A ciência” gerou ` pelo Transmia da Indígena Cançoal, Seus`. As amostras mostram palavras e pontuação reconhecíveis ao lado de pseudopalavras e continuações incoerentes. [Todas as amostras](samples.jsonl)

| Par histórico | Jensen–Shannon no final F1 (nats) | Final F2 |
|---|---:|---:|
| O homem / Na cidade | 0,071120 | 0,085801 |
| O homem / A mulher | 0,072832 | 0,295654 |
| A manhã / A noite | 0,055148 | 0,279141 |

O diagnóstico inicial coincidiu integralmente com o da fase 1. No teste de distância, a divergência final da fase 2 foi de 0,000275 nats com sufixo de 8 caracteres e 0,000015 com 94, ante 0,000461 e 0,000053 na fase 1. Os pares históricos e os pares com sufixos compartilhados medem condições diferentes. Sufixos e conteúdo variam juntos entre distâncias. Esses testes quantificam sensibilidade estatística do próximo caractere. [Pares, médias por distância e probabilidades](context.json)

## Correspondências literais

As células mostram a média, mediana e máximo do maior trecho compartilhado, em caracteres. Cada conjunto foi comparado às 24 continuações de 200 caracteres por checkpoint, excluindo o prompt.

| Referência | Passo 0 | Passo 20.000 |
|---|---:|---:|
| Treino F2 | 3,33 / 3 / 4 | 17,42 / 17,5 / 22 |
| Validação comum | 2,92 / 3 / 4 | 14,83 / 15 / 18 |
| Validação histórica 002 | 2,67 / 3 / 3 | 11,96 / 11,5 / 18 |
| Lima Barreto | 2,71 / 3 / 3 | 11,67 / 11,5 / 14 |

Sobre a mesma referência de treino da fase 1, os resultados finais foram 15,67 / 15 / 20 na fase 1 e 16,79 / 17 / 21 na fase 2. A cobertura por correspondências de pelo menos 32 caracteres foi zero nas 192 comparações principais e nas 48 comparações suplementares. Essa medida descreve cópia literal nas amostras observadas. [Comparações principais](memorization.csv) · [Referência comum](memorization-common-train.csv)

A análise levou **5 min 03,42 s**. Os hashes dos 38 arquivos históricos, dos cinco manifestos e do vocabulário conferiram. Em uma cópia temporária sem aliases, a recuperação do estado final reproduziu os três aliases e seus hashes em duas chamadas sucessivas. Os checkpoints binários permanecem locais. [Relatório estruturado](report.json) · [Hashes da fase](checkpoints.sha256) · [Recursos da análise](analysis-time.txt)

## Componentes e recuperação

`experiment_common.py` contém as funções de avaliação determinística, o protocolo de prompts, a análise de contexto e a verificação de manifestos SHA-256. A avaliação e os diagnósticos de contexto foram comparados com as funções históricas. O executor usa as mesmas operações de atualização e o mesmo amostrador de janelas da fase 1.

Cada ponto de avaliação de 64 minibatches grava primeiro o estado, depois seu SHA-256. O par com hash válido é a fonte de verdade. Os aliases são hard links publicados atomicamente e podem ser reconstruídos a partir do estado mais recente compatível e do melhor estado indicado pelo histórico de validação. O melhor estado fica retido mesmo entre snapshots permanentes. O executor também retém o estado válido anterior e o melhor estado a que ele se refere. A recuperação valida o histórico, a configuração e o prefixo de métricas do melhor estado antes de publicar os aliases. Os testes simularam falhas antes da publicação do hash e na gravação de cada alias.

## Reprodução

Execute da raiz do repositório em uma cópia de trabalho com os binários históricos e os documentos locais verificados.

```bash
set -euo pipefail
export PYTHONPATH=.
phase=experiments/003/phase-02
test ! -e checkpoints/experiment-003-phase2
test ! -e "$phase/training.log"
{
  for suite in tests experiments/003/preparation experiments/002/phase-04 experiments/003/phase-01 "$phase"; do
    .venv/bin/python -m unittest discover -s "$suite" -v || exit 1
  done
} 2>&1 | sed -u "s|$PWD/||g" | tee "$phase/tests.txt"
/usr/bin/time -v -o "$phase/training-time.txt" \
  .venv/bin/python "$phase/execute.py" > "$phase/training.log" 2>&1
/usr/bin/time -v -o "$phase/analysis-time.txt" .venv/bin/python "$phase/analysis.py"
```

Após uma interrupção, acrescente `--resume` ao executor e redirecione a saída com `>>` para preservar o log. Use outro arquivo para a medição do tempo da retomada. Os hashes e a configuração científica precisam coincidir. A retomada recompõe as métricas e os aliases a partir do último estado completo. As atualizações posteriores a esse estado são repetidas deterministicamente.

Na execução registrada, o encerramento da sessão de saída provocou um `BrokenPipeError` após a gravação do passo 13.500. O par estado e SHA-256 permitiu retomar a partir desse passo com saída direta para o log. [Interrupção](interruption.json) · [Recursos da primeira sessão](training-time.txt) · [Recursos da retomada](resume-time.txt)
