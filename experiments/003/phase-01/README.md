# Experimento 003 · Fase 1

A fase usa o corpus de 5 milhões, o vocabulário histórico e o Transformer causal de 835.685 parâmetros. O desenho compara o efeito combinado do volume e da composição dos dados. Variações entre corpora não isolam causalidade por volume. O holdout independente fica reservado para a comparação final entre as três fases.

## Resultado do treinamento

A execução partiu do merge do PR #2 em `fd649b2473b5205cc620d3a21e160a90ffb6f6ba`. Passaram 35 testes antes da execução e duas verificações adicionais do algoritmo de correspondências. O modelo foi inicializado do zero. Pesos e estados aleatórios iniciais foram idênticos aos do Experimento 002. O AdamW começou sem estado acumulado. O preflight confirmou 366 documentos e 4.515.664 caracteres de treino, 223 documentos e 501.280 caracteres de validação, e os hashes esperados.

Foram realizadas **20.000 atualizações**, totalizando **20.480.000 caracteres-alvo**. O encerramento ocorreu pelo limite do orçamento. `best.pt`, `latest.pt`, `final.pt` e o snapshot 20.000 correspondem ao mesmo estado. A loss de validação de quatro minibatches caiu de 4,807102 para 1,679367. A série de 64 minibatches segue abaixo.

| Snapshot | Loss de treino | Perplexidade de treino | Loss de validação | Perplexidade de validação |
|---:|---:|---:|---:|---:|
| 0 | 4,784241 | 119,61 | 4,781544 | 119,29 |
| 2.500 | 2,176789 | 8,82 | 2,200709 | 9,03 |
| 5.000 | 1,944602 | 6,99 | 1,987544 | 7,30 |
| 7.500 | 1,813389 | 6,13 | 1,868632 | 6,48 |
| 10.000 | 1,724016 | 5,61 | 1,787131 | 5,97 |
| 12.500 | 1,660531 | 5,26 | 1,732311 | 5,65 |
| 15.000 | 1,613841 | 5,02 | 1,691241 | 5,43 |
| 17.500 | 1,578385 | 4,85 | 1,661980 | 5,27 |
| **20.000** | **1,549345** | **4,71** | **1,637757** | **5,14** |

A execução em CPU levou **1 h 25 min 44 s**, incluindo o preflight e as avaliações durante o treino. A média durante as atualizações foi de **4.234 caracteres-alvo/s** e o pico residente foi de **476,5 MiB**. Foram usados Ubuntu 24.04.5 LTS, Python 3.10.4 e PyTorch 2.14.1+cpu. [Preflight](preflight.json) · [Configuração](config.json) · [Testes](tests.txt) · [Métricas de quatro minibatches](metrics.csv) · [Métricas de 64 minibatches](evaluation-64.csv) · [Tempo e memória](training-time.txt)

## Comparação em janelas compartilhadas

Cada célula mostra loss e perplexidade por caractere em 64 minibatches. Os checkpoints de passo zero dos dois experimentos produziram as mesmas losses nos quatro conjuntos. Os valores do Experimento 002 nos seus conjuntos históricos coincidiram com os registros arquivados.

| Checkpoint | Validação comum 003 | Treino histórico 002 | Validação histórica 002 | Lima Barreto |
|---|---:|---:|---:|---:|
| 002, passo 0 | 4,7815 / 119,29 | 4,7826 / 119,42 | 4,7734 / 118,32 | 4,7786 / 118,94 |
| 002, melhor 19.500 | 2,2121 / 9,13 | 1,3612 / 3,90 | 1,6789 / 5,36 | 1,7492 / 5,75 |
| 002, final 20.000 | 2,2072 / 9,09 | 1,3560 / 3,88 | 1,6820 / 5,38 | 1,7553 / 5,78 |
| 003, final 20.000 | 1,6378 / 5,14 | 1,6635 / 5,28 | 1,7019 / 5,48 | 1,6873 / 5,41 |

A fase 1 teve menor loss na validação comum e em Lima Barreto. O Experimento 002 teve menor loss no treino e na validação históricos. Esses resultados são específicos às janelas avaliadas e aos dois corpora, cujos volumes e composições diferem. O gap interno da fase 1 chegou a 0,0884, com melhora na validação até o último passo medido. A loss de treino em cada corpus descreve sua própria distribuição. [Comparação completa](comparative-64.csv)

## Geração, contexto e memorização

O arquivo de geração contém **120 continuações**, 72 de 40 caracteres e 48 de 200. O melhor checkpoint e o final coincidem, por isso suas gerações e diagnósticos foram calculados uma vez. No passo 20.000, a continuação de 40 caracteres com seed 42 para “O Brasil” foi ` pelo Transmiado do Brasil Canço de Sul `. Para “A ciência” foi ` pelo interesamento da militação das fas`. Há palavras reconhecíveis, construções incoerentes e inícios parecidos em prompts distintos. [Todas as amostras](samples.jsonl)

| Par histórico | Jensen–Shannon no passo 0 (nats) | Passo 20.000 |
|---|---:|---:|
| O homem / Na cidade | 0,073739 | 0,071120 |
| O homem / A mulher | 0,056663 | 0,072832 |
| A manhã / A noite | 0,040172 | 0,055148 |

No passo final, a divergência média no teste de distância foi 0,000461 nats para o sufixo de 8 caracteres e 0,000053 para 94 caracteres. A série não foi estritamente monotônica. O conteúdo do sufixo também muda entre distâncias, e diferenças entre distribuições medem sensibilidade estatística. [Pares históricos, pares de sufixo comum, médias e dez caracteres mais prováveis](context.json)

| Referência | Passo 0 · média / mediana / máximo | Passo 20.000 · média / mediana / máximo |
|---|---:|---:|
| Treino 003 | 3,33 / 3 / 4 | 15,67 / 15 / 20 |
| Validação comum 003 | 2,92 / 3 / 4 | 14,54 / 14 / 21 |
| Validação histórica 002 | 2,67 / 3 / 3 | 10,96 / 11 / 15 |
| Lima Barreto | 2,71 / 3 / 3 | 11,08 / 11 / 14 |

As 192 comparações usaram apenas as continuações de 200 caracteres e respeitaram os limites dos documentos. A cobertura por correspondências de pelo menos 32 caracteres foi zero em todas as amostras observadas. Essa medida cobre sobreposição literal e as amostras são limitadas. O algoritmo novo reproduziu os resultados dos casos pequenos e das 108 comparações históricas. [Memorização por amostra](memorization.csv)

A análise pós-treino levou 5 min 05,36 s. Os hashes dos 26 checkpoints históricos, dos cinco manifestos e do vocabulário conferiram. A execução encerrou no orçamento, com checkpoints locais fora do Git. O holdout permaneceu reservado. [Relatório estruturado](report.json) · [Encerramento](completion.json) · [Hashes da fase](checkpoints.sha256) · [Recursos da análise](analysis-time.txt)

## Execução em CPU

A partir da raiz do repositório, em uma cópia de trabalho sem os resultados desta fase:

```bash
set -euo pipefail
export PYTHONPATH=.
phase=experiments/003/phase-01
test ! -e checkpoints/experiment-003-phase1
test ! -e "$phase/training.log"
{
  .venv/bin/python -m unittest discover -s tests -v
  .venv/bin/python -m unittest discover -s experiments/003/preparation -v
  .venv/bin/python -m unittest discover -s experiments/002/phase-04 -v
  .venv/bin/python -m unittest discover -s "$phase" -v
} 2>&1 | sed -u "s|$PWD/||g" | tee "$phase/tests.txt"
/usr/bin/time -v -o "$phase/training-time.txt" \
  .venv/bin/python "$phase/execute.py" 2>&1 | sed -u "s|$PWD/||g" | tee "$phase/training.log"
/usr/bin/time -v -o "$phase/analysis-time.txt" .venv/bin/python "$phase/analysis.py"
```

O preflight confere todos os manifestos, o vocabulário e os arquivos históricos. Confere a igualdade tensor a tensor da inicialização e dos estados dos geradores com o passo zero do Experimento 002. Os estados históricos são lidos para comparação. O executor inicializa do zero seus próprios pesos e AdamW.

Para retomar uma execução interrompida, acrescente `--resume` ao executor e use `tee -a` para preservar o log. A retomada exige o mesmo corpus, SHA-256 do vocabulário, configuração, hiperparâmetros e versões registradas. `latest.pt` contém o último estado avaliado em 64 minibatches e o histórico necessário para reconstruir as métricas. Uma interrupção pode exigir repetir até 499 atualizações posteriores ao último estado salvo.

As avaliações de quatro e 64 minibatches têm séries separadas. O sorteio por conjunto reinicia a partir da seed fixada, com val. 43 e treino 44. A validação comum usa as mesmas janelas em cada fase que mantiver o manifesto e o procedimento. O melhor checkpoint é escolhido pela validação de 64 minibatches. O orçamento completo é de 20.480.000 caracteres-alvo sorteados em janelas, aproximadamente 4,54 vezes o volume de treino. Essa razão não conta épocas.
