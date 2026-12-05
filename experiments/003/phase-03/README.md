# Experimento 003 · Fase 3

A terceira fase parte dos mesmos pesos iniciais das fases anteriores. Usa 455 documentos de treino com 9.564.501 caracteres e a validação comum de 223 documentos com 501.280 caracteres. O manifesto de 10.065.781 caracteres contém integralmente os documentos das fases 1 e 2, com os mesmos hashes. O holdout ficou reservado. Seu manifesto foi consultado para verificar isolamento por ID e SHA-256.

## Protocolo

O Transformer causal tem 835.685 parâmetros, 4 camadas, 4 cabeças, dimensão e contexto de 128, feed-forward de 512 e dropout de 0,1. O treino em CPU com duas threads usa AdamW, learning rate de 0,0003, batch size 8 e seed 42. O orçamento é de 20.000 atualizações e 20.480.000 caracteres-alvo, cerca de 2,14 vezes o volume textual de treino. As janelas são amostradas com reposição dentro de documentos.

A avaliação usa 4 minibatches a cada 250 passos e 64 a cada 500, desde o passo zero. As seeds de avaliação são 44 para treino e 43 para validação comum. O melhor checkpoint é definido pela menor loss de validação em 64 minibatches, com preferência pelo primeiro passo em caso de empate. A avaliação histórica externa usa a seed 45. A configuração, os hashes e a identidade das janelas estão registrados no preflight. [Configuração](config.json) · [Preflight](preflight.json) · [Testes](tests.txt)

As três fases usam uma única seed por fase e orçamento fixo. Volume e composição do corpus variam juntos. Os gaps internos descrevem cada par de conjuntos de treino e validação, e as comparações diretas entre modelos usam as partições compartilhadas.

## Resultado do treinamento

Execução na branch `feature/experiment-003-phase-03`, a partir de `6d252983bfd1e95eaaf6a1cba0542d380b3bf589` (merge do PR #4). Os 48 testes passaram, incluindo a equivalência histórica de duas atualizações, seis testes da Fase 3 e os cenários sintéticos de interrupção. O preflight confirmou a igualdade tensor a tensor dos pesos iniciais e dos estados aleatórios históricos, AdamW vazio, 50 hashes de checkpoints históricos e a identidade da validação comum nas três fases.

O treinamento completou 20.000 atualizações válidas em **1 h 33 min 12,48 s** após o preflight, com **1 h 27 min 53,81 s** na etapa medida de atualização, **3.883 caracteres-alvo/s** nessa etapa e pico de **561,7 MiB** de memória residente. O tempo do processo, incluindo o preflight, foi de **1 h 33 min 24 s**. A melhor loss comum de 64 minibatches foi **1,629402** no passo **20.000**. `best.pt`, `latest.pt` e `final.pt` apontam para esse estado.

| Passo | Loss treino F3 | Loss validação F3 | PPL validação F3 | Gap F3 | Loss validação F1 | Loss validação F2 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4,784284 | 4,781544 | 119,2884 | −0,002739 | 4,781544 | 4,781544 |
| 2.500 | 2,172793 | 2,207790 | 9,0956 | 0,034997 | 2,200709 | 2,203536 |
| 5.000 | 1,920927 | 1,979820 | 7,2414 | 0,058893 | 1,987544 | 1,979292 |
| 7.500 | 1,784060 | 1,857312 | 6,4065 | 0,073252 | 1,868632 | 1,860930 |
| 10.000 | 1,695655 | 1,776791 | 5,9109 | 0,081136 | 1,787131 | 1,779630 |
| 12.500 | 1,636050 | 1,725026 | 5,6127 | 0,088976 | 1,732311 | 1,722724 |
| 15.000 | 1,589800 | 1,679536 | 5,3631 | 0,089736 | 1,691241 | 1,682768 |
| 17.500 | 1,558476 | 1,657559 | 5,2465 | 0,099083 | 1,661980 | 1,649842 |
| 20.000 | 1,533354 | **1,629402** | **5,1008** | 0,096048 | 1,637757 | 1,630293 |

Os valores da tabela usam 64 minibatches. A diferença final de loss da Fase 3 foi −0,008356 (−0,510%) em relação à Fase 1 e −0,000892 (−0,055%) em relação à Fase 2. A melhora no último intervalo de 2.500 atualizações foi de 0,028157. O gap interno chegou a 0,096048, enquanto a menor loss de validação foi observada no último passo. [Avaliações de 64 minibatches](evaluation-64.csv) · [Losses de minibatch e avaliações de quatro minibatches](metrics.csv) · [Curvas alinhadas](phase-curves.csv) · [Medição de recursos](training-time.txt) · [Encerramento](completion.json) · [Hashes dos checkpoints](checkpoints.sha256)

## Comparação nos conjuntos compartilhados

Loss em 64 minibatches fixos. Nas três fases do Experimento 003, o melhor checkpoint coincide com o final. A Fase 3 apresentou a menor loss comum em 28 das 41 avaliações alinhadas. A Fase 2 liderou 9, a Fase 1 liderou 3 e houve empate no passo zero.

| Modelo e passo | Validação comum 003 | Treino 002 | Validação 002 | Lima Barreto |
|---|---:|---:|---:|---:|
| Exp. 002 · melhor 19.500 | 2,212092 | 1,361188 | 1,678863 | 1,749160 |
| Exp. 002 · final 20.000 | 2,207152 | 1,355994 | 1,681975 | 1,755256 |
| Exp. 003 · Fase 1 · 20.000 | 1,637757 | 1,663472 | 1,701929 | 1,687344 |
| Exp. 003 · Fase 2 · 20.000 | 1,630293 | 1,687350 | 1,708153 | 1,685757 |
| Exp. 003 · Fase 3 · 20.000 | 1,629402 | 1,715509 | 1,725460 | 1,702642 |

A Fase 3 teve loss ligeiramente menor na validação comum que a Fase 2, e loss maior nos três conjuntos históricos. Em Lima Barreto, as três fases do Experimento 003 ficaram abaixo dos dois checkpoints finais de referência do Experimento 002. A diferença entre as Fases 2 e 3 na validação comum é pequena em comparação com a variação ao longo do treinamento. O desenho usa um único seed e muda volume e composição simultaneamente. [Loss e perplexidade por conjunto](comparative-64.csv)

## Gerações e contexto

As 32 amostras do passo zero e o diagnóstico inicial coincidiram com os registros das duas fases anteriores. O arquivo preserva as 120 amostras completas, com prompt e continuação separados. Para o contexto, as médias abaixo são divergências Jensen–Shannon em nats no passo 20.000.

| Grupo | Fase 1 | Fase 2 | Fase 3 |
|---|---:|---:|---:|
| Pares de mesmo comprimento com sufixo comum | 0,00053303 | 0,00015185 | 0,00056695 |
| Distância-alvo de 8 caracteres | 0,00046062 | 0,00027529 | 0,00051451 |
| Distância-alvo de 96 caracteres | 0,00005261 | 0,00001456 | 0,00000889 |

A sensibilidade média aos prefixos testados na Fase 3 foi menor com o sufixo mais longo. A medida descreve a distribuição do próximo caractere condicionada a esses prompts. [Amostras completas](samples.jsonl) · [Jensen–Shannon e top 10](context.json) · [Probabilidades completas](context-distributions.json) · [Comparação de contexto](context-comparison.csv)

## Correspondências literais e integridade

O diagnóstico examinou 24 continuações de 200 caracteres por checkpoint, excluindo o prompt. O comprimento médio, mediano e máximo do maior trecho literal está em caracteres.

| Referência | Inicial | Final |
|---|---:|---:|
| Treino da Fase 3 | 3,67 / 4 / 4 | 17,17 / 17 / 20 |
| Validação comum | 2,92 / 3 / 4 | 15,00 / 14 / 22 |
| Validação histórica 002 | 2,67 / 3 / 3 | 10,29 / 10 / 15 |
| Lima Barreto | 2,71 / 3 / 3 | 11,38 / 11 / 16 |

Sobre a referência fixa de treino da Fase 1, os resultados ao final foram 15,67 / 15 / 20 na Fase 1, 16,79 / 17 / 21 na Fase 2 e 16,67 / 16,5 / 20 na Fase 3. As 48 linhas das duas primeiras fases foram reproduzidas integralmente. A cobertura por correspondências de pelo menos 32 caracteres foi zero nas 192 comparações principais e nas 72 suplementares. Esse resultado se restringe à cópia literal de trechos nas amostras coletadas. [Correspondências e documentos](memorization.csv) · [Referência fixa](memorization-common-train.csv)

A análise levou **5 min 33,68 s**, com pico de **361,6 MiB**. Os 50 hashes de checkpoints históricos conferiram antes e depois da execução. Os 41 estados da Fase 3 e seus três aliases também conferiram. Os resultados são locais nesta branch, com os binários e os documentos locais ignorados pelo Git. [Relatório estruturado](report.json) · [Recursos da análise](analysis-time.txt) · [Eventos de execução](run-events.jsonl)

## Recuperação

O executor reutiliza a inicialização, as atualizações, a avaliação e a captura/restauração de estado da Fase 2. A Fase 3 verifica o estado do AdamW ao fim de cada atualização. O teste de equivalência compara pesos, AdamW, RNGs e métricas com a Fase 2 e com uma retomada simulada.

A cada 500 passos o executor grava o estado e, em seguida, seu SHA-256. As duas escritas são atômicas e sincronizadas com o disco. Cada par publicado é preservado localmente; os aliases são hard links. O marcador SHA-256 certifica a conclusão da gravação, de modo que uma interrupção antes dele permite repetir as atualizações a partir do par publicado anterior. A recuperação verifica o estado mais recente, o estado indicado como melhor e a compatibilidade dos históricos. Um alias que coincide com o hash registrado pode restaurar um arquivo canônico ausente ou corrompido. Se faltar comprovação de qualquer estado necessário, a recuperação encerra com diagnóstico e preserva os arquivos para investigação.

O commit de origem é metadado de proveniência. A retomada compara a configuração científica, versões do ambiente, hashes de implementação e de dados. Uma alteração isolada de HEAD é compatível. As interrupções e retomadas observadas ficam em `run-events.jsonl`. [Executor](execute.py) · [Testes de recuperação](test_phase3.py)

## Reprodução

Execute da raiz do repositório em uma cópia local com os dados e checkpoints históricos verificados, com o diretório de checkpoints da Fase 3 e os arquivos de resultados da Fase 3 livres para receber uma nova execução.

```bash
set -euo pipefail
export PYTHONPATH=.
phase=experiments/003/phase-03
test ! -e checkpoints/experiment-003-phase3
test ! -e "$phase/training.log"
{
  for suite in tests experiments/003/preparation experiments/002/phase-04 \
               experiments/003/phase-01 experiments/003/phase-02 "$phase"; do
    .venv/bin/python -m unittest discover -s "$suite" -v || exit 1
  done
} > "$phase/tests.txt" 2>&1
/usr/bin/time -v -o "$phase/training-time.txt" \
  .venv/bin/python "$phase/execute.py" > "$phase/training.log" 2>&1
/usr/bin/time -v -o "$phase/analysis-time.txt" \
  .venv/bin/python "$phase/analysis.py" > "$phase/analysis.log" 2>&1
```

Em caso de interrupção operacional, acrescente `--resume` ao executor, use `>>` para anexar ao log e grave a medição de tempo da retomada em um arquivo separado.
