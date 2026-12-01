# Revisão do PR #2 · Preparação do Experimento 003

## Decisões científicas aprovadas

- Usar as 101 entradas históricas na ordem original. As taxas observadas de desconhecidos nos corpora combinados, **0,1618%, 0,1534% e 0,1636%**, foram aceitas.
- Preservar integralmente os três corpora e seus manifestos. A distribuição temática, com baixa representação de material educacional e ausência de diálogos cotidianos, é uma limitação experimental aceita. A simulação de classificação permanece descritiva.
- Investigar o efeito combinado de volume e composição dos dados. Como a composição varia entre as fases, o desenho não permite atribuir causalidade exclusivamente ao volume.
- Reservar o holdout independente para a avaliação comparativa final, sem usá-lo na seleção de checkpoints, no ajuste de hiperparâmetros ou em outras decisões intermediárias.

## Integração e integridade

O adaptador `corpus_manifest.py` confere os manifestos contra os hashes registrados em `manifests.sha256`. Verifica a cumulatividade, a identidade de cada entrada entre fases e o hash da validação comum. Rejeita o holdout como entrada e detecta a sobreposição por ID ou conteúdo entre treino, validação e holdout. Lê somente os textos de treino da fase selecionada e os da validação, em ordem de manifesto. Para cada texto, confere SHA-256 dos bytes, decodificação UTF-8, comprimento e espaço para contexto e alvo. Os textos entram no `Partition` existente como documentos distintos, sem materialização em diretórios intermediários.

Para validar uma fase sem iniciar treino, execute da raiz do repositório:

```bash
.venv/bin/python corpus_manifest.py experiments/003/preparation/corpus-5m.json
```

Quando houver autorização de treino, a opção `--manifest` de `train.py` selecionará as 101 entradas ordenadas do vocabulário histórico. O checkpoint registra os hashes de treino, validação e vocabulário sob a modalidade `manifest`. Uma retomada exige a mesma modalidade, os mesmos hashes, a mesma ordem de tokens e o mesmo tamanho de vocabulário. O caminho padrão de saída dessa modalidade fica em `checkpoints/experiment-003/`. Os fluxos `--corpus` e `--documents` conservam seus dados, vocabulário e caminho padrão. O SHA-256 do artefato do vocabulário é `69854c4f1a057629acbaa02e881579cdda4916332c3dbd505b593a897d6db694`.

## Diagnóstico do vocabulário

`Vocabulary.encode()` usa o índice zero para caracteres ausentes. A representação explícita `�` também ocupa esse índice. Cada ocorrência continua ocupando uma posição na janela e entra no cálculo da loss como índice zero. Assim, entradas diferentes ficam indistinguíveis no modelo, e a geração só pode produzir o símbolo de índice zero para essa classe. O diagnóstico lê os textos verificados e conta diretamente as ocorrências que produzem esse índice.

| Corpus combinado | Índices zero | Taxa | Letras comuns do português | Pontuação | Alfabetos não latinos ou símbolos técnicos | Espaços | Outros |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 milhões | 8.115 | 0,1618% | 27,83% | 29,60% | 27,84% | 5,15% | 9,59% |
| 7 milhões | 10.782 | 0,1534% | 32,03% | 27,77% | 25,39% | 5,25% | 9,55% |
| 10 milhões | 16.468 | 0,1636% | 33,02% | 24,36% | 25,57% | 7,88% | 9,17% |

As proporções das classes usam como denominador os desconhecidos. As classes são exclusivas e heurísticas. `%` entra em símbolos técnicos, `W` em outros caracteres latinos e o espaço inseparável em espaços. O [JSON detalhado](review-report.json) contém frequência de cada ponto de código, métricas separadas de treino e validação, os dez documentos com mais ocorrências em cada corpus e os três maiores contribuintes por caractere de interesse.

| Caractere | 5 milhões | 7 milhões | 10 milhões | Efeito da conversão para índice zero |
|---|---:|---:|---:|---|
| `à` | 2.062 | 3.156 | 4.967 | Perde a marca de crase em palavras e construções frequentes. |
| Travessão `—` | 1.440 | 1.597 | 1.847 | Perde marcas de diálogo e de incisos. |
| Espaço inseparável U+00A0 | 410 | 558 | 1.290 | Uma separação tipográfica passa a [UNK]. |
| `%` | 361 | 548 | 1.036 | Percentuais perdem o símbolo de unidade. |
| `W` | 443 | 611 | 920 | Nomes, siglas e unidades perdem a letra maiúscula. |

Nos corpora de 5 e 7 milhões, *Histórias brasileiras* lidera com 895 ocorrências, seguido por *Ao entardecer* (367) e *Trombone baixo* (346). No de 10 milhões, *Guerra de Canudos* lidera com 1.099, seguido por *Histórias brasileiras* (895) e *Samba* (419).

A comparação inicial manterá as 101 entradas e registrará a taxa de [UNK]. Em uma variante futura, seria possível testar isoladamente a equivalência tipográfica entre U+00A0 e espaço comum ou priorizar `à` e `—` no vocabulário. Uma mudança de vocabulário exigiria reavaliar a capacidade das camadas e a compatibilidade dos checkpoints.

## Composição temática

A amostragem por título, fonte e conteúdo encontrou verbetes conceituais classificados como históricos por associação com as categorias de origem. A tabela simula reclassificar *Small science*, *Leis de Kepler*, *Mesas girantes*, *Tabuleiro ouija*, *História natural* e *Empirismo* como enciclopédicos. Em cada fase entram apenas os verbetes presentes no manifesto. *História da ciência* e *Revolução Científica* mantêm a classificação histórica no cenário. *Literatura do Brasil* permanece enciclopédico por ser um verbete sobre literatura. Os capítulos didáticos do Wikilivros ficam na categoria educacional. A revisão é amostral e não altera a seleção ou os rótulos de origem.

| Categoria | 5 milhões atual → simulado | 7 milhões atual → simulado | 10 milhões atual → simulado |
|---|---:|---:|---:|
| Literatura | 37,14% → 37,14% | 32,68% → 32,68% | 27,52% → 27,52% |
| Enciclopédico | 29,89% → 30,72% | 31,54% → 32,49% | 33,53% → 34,81% |
| Científico e educacional | 3,00% → 3,00% | 2,14% → 2,14% | 1,49% → 1,49% |
| Histórico e institucional | 29,97% → 29,15% | 33,65% → 32,70% | 37,46% → 36,18% |
| Diálogos e cotidiano | 0% → 0% | 0% → 0% | 0% → 0% |

As propostas deslocariam 41.518, 66.854 e 129.005 caracteres, respectivamente. A categoria científica e educacional continua abaixo da meta.

### Fontes para investigação posterior

- **Ciência:** SciELO Brasil disponibiliza artigos em português em XML. Selecionar artigos cuja declaração de licença confirme CC BY ou CC0, verificando material de terceiros. [Política de acesso aberto](https://www.scielo.org/pt-br/sobre-o-scielo/declaracao-de-acesso-aberto/) · [Schema de licenças](https://scielo.readthedocs.io/projects/scielo-publishing-schema/pt-br/1.5-branch/narr/scielo-brasil.html)
- **Educação:** ampliar livros e capítulos didáticos do Wikilivros, com atribuição da revisão e CC BY-SA 4.0. A Wikiversidade é uma fonte adicional para verificar por página. [Wikilivros](https://pt.wikibooks.org/wiki/Wikilivros:Sobre) · [Wikiversidade](https://pt.wikiversity.org/wiki/Guia_Wikiversidade)
- **Fala e diálogo:** o C-ORAL-BRASIL se encaixa no objetivo de fala informal, mas a permissão de reutilização e redistribuição precisa ser confirmada para cada subconjunto. A coleção brasileira do Common Voice verificada é de fala lida. Notas taquigráficas do Senado são candidatas a diálogo institucional público, condicionadas à conferência da licença aplicável ao texto e à exclusão de dados sensíveis. Nenhum conjunto ficou aprovado como diálogo cotidiano nesta revisão. [C-ORAL-BRASIL](https://c-oral-brasil.org/corpora_para_download.php) · [Common Voice](https://mozilladatacollective.com/datasets?page=2&q=common+voice) · [API do Senado](https://legis.senado.leg.br/dadosabertos/api-docs/swagger-ui/index.html)

## Prontidão

O fluxo está tecnicamente pronto para uma fase 1 autorizada com os corpora e o vocabulário aprovados. O modo `--manifest`, quando usado sem `--resume`, inicializa os pesos do zero a partir da seed configurada e usa as entradas históricas para dimensionar as camadas.

Os manifestos reconstruídos em pasta temporária coincidiram byte a byte com os originais, com requisições bloqueadas durante a reconstrução. Os hashes completos antes e depois constam no [manifesto de SHA-256](manifests.sha256). A auditoria não baixou documentos, não iniciou treino e preservou os arquivos históricos, os corpora e os checkpoints.

A validação em dados reais carregou os três manifestos e construiu as partições de 10 milhões com contexto 128, obtendo 9.506.261 janelas de treino e 472.736 de validação. A amostragem confirmou os formatos dos lotes e o deslocamento entre entrada e alvo.

Passaram os 29 testes das três suítes: 15 da suíte principal, oito da preparação e seis históricos. O teste histórico isolado reproduziu exatamente os pesos, o estado do AdamW e os estados aleatórios após duas atualizações. Os SHA-256 dos cinco manifestos, do vocabulário e dos 26 arquivos de checkpoint históricos conferiram depois dos testes.
