# Classificador de Qualidade de Vinhos (Vinho Verde)

Projeto de classificação supervisionada que prevê a **qualidade** (`quality`, nota de 0 a 10
atribuída por especialistas) de vinhos portugueses *Vinho Verde* a partir de 11 medidas
físico-químicas. Segue a arquitetura do projeto `cartao/`: um módulo de dados, um de
treinamento, um de inferência e um orquestrador, com balanceamento de classes, busca de
hiperparâmetros e persistência dos modelos.

Avalia **três metaestimadores de ensemble** — Random Forest, Gradient Boosting e Extra Trees —
e seleciona o de melhor desempenho.

> Base: Wine Quality (Cortez et al., 2009), UCI Machine Learning Repository.

## Estrutura do projeto

```
projeto_vinho/
├── vinho/
│   ├── __init__.py
│   ├── dados.py          # PreparadorDados: monta a base única, trata, codifica, divide e balanceia
│   ├── treinamento.py    # Treinador: treina 3 ensembles, avalia e reporta importância de atributos
│   ├── inferencia.py     # Inferidor: prevê a qualidade de vinhos novos + distribuição de probabilidade
│   └── main.py           # orquestra o pipeline e seleciona o melhor modelo
├── datasets/
│   ├── winequality-red.csv       # dados dos vinhos tintos
│   ├── winequality-white.csv     # dados dos vinhos brancos
│   ├── winequality.names         # descrição/nomes das colunas
│   └── winequality-combined.csv  # base única montada pelo pipeline (tintos + brancos)
├── models/               # modelos treinados (.pkl)
├── plots/                # matrizes de confusão, importância de atributos e gráfico comparativo
├── LICENSE
├── README.md
└── requirements.txt
```

## Configuração do ambiente

```bash
python -m venv .venv
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

Dependências: scikit-learn, pandas, matplotlib e imbalanced-learn (imblearn).

## Como rodar

```bash
cd vinho
python main.py        # monta a base, treina os 3 ensembles, avalia, seleciona o melhor e mostra importâncias
python inferencia.py  # prevê a qualidade de vinhos novos com a distribuição de probabilidade
```

## Decisões sobre os dados

A base vem de **dois arquivos** (tintos e brancos), com os nomes de coluna em
`winequality.names`. O pipeline os unifica em `winequality-combined.csv`. Decisões:

- **Tipo do vinho como atributo (`wine_type`)** — codificado em variável indicadora (one-hot).
- **Remoção de duplicatas exatas** — 1.177 das 6.497 linhas são idênticas; restam 5.320.
- **Sem valores ausentes** (conforme `winequality.names`).
- **Classe alvo severamente desbalanceada** — notas 5 e 6 são ≈ 77% das amostras; a nota 9
  tem apenas 5 amostras. Esse é o principal desafio.

### SMOTE: antes ou depois do split

O `PreparadorDados` tem a flag `smote_antes_split`:

- **`True` (padrão)** — SMOTE sobre a **base inteira, antes do split**, seguindo o padrão do
  material de aula (`classificador_1.py` faz `fit_resample` antes do `train_test_split`).
  **Observação metodológica:** isso provoca *data leakage* — as amostras sintéticas das classes
  raras caem em treino e teste, o que **infla as métricas** (acurácia ≈ 0,84 e recall 1,00 nas
  notas 3 e 9). É a configuração entregue, por alinhamento ao curso.
- **`False`** — SMOTE só no treino, depois do split (sem vazamento). Métricas honestas
  (acurácia ≈ 0,52). Basta `PreparadorDados(smote_antes_split=False)`.

## Pipeline (itens a, b e c do enunciado)

### a) Fluxo de procedimentos até o treinamento (pipeline)

1. **`dados.py` — `PreparadorDados`**: `montar_base_unica` (lê tintos e brancos com `sep=';'`,
   aplica os nomes de `winequality.names`, marca `wine_type`, grava o CSV combinado) →
   `tratar_e_codificar` (remove duplicatas, one-hot em `wine_type`) → `dividir_e_balancear`
   (SMOTE — antes ou depois do split conforme a flag — e split estratificado `test_size=0.3`,
   semente 42; `k_neighbors` do SMOTE ajustado à menor classe). Salva `colunas_features`.
2. **`treinamento.py` — `Treinador`**: treina os 3 ensembles via `RandomizedSearchCV` (`cv=3`)
   otimizando **F1 macro**, **imprime os melhores hiperparâmetros** de cada busca, avalia e
   gera a **importância dos atributos** do modelo escolhido.
3. **`main.py`**: orquestra tudo e **seleciona o melhor modelo pelo F1 macro**.

### Hiperparâmetros (conforme a documentação oficial do scikit-learn)

As grades de busca seguem o User Guide (seção 1.11, Ensembles):

- **Random Forest / Extra Trees (florestas)** — parâmetros principais `n_estimators` (quanto
  mais árvores, melhor, até saturar) e `max_features` (recomendado `sqrt(n_features)` para
  classificação). Grade: `n_estimators` ∈ {200, 300, 400}, `max_features` ∈ {sqrt, log2},
  `max_depth` ∈ {None, 20, 30, 40}, `min_samples_split` ∈ {2, 5, 10}, `min_samples_leaf` ∈
  {1, 2, 4}, `criterion` ∈ {gini, entropy}. O Extra Trees ainda varia `bootstrap` (padrão
  `False`).
- **Gradient Boosting** — `n_estimators`, `learning_rate`, `max_depth` (árvores rasas 2–4),
  `min_samples_leaf`, `subsample`, `max_features`.

> Nota oficial: acima de ~10 mil amostras a doc recomenda o `HistGradientBoostingClassifier`
> (ordens de magnitude mais rápido); mantivemos o GB clássico por opção do projeto.

Hiperparâmetros escolhidos pela busca (semente 42):

| Modelo | Configuração selecionada |
|--------|--------------------------|
| Random Forest    | n_estimators=200, max_features=log2, max_depth=None, criterion=gini, min_samples_split=5 |
| Extra Trees      | n_estimators=200, max_features=sqrt, max_depth=20, criterion=entropy, bootstrap=False |
| Gradient Boosting| n_estimators=300, learning_rate=0.1, max_depth=4, subsample=0.8, max_features=None |

### b) Métricas (acurácia global, acurácia por classe e f1-score)

`avaliar_modelo` reporta **acurácia global**; **acurácia por classe** calculada **a partir da
matriz de confusão** (diagonal ÷ soma da linha = recall por classe), com a matriz salva em
`plots/`; e **F1-score** macro e ponderado, mais o `classification_report`.

Resultados na configuração padrão (SMOTE antes do split):

| Modelo                  | Acurácia global | F1-score (macro) | F1-score (ponderado) |
|-------------------------|:---------------:|:----------------:|:--------------------:|
| Random Forest           |    0,8350       |     0,8296       |       0,8296         |
| Gradient Boosting       |    0,8155       |     0,8137       |       0,8137         |
| **Extra Trees**         |  **0,8420**     |   **0,8356**     |     **0,8356**       |

Acurácia por classe (recall) do melhor modelo, Extra Trees:

| Nota (quality) | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|----------------|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Acurácia       | 1,00 | 0,95 | 0,71 | 0,45 | 0,82 | 0,97 | 1,00 |

> **Leitura honesta destes números:** o recall perfeito (1,00) nas notas 3 e 9 — que têm só
> 5 amostras reais na base — é efeito do vazamento do SMOTE antes do split, não desempenho
> real. Na configuração sem vazamento (`smote_antes_split=False`), os três modelos ficam em
> torno de **0,52 de acurácia** (Extra Trees: 0,5150 / F1-macro 0,3022), que é o patamar
> verdadeiro do problema. Note que a nota 6, a classe mais abundante e de maior sobreposição
> físico-química, continua sendo a mais difícil (≈ 0,45) mesmo com o vazamento — sinal de que
> a dificuldade real está nas classes centrais, não nos extremos.

### c) Modelo mais adequado para implantação

**Extra Trees** é o recomendado: melhor acurácia, melhor F1 macro e melhor F1 ponderado, em
ambas as configurações (antes e depois do split). Some-se a isso o **treino muito mais rápido**
que os outros dois ensembles (cortes aleatórios em vez de busca do melhor corte; sem boosting
sequencial × 7 classes), a dispensa de normalização e a importância de atributos nativa.

### Interpretabilidade — importância dos atributos (Extra Trees)

Inspirado na descrição de centroides do material de clustering, o pipeline reporta quais
atributos mais pesam na decisão. O **álcool é o mais decisivo** (≈ 0,16), seguido dos compostos
de enxofre (total e livre) e da **acidez volátil** — coerente com a literatura de enologia. O
tipo do vinho (`wine_type_white`) é o menos relevante (≈ 0,03). Gráfico em
`plots/Vinho_Extra Trees_importancias.png`.

### Boas práticas incorporadas do material de estudo

- **Saída dos melhores hiperparâmetros** da busca (`pprint(best_params_)`), como em
  `classificador_1.py`.
- **Importância dos atributos** para interpretar o modelo, análogo à descrição de centroides de
  `descrever_centroides.py`.
- **SMOTE antes do split** como padrão, alinhado ao `classificador_1.py` (com a ressalva
  metodológica documentada acima).

## Licença

Distribuído sob a licença MIT. Veja o arquivo `LICENSE`.
