# Heart Disease ML Explorer

Trabalho da 3ª Avaliação de MLOps do Curso Superior de Tecnologia em Inteligência Artificial (Faculdade Estadual Piauí - PIT), orientado pelo Prof. Douglas Lopes de Sousa Mendes.

A ideia do projeto foi pegar uma base pública de exames cardíacos, testar 6 variações de algoritmos, hiperparâmetros e dados no mesmo conjunto de teste, salvar o melhor modelo em um `Pipeline` com `joblib` e subir uma interface em Streamlit que grava um log de cada previsão realizada.

- Slides da apresentação: [Slides.pdf](Slides.pdf)
- Versão no Google Colab: [abrir notebook no Colab](https://colab.research.google.com/github/joel1fps/heart-ml-explorer/blob/main/notebooks/heart_ml_explorer_colab.ipynb)
- Casos fictícios para demonstração: [docs/casos_clinicos.html](docs/casos_clinicos.html)

## Equipe

- Joel de Freitas
- Abraham Vasquez
- Elaine Alves
- Brenda Kelly

## Sobre a base de dados

Usamos o [Heart Disease Dataset do Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset), derivado da base de Cleveland (UCI). O arquivo original tem 1025 linhas e 14 colunas, mas 723 registros são repetidos. Depois da limpeza, ficam **302 pacientes únicos** (138 com doença cardíaca e 164 sem doença).

Um detalhe importante que encontramos ao analisar os dados: nessa versão do Kaggle a coluna `target` vem invertida (`1` representa ausência de doença e `0` representa presença). Conferimos isso pelas proporções da base original de Cleveland e pela relação com variáveis clínicas como angina no exercício, idade, `oldpeak` e `ca`. Por isso criamos o alvo corrigido `doenca = 1 - target`, garantindo que o recall e o F1 realmente meçam a detecção dos pacientes doentes.

As 13 variáveis de entrada são: `age` (idade), `sex` (sexo), `cp` (tipo de dor no peito), `trestbps` (pressão em repouso), `chol` (colesterol), `fbs` (glicemia em jejum > 120 mg/dl), `restecg` (eletrocardiograma em repouso), `thalach` (frequência cardíaca máxima), `exang` (angina induzida por exercício), `oldpeak` (depressão do segmento ST), `slope` (inclinação do segmento ST), `ca` (número de vasos coloridos na fluoroscopia) e `thal` (talassemia).

## Pré-processamento

Antes de treinar qualquer modelo, removemos as duplicadas para evitar vazamento de dados entre treino e teste (um mesmo paciente aparecer nos dois lados inflaria as métricas). Depois fizemos uma única divisão estratificada 80/20 (`random_state=42`), separando 61 pacientes para teste (28 doentes e 33 saudáveis) usados igualmente em todos os experimentos.

O pré-processamento fica encapsulado em um `Pipeline` com `ColumnTransformer`:
- `SimpleImputer` (mediana nas numéricas e moda nas categóricas) para o app não quebrar caso chegue algum campo faltando;
- `StandardScaler` nas 5 colunas numéricas, necessário principalmente para o KNN não dar peso exagerado a variáveis em escalas maiores;
- `OneHotEncoder` nas 8 colunas categóricas, já que os códigos numéricos representam categorias e não grandezas.

## Experimentos e resultados

Todos os testes foram avaliados nos mesmos 61 pacientes de teste (tabela completa com tempos de treino em `modelos/tabela_experimentos.csv`):

| Exp. | Variação | Acurácia | Recall | F1-Score |
|---|---|---|---|---|
| 1 | KNN (`k=5`), base completa | 0.836 | 0.857 | 0.828 |
| 2 | Random Forest (padrão) | 0.803 | 0.786 | 0.786 |
| 3 | Gradient Boosting (padrão) | 0.770 | 0.750 | 0.750 |
| 4 | Random Forest ajustado (`200` árvores, `max_depth=6`, `class_weight="balanced"`) | 0.820 | 0.821 | 0.807 |
| 5 | Mesmo RF do exp. 4, removendo a coluna `cp` | 0.836 | 0.821 | 0.821 |
| 6 | Mesmo RF do exp. 4, com treino reduzido e desbalanceado (66 saudáveis / 22 doentes) | 0.787 | 0.679 | 0.745 |

Nos experimentos 5 e 6 mantivemos exatamente a configuração do experimento 4 para isolar o efeito das alterações nos dados. Remover `cp` não derrubou o resultado porque boa parte dessa informação acaba correlacionada com `thal`, `ca` e `exang`. Já no experimento 6, reduzir e desbalancear o treino derrubou bastante o recall (deixou passar 9 dos 28 doentes). Vale notar também que, como o conjunto de teste tem 61 casos, cada erro muda cerca de 1,6 ponto percentual na acurácia.

## Modelo escolhido

Entre os modelos treinados com a base completa (experimentos 1 a 4), o critério implementado em `notebooks/experimentos.py` seleciona o maior F1-Score e usa o Recall como desempate, já que deixar de identificar um paciente doente é o erro mais crítico nesse cenário.

O vencedor foi o **Experimento 1 (KNN com k=5)**, com F1 de 0.828, recall de 0.857 (detectou 24 de 28 doentes) e treino bem mais rápido que as árvores. Em contrapartida, o KNN não entrega importância de variáveis de forma direta e suas probabilidades saem em degraus de 20% por causa dos 5 vizinhos. O pipeline completo está salvo em `modelos/modelo.joblib`.

## Aplicativo Streamlit

O arquivo `app.py` sobe uma aplicação com três abas (**Dados**, **Painel** e **Previsão**). Na aba de previsão, o usuário informa os 13 campos clínicos, visualiza a classificação de risco com a probabilidade estimada e o sistema salva automaticamente o registro (data/hora, experimento, entradas e saída) em `logs/previsoes.csv`.

![Formulário de previsão](docs/img/app_formulario.png)

![Resultado da previsão](docs/img/app_alerta.png)

![Log de previsões](docs/img/app_log.png)

## Como executar localmente

Requisitos: Python 3.11 ou superior.

```bash
git clone https://github.com/joel1fps/heart-ml-explorer.git
cd heart-ml-explorer

python -m venv .venv
.venv\Scripts\activate
# no Linux/macOS: source .venv/bin/activate

python -m pip install -r requirements.txt
```

O modelo já vem treinado em `modelos/modelo.joblib`, então basta abrir o Streamlit:

```bash
python -m streamlit run app.py
```

Se quiser rodar novamente os 6 experimentos e regerar o modelo e a tabela de resultados:

```bash
python notebooks/experimentos.py
```

Caso prefira testar direto no navegador sem instalar nada, dá para executar o [notebook no Google Colab](https://colab.research.google.com/github/joel1fps/heart-ml-explorer/blob/main/notebooks/heart_ml_explorer_colab.ipynb) (ele baixa o CSV direto do repositório).

## Estrutura do repositório

```text
heart-ml-explorer/
├── app.py
├── requirements.txt
├── Slides.pdf
├── dados/
│   └── heart.csv
├── notebooks/
│   ├── experimentos.ipynb
│   ├── experimentos.py
│   └── heart_ml_explorer_colab.ipynb
├── modelos/
│   ├── modelo.joblib
│   └── tabela_experimentos.csv
├── logs/
│   └── previsoes.csv
└── docs/
    ├── slides.html
    ├── casos_clinicos.html
    └── img/
```
