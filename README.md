# ❤️ Heart Disease ML Explorer

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![Tarefa](https://img.shields.io/badge/tarefa-classifica%C3%A7%C3%A3o%20bin%C3%A1ria-1f4e8c)
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joel1fps/heart-ml-explorer/blob/main/notebooks/heart_ml_explorer_colab.ipynb)

Projeto da **3ª Avaliação de MLOps** do Curso Superior de Tecnologia em Inteligência Artificial (Faculdade Estadual Piauí, Instituto de Tecnologia - PIT). Prof. Douglas Lopes de Sousa Mendes.

O projeto segue estes passos:
1. Escolher uma base pública.
2. Rodar 6 experimentos, todos avaliados no mesmo conjunto de teste.
3. Escolher um modelo, retreiná-lo e salvá-lo com `joblib`, dentro de um `Pipeline` do scikit-learn.
4. Publicar esse modelo num aplicativo **Streamlit** que registra cada previsão feita.

📑 **Slides da apresentação:** [`Slides.pdf`](Slides.pdf)
📓 **Notebook no Google Colab:** [abrir no Colab](https://colab.research.google.com/github/joel1fps/heart-ml-explorer/blob/main/notebooks/heart_ml_explorer_colab.ipynb) (versão comentada, roda direto no navegador)

---

## 👥 Integrantes

- Joel de Freitas
- Abraham Vasquez
- Elaine Alves
- Brenda Kelly

---

## 📊 A base

| | |
|---|---|
| **Nome** | [Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) (Kaggle, derivada do UCI) |
| **O que é** | Exames clínicos de pacientes avaliados para doença arterial coronariana na Cleveland Clinic (1988). A página do Kaggle diz juntar 4 bases (Cleveland, Hungria, Suíça e Long Beach), mas os 302 pacientes únicos são os de Cleveland: a base completa teria cerca de 920 |
| **Tamanho** | 1025 linhas × 14 colunas. Sobram **302 pacientes únicos** depois de remover 723 duplicadas |
| **Alvo** | `doenca = 1 - target`: 1 = tem doença (138) · 0 = não tem (164). Ver o aviso abaixo |

<details>
<summary><b>Significado das colunas</b></summary>

| Coluna | Significado |
|---|---|
| `age` | Idade (anos) |
| `sex` | Sexo biológico (1 = masculino, 0 = feminino) |
| `cp` | Tipo de dor no peito (0 = assintomático, 1 = angina atípica, 2 = dor não anginosa, 3 = angina típica) |
| `trestbps` | Pressão arterial em repouso (mm Hg) |
| `chol` | Colesterol sérico (mg/dl) |
| `fbs` | Glicemia em jejum > 120 mg/dl (1 = sim) |
| `restecg` | Eletrocardiograma em repouso (0 = hipertrofia ventricular esquerda, 1 = normal, 2 = alteração ST-T) |
| `thalach` | Frequência cardíaca máxima atingida |
| `exang` | Angina induzida por exercício (1 = sim) |
| `oldpeak` | Depressão do segmento ST no exercício |
| `slope` | Inclinação do segmento ST (0 = descendente, 1 = plana, 2 = ascendente) |
| `ca` | Nº de vasos principais coloridos na fluoroscopia (0 a 3; o valor 4 marca dado ausente) |
| `thal` | Talassemia (1 = defeito fixo, 2 = normal, 3 = defeito reversível; o valor 0 marca dado ausente) |
| `target` | Coluna original: **1 = ausência** de doença cardíaca (ver o aviso abaixo) |

</details>

> ⚠️ **O `target` desta versão da base está invertido: 1 significa _sem_ doença.** Os indícios: as 164 linhas com `target = 1` são os 164 pacientes sem doença de Cleveland; mulheres têm 75% de `target = 1` e homens 45%; com angina no exercício a taxa cai para 23%; idade, `oldpeak` e `ca` têm correlação negativa com `target`. Por isso o projeto usa `doenca = 1 - target` como alvo.
>
> Os códigos de `cp`, `restecg`, `slope` e `thal` também foram renumerados em relação à base original da UCI. Os significados acima foram conferidos pelas contagens de cada categoria, que batem com as de Cleveland.

---

## 🧹 Pré-processamento

| Decisão | Motivo |
|---|---|
| **Alvo corrigido:** `doenca = 1 - target` | Na base, `target = 1` é ausência de doença. Assim a classe positiva das métricas (recall, F1) é o paciente doente |
| **Remoção das duplicadas** (1025 → 302 linhas) | Com as cópias, o mesmo paciente cairia no treino e no teste, e as métricas sairiam infladas |
| **Separação única** treino/teste (80/20, estratificada, `random_state=42`) | Feita antes de qualquer preparo, garante que os 6 experimentos sejam comparados no mesmo teste. Tem 28 doentes e 33 saudáveis |
| `SimpleImputer` (mediana / valor mais frequente) | A base não tem valores ausentes, mas assim um caso novo incompleto não derruba o app |
| `OneHotEncoder` nas 8 categóricas | Os códigos 0, 1, 2, 3 são rótulos, não quantidades |
| `StandardScaler` nas 5 numéricas | O KNN mede distâncias, então sem a padronização o colesterol (~250) dominaria o oldpeak (~1) |
| Tudo num `Pipeline` + `ColumnTransformer` | O preparo aprende só com o treino e é salvo junto com o modelo |

---

## 🧪 Experimentos

Todos os experimentos foram avaliados no **mesmo conjunto de teste**, com 61 pacientes (28 doentes). O recall e o F1 consideram o paciente doente como a classe positiva.

| # | Tipo | O que mudou | Acurácia | Recall | F1 | Observação |
|---|---|---|---|---|---|---|
| **1** ✅ | Algoritmo | KNN (k=5), 13 colunas | **0.836** | **0.857** | **0.828** | Melhor F1 e melhor recall; acurácia empatada no topo |
| 2 | Algoritmo | Random Forest (padrão) | 0.803 | 0.786 | 0.786 | Árvores sem limite de profundidade decoram a base pequena |
| 3 | Algoritmo | Gradient Boosting (padrão) | 0.770 | 0.750 | 0.750 | Pior algoritmo com a base completa |
| 4 | Hiperparâmetros | RF com 200 árvores, `max_depth=6`, `class_weight="balanced"` | 0.820 | 0.821 | 0.807 | Melhorou a RF, mas não superou o KNN |
| 5 | **Dados** | Sem a coluna `cp` (dor no peito) | 0.836 | 0.821 | 0.821 | Não caiu: a informação de `cp` se repete em `thal`, `ca` e `exang` |
| 6 | **Dados** | Treino reduzido e desbalanceado (66 saudáveis, 22 doentes) | 0.787 | 0.679 | 0.745 | Pior recall: deixou de detectar 9 de 28 doentes |

Nos experimentos 5 e 6 o algoritmo é exatamente o do experimento 4 (inclusive `class_weight="balanced"`); muda só o dado de treino.

> ⚠️ Com 61 pacientes no teste, 1 erro equivale a 1,6 ponto de acurácia. As diferenças entre os experimentos 1, 4 e 5 correspondem a 1 ou 2 pacientes, e com outro sorteio do teste a ordem entre eles pode mudar.

A tabela completa, com o tempo de treino, é gerada em `modelos/tabela_experimentos.csv`.

---

## 🏆 Modelo publicado: Experimento 1 (KNN)

**Critério de escolha** (está implementado em [`notebooks/experimentos.ipynb`](notebooks/experimentos.ipynb) e em [`notebooks/experimentos.py`](notebooks/experimentos.py)):
1. Só concorrem os experimentos 1 a 4, que usam a base completa.
2. Vence o maior **F1-Score**.
3. Em caso de empate, decide o maior **Recall**, porque deixar de detectar um doente é o erro mais grave. Depois, decide o menor tempo de treino.

| Melhor em quê | A que custo |
|---|---|
| Maior F1 (0.828), maior recall (0.857) e maior acurácia (0.836) | Ainda deixa passar 4 de 28 doentes e dá 6 alarmes falsos em 33 saudáveis |
| Treino de 7 a 18 vezes mais rápido que o das florestas | Não informa quais variáveis pesaram na decisão |
| Modelo simples de explicar ("parecido com quem?") | A probabilidade só vai de 20 em 20% (fração dos 5 vizinhos) |

O modelo escolhido é **retreinado** e salvo em `modelos/modelo.joblib` (um `Pipeline` com o preparo e o KNN), junto com o número do experimento e as métricas.

---

## 🖥️ O aplicativo

O app em Streamlit tem três abas: **Dados**, **Painel** e **Previsão**.

<p align="center">
  <img src="docs/img/app_formulario.png" width="720" alt="Formulário de previsão">
</p>

1. **Recebe** os 13 exames do paciente pela tela.
2. **Mostra** o resultado ("Alto" ou "Baixo risco de doença cardíaca") e a probabilidade estimada.
3. **Grava** cada previsão em `logs/previsoes.csv`. Cada linha tem a data e hora, o número do experimento, as 13 entradas e o resultado (classe, texto e probabilidade).

<p align="center">
  <img src="docs/img/app_alerta.png" width="520" alt="Resultado da previsão"><br>
  <img src="docs/img/app_log.png" width="900" alt="Registro de previsões">
</p>

---

## 🚀 Como executar

Precisa de **Python 3.11 ou mais novo**.

```bash
# 1. Baixar o projeto
git clone https://github.com/joel1fps/heart-ml-explorer.git
cd heart-ml-explorer

# 2. Criar um ambiente virtual e instalar as dependências
python -m venv .venv
.venv\Scripts\activate          # Windows (no Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt

# 3. (Opcional) Rodar de novo os 6 experimentos e gerar o modelo; o modelo já está em modelos/
python notebooks/experimentos.py

# 4. Abrir o aplicativo (abre em http://localhost:8501)
python -m streamlit run app.py
```

**Sem instalar nada:** o notebook comentado roda no Google Colab pelo botão [Abrir no Colab](https://colab.research.google.com/github/joel1fps/heart-ml-explorer/blob/main/notebooks/heart_ml_explorer_colab.ipynb). Use **Ambiente de execução → Executar tudo** a base é baixada sozinha deste repositório.

**Para a demonstração:** [`docs/casos_clinicos.html`](docs/casos_clinicos.html) traz 3 pacientes fictícios (quadro grave, tranquilo e duvidoso) com os valores de cada campo do formulário e o resultado esperado.

---

## 📁 Estrutura

```text
heart-ml-explorer/
├── dados/
│   └── heart.csv                 # Base usada (Kaggle)
├── notebooks/
│   ├── experimentos.ipynb        # Notebook com os 6 experimentos, explicações e saídas
│   ├── experimentos.py           # O mesmo código como script
│   └── heart_ml_explorer_colab.ipynb  # Versão comentada para o Google Colab
├── modelos/
│   ├── modelo.joblib             # Modelo publicado (Pipeline salvo com joblib)
│   └── tabela_experimentos.csv   # Resultados dos 6 experimentos
├── logs/
│   └── previsoes.csv             # Registro das previsões (criado no 1º uso do app)
├── docs/
│   ├── slides.html               # Fonte dos slides
│   ├── casos_clinicos.html       # 3 casos fictícios para demonstrar o app
│   └── img/                      # Capturas de tela do app
├── app.py                        # Aplicativo Streamlit
├── requirements.txt              # Dependências (versões fixadas)
├── Slides.pdf                    # Slides da apresentação
└── README.md
```
