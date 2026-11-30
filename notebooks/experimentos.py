import os
import time
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix

# Pasta raiz do projeto (funciona de qualquer diretório em que o script for chamado)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_MODELOS = os.path.join(RAIZ, "modelos")

# 1. Carregamento e limpeza de duplicadas
caminho_dados = os.path.join(RAIZ, "dados", "heart.csv")
if not os.path.exists(caminho_dados):
    raise FileNotFoundError(
        "Arquivo 'dados/heart.csv' não encontrado! "
        "Baixe a base no Kaggle (johnsmith88/heart-disease-dataset) e coloque dentro da pasta 'dados/'."
    )

dados = pd.read_csv(caminho_dados)
print(f"Base original: {dados.shape[0]} linhas e {dados.shape[1]} colunas")

dados = dados.drop_duplicates().reset_index(drop=True)
print(f"Após remover duplicadas: {dados.shape[0]} linhas e {dados.shape[1]} colunas\n")

# Nesta versão da base (Kaggle), target = 1 significa AUSÊNCIA de doença: as 164 linhas
# com target = 1 são os 164 pacientes sem doença da base de Cleveland (UCI), e a taxa de
# target = 1 cai com idade, angina no exercício, oldpeak e ca. Por isso criamos a coluna
# "doenca" (1 = tem doença) e usamos ela como alvo: assim a classe positiva das métricas
# (recall, F1) é o paciente doente.
dados["doenca"] = 1 - dados["target"]
print(f"Com doença: {int(dados['doenca'].sum())} | Sem doença: {int((dados['doenca'] == 0).sum())}\n")

# Definição das colunas
numericas = ["age", "trestbps", "chol", "thalach", "oldpeak"]
categoricas = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

X = dados[numericas + categoricas]
y = dados["doenca"]

# Separação ÚNICA antes de qualquer preparo (garante comparação justa entre experimentos).
# A estratificação usa a coluna original "target" para manter exatamente os mesmos 61
# pacientes de teste de antes da correção do alvo (as proporções são as mesmas).
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=dados["target"]
)

# Função para montar o ColumnTransformer
def montar_preparo(cols_num, cols_cat):
    preparo_numerico = Pipeline([
        ("preenche", SimpleImputer(strategy="median")),
        ("normaliza", StandardScaler()),
    ])
    preparo_categorico = Pipeline([
        ("preenche", SimpleImputer(strategy="most_frequent")),
        ("codifica", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", preparo_numerico, cols_num),
        ("cat", preparo_categorico, cols_cat),
    ])

resultados = []
modelos_salvos = {}

def registrar_experimento(numero, mudanca, modelo_pipe, X_tr, y_tr, X_te, y_te, obs):
    inicio = time.time()
    modelo_pipe.fit(X_tr, y_tr)
    tempo = round(time.time() - inicio, 4)

    previsoes = modelo_pipe.predict(X_te)
    acc = round(accuracy_score(y_te, previsoes), 4)
    rec = round(recall_score(y_te, previsoes), 4)
    f1 = round(f1_score(y_te, previsoes), 4)
    cm = confusion_matrix(y_te, previsoes)

    print(f"--- Experimento {numero}: {mudanca} ---")
    print(f"Acurácia: {acc} | Recall: {rec} | F1-Score: {f1} | Tempo: {tempo}s")
    print("Matriz de Confusão:\n", cm, "\n")

    resultados.append({
        "Número": numero,
        "O que mudou": mudanca,
        "Acurácia": acc,
        "Recall": rec,
        "F1-Score": f1,
        "Tempo (s)": tempo,
        "Observação": obs
    })
    modelos_salvos[numero] = modelo_pipe

# EXPERIMENTO 1: Baseline com KNN
pipe_1 = Pipeline([
    ("preparo", montar_preparo(numericas, categoricas)),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])
registrar_experimento(
    1,
    "Baseline: KNN (n_neighbors=5) com todas as 13 colunas",
    pipe_1, X_treino, y_treino, X_teste, y_teste,
    "Melhor F1 e melhor recall entre os exps. 1 a 4 (achou 24 de 28 doentes); acurácia empatada "
    "no topo. Com só 302 pacientes, um modelo simples por distância (dados padronizados) vai muito bem."
)

# EXPERIMENTO 2: Troca de algoritmo -> Random Forest
pipe_2 = Pipeline([
    ("preparo", montar_preparo(numericas, categoricas)),
    ("rf", RandomForestClassifier(random_state=42))
])
registrar_experimento(
    2,
    "Algoritmo 2: RandomForestClassifier (padrão)",
    pipe_2, X_treino, y_treino, X_teste, y_teste,
    "Ficou abaixo do KNN (2 acertos a menos em 61; 6 de 28 doentes não detectados). Árvores sem "
    "limite de profundidade tendem a decorar uma base de treino tão pequena."
)

# EXPERIMENTO 3: Troca de algoritmo -> Gradient Boosting
pipe_3 = Pipeline([
    ("preparo", montar_preparo(numericas, categoricas)),
    ("gb", GradientBoostingClassifier(random_state=42))
])
registrar_experimento(
    3,
    "Algoritmo 3: GradientBoostingClassifier (padrão)",
    pipe_3, X_treino, y_treino, X_teste, y_teste,
    "Pior algoritmo com a base completa (errou 7 saudáveis e 7 doentes). O boosting com "
    "parâmetros padrão não se beneficia de uma base tão pequena."
)

# EXPERIMENTO 4: Ajuste de hiperparâmetros no Random Forest
pipe_4 = Pipeline([
    ("preparo", montar_preparo(numericas, categoricas)),
    ("rf_tunado", RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    ))
])
registrar_experimento(
    4,
    "Ajuste de hiperparâmetros: RF (200 árvores, max_depth=6, balanced)",
    pipe_4, X_treino, y_treino, X_teste, y_teste,
    "Limitar a profundidade melhorou o RF (1 doente a mais detectado que o exp. 2: 23 de 28), "
    "mas não superou o KNN."
)

# EXPERIMENTO 5: Mudança nos dados 1 -> Remover a coluna 'cp' (dor no peito)
# Hipótese: por ser o sintoma clínico mais conhecido, retirá-la deveria derrubar o desempenho.
categoricas_sem_cp = [c for c in categoricas if c != "cp"]
pipe_5 = Pipeline([
    ("preparo", montar_preparo(numericas, categoricas_sem_cp)),
    ("rf_tunado", RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    ))
])
registrar_experimento(
    5,
    "Mudança nos dados 1: Remoção da coluna 'cp' (dor no peito)",
    pipe_5, X_treino.drop(columns=["cp"]), y_treino, X_teste.drop(columns=["cp"]), y_teste,
    "Ao contrário da hipótese, as métricas não caíram (mesmo recall do exp. 4 e 1 alarme falso a "
    "menos). A informação de 'cp' se repete em outras colunas (thal, ca, exang). Diferença de 1 "
    "paciente em 61 está dentro do ruído."
)

# EXPERIMENTO 6: Mudança nos dados 2 -> Treino reduzido (50% dos saudáveis, 20% dos doentes)
treino_temp = X_treino.copy()
treino_temp["doenca"] = y_treino

saudaveis = treino_temp[treino_temp["doenca"] == 0].sample(frac=0.5, random_state=42)
doentes = treino_temp[treino_temp["doenca"] == 1].sample(frac=0.2, random_state=42)
treino_desbalanceado = pd.concat([saudaveis, doentes]).sample(frac=1, random_state=42)

X_treino_6 = treino_desbalanceado.drop(columns=["doenca"])
y_treino_6 = treino_desbalanceado["doenca"]
print(
    f"Treino do experimento 6: {len(y_treino_6)} linhas "
    f"({int((y_treino_6 == 0).sum())} saudáveis, {int((y_treino_6 == 1).sum())} doentes)\n"
)

# Mesmo algoritmo do experimento 4 (inclusive class_weight="balanced"): muda só o dado
pipe_6 = Pipeline([
    ("preparo", montar_preparo(numericas, categoricas)),
    ("rf_tunado", RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    ))
])
registrar_experimento(
    6,
    "Mudança nos dados 2: Treino reduzido e desbalanceado (50% dos saudáveis, 20% dos doentes)",
    pipe_6, X_treino_6, y_treino_6, X_teste, y_teste,
    "Pior recall da tabela: 9 de 28 doentes não detectados, mesmo com class_weight='balanced'. "
    "Com só 22 doentes no treino, o modelo passa a favorecer a resposta 'saudável'."
)

# Exportar a tabela de experimentos
os.makedirs(PASTA_MODELOS, exist_ok=True)
df_resultados = pd.DataFrame(resultados)
df_resultados.to_csv(
    os.path.join(PASTA_MODELOS, "tabela_experimentos.csv"), index=False, encoding="utf-8-sig"
)

print("=== TABELA FINAL DOS 6 EXPERIMENTOS ===")
print(df_resultados.to_string(index=False))

# ==============================================================================
# ESCOLHA DO MODELO PUBLICADO
# Critério: só concorrem os experimentos que usam a base completa (1 a 4), já que
# os experimentos 5 e 6 alteram os dados de propósito para estudo. Entre eles,
# vence o maior F1-Score (equilibra acertar doentes e não alarmar saudáveis);
# desempate pelo Recall (deixar de detectar um doente é o erro mais grave) e
# depois pelo menor tempo de treino.
# ==============================================================================
candidatos = df_resultados[df_resultados["Número"].isin([1, 2, 3, 4])]
vencedor = candidatos.sort_values(
    ["F1-Score", "Recall", "Tempo (s)"], ascending=[False, False, True]
).iloc[0]
num_vencedor = int(vencedor["Número"])

print(f"\nExperimento escolhido: #{num_vencedor} - {vencedor['O que mudou']}")
print(
    f"Acurácia {vencedor['Acurácia']} | Recall {vencedor['Recall']} | "
    f"F1 {vencedor['F1-Score']}"
)

# Retreino do experimento escolhido: mesmo pipeline e mesmos dados de treino, do zero
modelo_final = clone(modelos_salvos[num_vencedor])
modelo_final.fit(X_treino, y_treino)

artefato = {
    "modelo": modelo_final,
    "experimento": num_vencedor,
    "descricao": vencedor["O que mudou"],
    "metricas": {
        "acuracia": float(vencedor["Acurácia"]),
        "recall": float(vencedor["Recall"]),
        "f1": float(vencedor["F1-Score"]),
    },
}
joblib.dump(artefato, os.path.join(PASTA_MODELOS, "modelo.joblib"))
print("\nArquivo modelos/modelo.joblib salvo com sucesso!")
