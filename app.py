import os
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st

# Configuração inicial da página
st.set_page_config(page_title="Heart Disease ML Explorer", layout="wide")

st.title("Heart Disease ML Explorer")
st.write("Aplicação interativa para análise exploratória e predição de risco de doença cardíaca.")

# Pasta do projeto (funciona de qualquer diretório em que o streamlit for chamado)
RAIZ = os.path.dirname(os.path.abspath(__file__))
CAMINHO_MODELO = os.path.join(RAIZ, "modelos", "modelo.joblib")
CAMINHO_LOG = os.path.join(RAIZ, "logs", "previsoes.csv")

# 1. Carregamento dos dados com @st.cache_data
@st.cache_data
def carregar_dados():
    df = pd.read_csv(os.path.join(RAIZ, "dados", "heart.csv"))
    return df

# 2. Carregamento do modelo com @st.cache_resource
@st.cache_resource
def carregar_modelo():
    return joblib.load(CAMINHO_MODELO)

if not os.path.exists(CAMINHO_MODELO):
    st.error(
        "Modelo não encontrado em `modelos/modelo.joblib`. "
        "Rode antes: `python notebooks/experimentos.py`"
    )
    st.stop()

dados_brutos = carregar_dados()
dados = dados_brutos.drop_duplicates().reset_index(drop=True)

artefato = carregar_modelo()
modelo = artefato["modelo"]
num_experimento = artefato["experimento"]
descricao_modelo = artefato.get("descricao", "")

# Significado dos códigos das colunas categóricas nesta versão da base (Kaggle).
# Os códigos foram renumerados em relação à base original de Cleveland (UCI); a
# correspondência foi conferida pelas contagens de cada categoria, que batem com a UCI.
NOMES_CP = {
    0: "0 - Assintomático",
    1: "1 - Angina atípica",
    2: "2 - Dor não anginosa",
    3: "3 - Angina típica",
}

# 3. Organização em três abas
aba_dados, aba_painel, aba_previsao = st.tabs(["Dados", "Painel", "Previsão"])

# ==============================================================================
# ABA 1: DADOS
# ==============================================================================
with aba_dados:
    st.header("Os dados")
    linhas_brutas, colunas = dados_brutos.shape
    linhas_limpas = len(dados)
    duplicadas = linhas_brutas - linhas_limpas

    st.write(
        f"A base original possui **{linhas_brutas} linhas e {colunas} colunas**. "
        f"Após remover **{duplicadas} registros duplicados**, restam **{linhas_limpas} pacientes únicos**."
    )

    st.info(
        "Nesta versão da base, `target = 1` significa **ausência** de doença cardíaca "
        "(os 164 pacientes sem doença da base de Cleveland). O modelo e o painel usam "
        "`doenca = 1 - target`, ou seja, 1 = tem doença."
    )

    st.dataframe(dados.head(20))

    col_esq, col_dir = st.columns(2)
    with col_esq:
        st.subheader("Resumo numérico")
        st.dataframe(dados.describe())

    with col_dir:
        st.subheader("Onde faltam valores")
        vazios = dados.isna().sum()
        vazios = vazios[vazios > 0]
        if len(vazios) == 0:
            st.success("Nenhum valor ausente encontrado nas 14 colunas.")
        else:
            st.dataframe(vazios.rename("ausentes"))

# ==============================================================================
# ABA 2: PAINEL
# ==============================================================================
with aba_painel:
    st.header("Panorama clínico")
    st.caption("Indicadores e proporção de doença cardíaca por grupo na base limpa.")

    # target = 1 é "sem doença" nesta base; doenca = 1 é "tem doença"
    doenca = 1 - dados["target"]
    total = len(dados)
    com_doenca = int(doenca.sum())
    taxa = com_doenca / total

    c1, c2, c3 = st.columns(3)
    c1.metric("Pacientes únicos", total)
    c2.metric("Com doença cardíaca", com_doenca)
    c3.metric("Taxa de prevalência", f"{taxa:.0%}")

    st.divider()

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Proporção com doença por tipo de dor no peito (cp)")
        taxa_cp = doenca.groupby(dados["cp"]).mean()
        taxa_cp.index = taxa_cp.index.map(NOMES_CP)
        st.bar_chart(taxa_cp)

    with g2:
        st.subheader("Proporção com doença por sexo biológico")
        taxa_sexo = doenca.groupby(dados["sex"]).mean()
        taxa_sexo.index = taxa_sexo.index.map({0: "Feminino", 1: "Masculino"})
        st.bar_chart(taxa_sexo)

# ==============================================================================
# ABA 3: PREVISÃO
# ==============================================================================
with aba_previsao:
    st.header("Avaliação de novo paciente")
    st.caption(f"Modelo ativo: Experimento #{num_experimento} ({descricao_modelo})")

    SEXO = {"Feminino": 0, "Masculino": 1}
    DOR_PEITO = {nome: codigo for codigo, nome in NOMES_CP.items()}
    GLICEMIA = {"Não (<= 120 mg/dl)": 0, "Sim (> 120 mg/dl)": 1}
    ECG = {
        "0 - Hipertrofia ventricular esquerda": 0,
        "1 - Normal": 1,
        "2 - Anormalidade onda ST-T": 2,
    }
    ANGINA_EXERCICIO = {"Não": 0, "Sim": 1}
    INCLINACAO_ST = {"0 - Descendente": 0, "1 - Plana": 1, "2 - Ascendente": 2}
    TALASSEMIA = {
        "1 - Defeito fixo": 1,
        "2 - Normal": 2,
        "3 - Defeito reversível": 3,
    }

    col_a, col_b = st.columns(2)

    with col_a:
        idade = st.number_input("Idade (anos)", min_value=18, max_value=110, value=54)
        sexo = st.selectbox("Sexo biológico", list(SEXO.keys()))
        cp = st.selectbox("Tipo de dor no peito", list(DOR_PEITO.keys()))
        pressao = st.number_input("Pressão arterial em repouso (mm Hg)", min_value=80, max_value=220, value=130)
        colesterol = st.number_input("Colesterol sérico (mg/dl)", min_value=100, max_value=600, value=240)
        glicemia = st.selectbox("Glicemia em jejum > 120 mg/dl", list(GLICEMIA.keys()))
        ecg = st.selectbox("Eletrocardiograma em repouso", list(ECG.keys()), index=1)

    with col_b:
        freq_max = st.number_input("Frequência cardíaca máxima atingida", min_value=60, max_value=230, value=150)
        angina = st.selectbox("Angina induzida por exercício", list(ANGINA_EXERCICIO.keys()))
        oldpeak = st.number_input("Depressão de ST (oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
        slope = st.selectbox("Inclinação do segmento ST", list(INCLINACAO_ST.keys()), index=2)
        # ca = 4 não é um valor real: na base original é o código de "valor ausente"
        vasos = st.selectbox("Nº de vasos principais coloridos (0 a 3)", [0, 1, 2, 3])
        thal = st.selectbox("Talassemia", list(TALASSEMIA.keys()), index=1)

    if st.button("Prever", type="primary"):
        caso = pd.DataFrame([{
            "age": idade,
            "sex": SEXO[sexo],
            "cp": DOR_PEITO[cp],
            "trestbps": pressao,
            "chol": colesterol,
            "fbs": GLICEMIA[glicemia],
            "restecg": ECG[ecg],
            "thalach": freq_max,
            "exang": ANGINA_EXERCICIO[angina],
            "oldpeak": oldpeak,
            "slope": INCLINACAO_ST[slope],
            "ca": vasos,
            "thal": TALASSEMIA[thal],
        }])

        resposta = int(modelo.predict(caso)[0])
        chance = float(modelo.predict_proba(caso)[0][1])

        if resposta == 1:
            resultado_texto = "Alto risco de doença cardíaca"
            st.error(f"**{resultado_texto}.** Probabilidade estimada: **{chance:.0%}**.")
        else:
            resultado_texto = "Baixo risco de doença cardíaca"
            st.success(f"**{resultado_texto}.** Probabilidade de risco: **{chance:.0%}**.")

        # Gravação obrigatória em arquivo (data/hora, entradas, resultado e nº do experimento)
        os.makedirs(os.path.dirname(CAMINHO_LOG), exist_ok=True)
        caminho_log = CAMINHO_LOG

        registro = caso.copy()
        registro.insert(0, "data_hora", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        registro.insert(1, "experimento", num_experimento)
        registro["resultado_classe"] = resposta
        registro["resultado_texto"] = resultado_texto
        registro["probabilidade"] = round(chance, 4)

        if os.path.exists(caminho_log):
            registro.to_csv(caminho_log, mode="a", header=False, index=False)
        else:
            registro.to_csv(caminho_log, mode="w", header=True, index=False)

        st.caption("Registro salvo em `logs/previsoes.csv`.")

    # Exibe o histórico gravado na própria tela
    caminho_log = CAMINHO_LOG
    if os.path.exists(caminho_log):
        st.divider()
        st.subheader("Registro de previsões realizadas")
        df_log = pd.read_csv(caminho_log)
        st.dataframe(df_log.tail(10))
