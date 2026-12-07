"""
Dashboard — Fatores clínicos associados ao diabetes (PI-4, IESB)
Execução local:  streamlit run app.py
Os números vêm dos artefatos gerados pelo notebook (models/, results/, data/processed/).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

RAIZ = Path(__file__).resolve().parent
COR = {0: "#2a6f97", 1: "#c8553d"}
COR_NOME = {"Sem diabetes": COR[0], "Com diabetes": COR[1]}
COR_MODELO = {"Regressão logística": "#2a6f97", "Árvore de decisão": "#7b9e3a", "Random forest": "#c8553d"}
ARQ_MODELO = {"Regressão logística": "logistica", "Árvore de decisão": "arvore", "Random forest": "random_forest"}
ROTULOS = {
    "Gestacoes": "Gestações", "Glicose": "Glicose (mg/dL)", "PressaoDiastolica": "Pressão diastólica (mmHg)",
    "EspessuraPele": "Espessura da pele (mm)", "Insulina": "Insulina (µU/mL)", "IMC": "IMC (kg/m²)",
    "HistoricoFamiliar": "Histórico familiar (índice)", "Idade": "Idade (anos)",
}
PREDITORAS = list(ROTULOS)

st.set_page_config(page_title="Diabetes — PI-4 IESB", page_icon="🩺", layout="wide")


# ---------------------------------------------------------------- carga
@st.cache_data
def carregar():
    dados = pd.read_csv(RAIZ / "data" / "processed" / "diabetes_tratado.csv")
    bruto = pd.read_csv(RAIZ / "data" / "raw" / "diabetes.csv")
    res = json.loads((RAIZ / "results" / "resultados.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(RAIZ / "results" / "predicoes_teste.csv", index_col=0)
    odds = pd.read_csv(RAIZ / "results" / "odds_ratios.csv", index_col=0)
    imp = pd.read_csv(RAIZ / "results" / "importancia_permutacao.csv")
    zeros = pd.read_csv(RAIZ / "results" / "zeros_invalidos.csv", index_col=0)
    outl = pd.read_csv(RAIZ / "results" / "outliers_iqr.csv")
    mw = pd.read_csv(RAIZ / "results" / "testes_mann_whitney.csv")
    dic = pd.read_csv(RAIZ / "results" / "dicionario_dados.csv")
    return dados, bruto, res, pred, odds, imp, zeros, outl, mw, dic


@st.cache_resource
def modelos():
    return {nome: joblib.load(RAIZ / "models" / f"{arq}.joblib") for nome, arq in ARQ_MODELO.items()}


df, bruto, RES, PRED, ODDS, IMP, ZEROS, OUTL, MW, DIC = carregar()
MODELOS = modelos()
df["Diagnóstico"] = df["Diabetes"].map({0: "Sem diabetes", 1: "Com diabetes"})


def metricas(y, prob, limiar):
    pred = (prob >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    esp = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {"Acurácia": (tp + tn) / len(y), "Sensibilidade": sens, "Especificidade": esp,
            "Precisão": prec, "F1": f1, "VP": tp, "FP": fp, "FN": fn, "VN": tn}


def pct(x):
    return f"{x * 100:.1f}%".replace(".", ",")


def num(x, casas=3):
    return f"{x:.{casas}f}".replace(".", ",")


# ---------------------------------------------------------------- cabeçalho
st.title("🩺 Fatores clínicos associados ao diabetes")
st.caption("Projeto Integrador IV — Ciência de Dados e IA (IESB) · Gustavo dos Santos Garcia · "
           "Base Pima Indians Diabetes (NIDDK; Smith et al., 1988) · 768 pacientes")

# ---------------------------------------------------------------- filtros
with st.sidebar:
    st.header("Filtros")
    st.caption("Valem para as abas Visão geral e Exploração.")
    f_idade = st.slider("Idade (anos)", 21, 81, (21, 81))
    f_imc = st.slider("IMC (kg/m²)", 18.0, 68.0, (18.0, 68.0), step=0.5)
    f_gest = st.slider("Número de gestações", 0, 17, (0, 17))
    f_diag = st.multiselect("Diagnóstico", ["Sem diabetes", "Com diabetes"], default=["Sem diabetes", "Com diabetes"])
    incluir_imc_ausente = st.checkbox("Incluir pacientes sem IMC registrado", value=True)
    st.divider()
    st.caption("Projeto educacional. Não substitui avaliação médica.")

mask = (df["Idade"].between(*f_idade) & df["Gestacoes"].between(*f_gest) & df["Diagnóstico"].isin(f_diag)
        & (df["IMC"].between(*f_imc) | (df["IMC"].isna() & incluir_imc_ausente)))
dff = df[mask]

abas = st.tabs(["📊 Visão geral", "🔎 Exploração", "🧹 Qualidade dos dados", "🤖 Modelos", "🧮 Simulador de risco", "ℹ️ Sobre"])

# ---------------------------------------------------------------- 1. visão geral
with abas[0]:
    if dff.empty:
        st.warning("Nenhuma paciente atende aos filtros. Amplie os intervalos na barra lateral.")
    else:
        c = st.columns(4)
        c[0].metric("Pacientes no recorte", f"{len(dff)}", f"{len(dff) - len(df)} vs. total" if len(dff) < len(df) else None)
        c[1].metric("Prevalência de diabetes", pct(dff["Diabetes"].mean()),
                    f"{(dff['Diabetes'].mean() - df['Diabetes'].mean()) * 100:+.1f}".replace(".", ",") + " p.p. vs. base")
        c[2].metric("Glicose mediana", f"{dff['Glicose'].median():.0f} mg/dL")
        c[3].metric("IMC mediano", f"{dff['IMC'].median():.1f} kg/m²".replace(".", ","))

        g1, g2 = st.columns(2)
        faixas = pd.cut(dff["Idade"], [20, 30, 40, 50, 60, 90], labels=["21–30", "31–40", "41–50", "51–60", "61+"])
        prev_idade = dff.groupby(faixas, observed=False)["Diabetes"].agg(["mean", "size"]).reset_index()
        prev_idade.columns = ["Faixa etária", "Prevalência", "Pacientes"]
        fig = px.bar(prev_idade, x="Faixa etária", y="Prevalência", text=prev_idade["Prevalência"].map(pct),
                     hover_data={"Pacientes": True, "Prevalência": ":.1%"}, color_discrete_sequence=[COR[1]])
        fig.update_layout(title="Prevalência de diabetes por faixa etária", yaxis_tickformat=".0%", yaxis_range=[0, 1])
        g1.plotly_chart(fig, width="stretch")

        cat_imc = pd.cut(dff["IMC"], [0, 25, 30, 35, 100], labels=["< 25 (normal)", "25–30 (sobrepeso)", "30–35 (obesidade I)", "≥ 35 (obesidade II+)"])
        prev_imc = dff.groupby(cat_imc, observed=False)["Diabetes"].agg(["mean", "size"]).reset_index()
        prev_imc.columns = ["Categoria de IMC (OMS)", "Prevalência", "Pacientes"]
        fig = px.bar(prev_imc, x="Categoria de IMC (OMS)", y="Prevalência", text=prev_imc["Prevalência"].map(pct),
                     hover_data={"Pacientes": True, "Prevalência": ":.1%"}, color_discrete_sequence=[COR[0]])
        fig.update_layout(title="Prevalência de diabetes por categoria de IMC", yaxis_tickformat=".0%", yaxis_range=[0, 1])
        g2.plotly_chart(fig, width="stretch")

        faixa_g = pd.cut(dff["Glicose"], [0, 100, 126, 140, 200], labels=["< 100", "100–125", "126–139", "≥ 140"])
        prev_g = dff.groupby(faixa_g, observed=False)["Diabetes"].agg(["mean", "size"]).reset_index()
        prev_g.columns = ["Glicose 2 h (mg/dL)", "Prevalência", "Pacientes"]
        fig = px.bar(prev_g, x="Glicose 2 h (mg/dL)", y="Prevalência", text=prev_g["Prevalência"].map(pct),
                     hover_data={"Pacientes": True, "Prevalência": ":.1%"}, color_discrete_sequence=["#7b9e3a"])
        fig.update_layout(title="Prevalência de diabetes por faixa de glicose", yaxis_tickformat=".0%", yaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        st.info("**Leitura:** a prevalência sobe de forma clara com a glicose, com o IMC e com a idade. "
                "Esses três padrões são os mesmos que a regressão logística confirma na aba **Modelos**.")

# ---------------------------------------------------------------- 2. exploração
with abas[1]:
    if dff.empty:
        st.warning("Nenhuma paciente atende aos filtros.")
    else:
        c1, c2 = st.columns([1, 2])
        var = c1.selectbox("Variável", PREDITORAS, format_func=ROTULOS.get, index=1)
        tipo = c1.radio("Gráfico", ["Histograma", "Boxplot", "Violino"], horizontal=False)
        s = dff.groupby("Diagnóstico")[var].describe()[["count", "mean", "50%", "std"]].round(2)
        s.columns = ["n", "média", "mediana", "desvio-padrão"]
        c1.dataframe(s, width="stretch")
        teste = MW.set_index("variável").loc[var]
        c1.caption(f"Mann-Whitney (base completa): p = {teste['p-valor']:.1e}; efeito rank-biserial = {num(teste['efeito (rank-biserial)'])}.")
        if tipo == "Histograma":
            fig = px.histogram(dff, x=var, color="Diagnóstico", barmode="overlay", opacity=0.6, nbins=30,
                               histnorm="probability density", color_discrete_map=COR_NOME, labels={var: ROTULOS[var]})
        elif tipo == "Boxplot":
            fig = px.box(dff, x="Diagnóstico", y=var, color="Diagnóstico", points="outliers", color_discrete_map=COR_NOME, labels={var: ROTULOS[var]})
        else:
            fig = px.violin(dff, x="Diagnóstico", y=var, color="Diagnóstico", box=True, color_discrete_map=COR_NOME, labels={var: ROTULOS[var]})
        fig.update_layout(title=f"{ROTULOS[var]} por diagnóstico", legend_title="")
        c2.plotly_chart(fig, width="stretch")

        st.subheader("Relação entre duas variáveis")
        d1, d2 = st.columns(2)
        vx = d1.selectbox("Eixo X", PREDITORAS, index=5, format_func=ROTULOS.get)
        vy = d2.selectbox("Eixo Y", PREDITORAS, index=1, format_func=ROTULOS.get)
        fig = px.scatter(dff, x=vx, y=vy, color="Diagnóstico", color_discrete_map=COR_NOME, opacity=0.7,
                         labels={vx: ROTULOS[vx], vy: ROTULOS[vy]}, hover_data=["Idade", "Gestacoes"])
        fig.update_layout(legend_title="")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Correlação de Spearman no recorte")
        corr = dff[PREDITORAS + ["Diabetes"]].corr(method="spearman")
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(fig, width="stretch")
        st.download_button("Baixar o recorte filtrado (CSV)", dff.drop(columns="Diagnóstico").to_csv(index=False).encode("utf-8"),
                           "diabetes_recorte.csv", "text/csv")

# ---------------------------------------------------------------- 3. qualidade
with abas[2]:
    st.markdown("A base não tem células vazias, mas usa **0** para registrar exames não realizados. "
                "Em glicose, pressão, espessura da pele, insulina e IMC, zero é fisiologicamente impossível. "
                "Esses zeros foram tratados como **dados ausentes**.")
    q1, q2 = st.columns([3, 2])
    z = ZEROS.reset_index().rename(columns={"index": "Variável"})
    z.columns = ["Variável", "Zeros (n)", "Zeros (%)"]
    fig = px.bar(z.sort_values("Zeros (%)"), x="Zeros (%)", y="Variável", orientation="h", text="Zeros (%)",
                 color_discrete_sequence=[COR[1]])
    fig.update_traces(texttemplate="%{text:.1f}%")
    fig.update_layout(title="Registros com valor zero inválido", xaxis_range=[0, 60])
    q1.plotly_chart(fig, width="stretch")
    q2.markdown("**Decisões de tratamento**")
    q2.markdown(
        "- **Zeros inválidos → ausentes (NaN).** Remover as linhas eliminaria 49% da base.\n"
        "- **Imputação pela mediana**, calculada **só no treino** e aplicada dentro do pipeline, para não vazar informação do teste.\n"
        "- **A ausência não depende do desfecho:** teste qui-quadrado com p > 0,16 em Insulina, Espessura da pele e Pressão.\n"
        "- **Outliers mantidos:** são raros e clinicamente plausíveis (critério de Tukey, 1,5·IQR).\n"
        "- **Análise de sensibilidade:** retirar Insulina e Espessura da pele muda a AUC em menos de 0,01.")
    var_q = st.selectbox("Comparar distribuição original × tratada", ["Glicose", "PressaoDiastolica", "EspessuraPele", "Insulina", "IMC"],
                         format_func=ROTULOS.get, index=3)
    comp = pd.concat([
        pd.DataFrame({"valor": bruto.rename(columns={"Glucose": "Glicose", "BloodPressure": "PressaoDiastolica", "SkinThickness": "EspessuraPele",
                                                       "Insulin": "Insulina", "BMI": "IMC"})[var_q], "versão": "Original (zeros incluídos)"}),
        pd.DataFrame({"valor": df[var_q].fillna(RES["medianas_treino"][var_q]), "versão": "Tratada (zeros → mediana do treino)"}),
    ])
    fig = px.histogram(comp, x="valor", color="versão", barmode="overlay", opacity=0.55, nbins=40,
                       color_discrete_sequence=["#999999", COR[0]], labels={"valor": ROTULOS[var_q]})
    fig.update_layout(legend_title="", title=f"{ROTULOS[var_q]}: antes e depois do tratamento")
    st.plotly_chart(fig, width="stretch")
    st.caption("A imputação pela mediana cria um pico artificial no valor mediano. Por isso a análise de sensibilidade testa o modelo sem as duas variáveis mais incompletas.")
    st.subheader("Valores atípicos (critério de Tukey)")
    st.dataframe(OUTL.rename(columns={"variável": "Variável"}), width="stretch", hide_index=True)
    st.subheader("Dicionário de dados")
    st.dataframe(DIC, width="stretch", hide_index=True)

# ---------------------------------------------------------------- 4. modelos
with abas[3]:
    st.markdown(f"Treino: **{RES['n_treino']}** pacientes · Teste: **{RES['n_teste']}** pacientes (separação estratificada 80/20, semente {RES['seed']}). "
                f"Hiperparâmetros escolhidos por validação cruzada com 5 partições. Modelo final: **{RES['modelo_final']}**.")
    cv_tab = pd.DataFrame([{"Modelo": m, "AUC média (CV)": v["auc_media"], "Desvio-padrão": v["auc_dp"],
                            "Hiperparâmetros": ", ".join(f"{k}={vv}" for k, vv in v["hiperparametros"].items())}
                           for m, v in RES["cv"].items()])
    st.dataframe(cv_tab.style.format({"AUC média (CV)": "{:.3f}", "Desvio-padrão": "{:.3f}"}), width="stretch", hide_index=True)

    st.subheader("Simule o limiar de decisão")
    m1, m2 = st.columns([1, 2])
    modelo_sel = m1.selectbox("Modelo", list(MODELOS), index=0)
    limiar = m1.slider("Limiar de probabilidade", 0.05, 0.95, float(RES["limiar_triagem"]) if modelo_sel == RES["modelo_final"] else 0.5, 0.01,
                       help="Pacientes com probabilidade acima do limiar são classificadas como 'com diabetes'.")
    y_te = PRED["Diabetes"].values
    prob = PRED[f"prob_{modelo_sel}"].values
    mt = metricas(y_te, prob, limiar)
    m1.metric("Sensibilidade", pct(mt["Sensibilidade"]))
    m1.metric("Especificidade", pct(mt["Especificidade"]))
    m1.metric("Acurácia", pct(mt["Acurácia"]))
    m1.metric("ROC-AUC (independe do limiar)", num(roc_auc_score(y_te, prob)))
    m1.caption(f"Limiar de triagem sugerido pelo notebook: {num(RES['limiar_triagem'], 2)} (o maior limiar com sensibilidade ≥ 80% no treino).")
    cm = np.array([[mt["VN"], mt["FP"]], [mt["FN"], mt["VP"]]])
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", x=["Previsto: não", "Previsto: sim"], y=["Real: não", "Real: sim"])
    fig.update_layout(title=f"Matriz de confusão no teste — {modelo_sel}, limiar {num(limiar, 2)}", coloraxis_showscale=False)
    m2.plotly_chart(fig, width="stretch")
    m2.markdown(f"Com este limiar, o modelo **detecta {mt['VP']} de {mt['VP'] + mt['FN']} diabéticas** e gera **{mt['FP']} falsos alarmes** "
                f"entre {mt['FP'] + mt['VN']} não diabéticas.")

    r1, r2 = st.columns(2)
    fig = go.Figure()
    for nome in MODELOS:
        p = PRED[f"prob_{nome}"].values
        fpr, tpr, _ = roc_curve(y_te, p)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nome} (AUC {num(roc_auc_score(y_te, p))})", line=dict(color=COR_MODELO[nome], width=2.5)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Aleatório", line=dict(color="gray", dash="dash")))
    fig.update_layout(title="Curvas ROC no conjunto de teste", xaxis_title="1 − especificidade", yaxis_title="Sensibilidade", legend=dict(x=0.35, y=0.08))
    r1.plotly_chart(fig, width="stretch")

    tt = pd.DataFrame(RES["teste"]).T[["Acurácia", "Sensibilidade", "Especificidade", "Precisão", "F1", "ROC-AUC", "Brier"]]
    r2.markdown("**Métricas no teste (limiar 0,5)**")
    r2.dataframe(tt.style.format("{:.3f}"), width="stretch")
    r2.caption("A árvore tem a maior acurácia no teste, mas a menor AUC e a maior variação na validação cruzada (0,782 ± 0,043). "
               "Com só 154 pacientes no teste, a escolha do modelo segue a validação cruzada, definida antes de olhar o teste.")

    st.subheader("O que mais pesa no risco?")
    o1, o2 = st.columns(2)
    od = ODDS.reset_index().rename(columns={"index": "Variável"}).sort_values("OR")
    od["Variável"] = od["Variável"].map(ROTULOS)
    fig = go.Figure(go.Scatter(x=od["OR"], y=od["Variável"], mode="markers", marker=dict(size=10, color=COR[0]),
                               error_x=dict(type="data", symmetric=False, array=od["IC95% superior"] - od["OR"], arrayminus=od["OR"] - od["IC95% inferior"]),
                               hovertemplate="%{y}: OR %{x:.2f}<extra></extra>"))
    fig.add_vline(x=1, line_dash="dash", line_color="gray")
    fig.update_layout(title="Razão de chances por 1 desvio-padrão (IC 95%)", xaxis_type="log", xaxis_title="OR (escala log)")
    o1.plotly_chart(fig, width="stretch")
    o1.caption("Barras que cruzam a linha 1 indicam efeito não significativo a 5%. Glicose, IMC, gestações e histórico familiar são significativos.")
    imp = IMP.copy()
    imp["variável"] = imp["variável"].map(ROTULOS)
    fig = px.bar(imp.sort_values("queda média da AUC"), x="queda média da AUC", y="variável", color="modelo", barmode="group", orientation="h",
                 color_discrete_map=COR_MODELO, labels={"variável": "", "queda média da AUC": "Queda da AUC ao embaralhar a variável"})
    fig.update_layout(title="Importância por permutação (teste)", legend_title="")
    o2.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 5. simulador
with abas[4]:
    st.markdown("Informe os dados de uma paciente hipotética. O modelo estima a **probabilidade de diabetes**. "
                "Campos marcados como *não informado* são preenchidos com a mediana do treino, como no pipeline.")
    st.warning("Ferramenta didática, treinada com 768 mulheres Pima (EUA, 1988). Não serve para diagnóstico.", icon="⚠️")
    med = RES["medianas_treino"]
    s1, s2, s3 = st.columns(3)
    entrada = {}
    entrada["Glicose"] = s1.slider("Glicose 2 h após TOTG (mg/dL)", 44, 199, int(med["Glicose"]))
    entrada["IMC"] = s1.slider("IMC (kg/m²)", 18.0, 67.0, float(med["IMC"]), 0.1)
    entrada["Idade"] = s1.slider("Idade (anos)", 21, 81, int(med["Idade"]))
    entrada["Gestacoes"] = s2.slider("Número de gestações", 0, 17, int(med["Gestacoes"]))
    entrada["HistoricoFamiliar"] = s2.slider("Histórico familiar (índice de pedigree)", 0.08, 2.42, float(med["HistoricoFamiliar"]), 0.01)
    entrada["PressaoDiastolica"] = s2.slider("Pressão diastólica (mmHg)", 24, 122, int(med["PressaoDiastolica"]))
    sem_ins = s3.checkbox("Insulina não informada", value=False)
    entrada["Insulina"] = np.nan if sem_ins else s3.slider("Insulina 2 h (µU/mL)", 14, 846, int(med["Insulina"]))
    sem_pele = s3.checkbox("Espessura da pele não informada", value=False)
    entrada["EspessuraPele"] = np.nan if sem_pele else s3.slider("Espessura da dobra do tríceps (mm)", 7, 99, int(med["EspessuraPele"]))
    modelo_sim = s3.selectbox("Modelo", list(MODELOS), index=list(MODELOS).index(RES["modelo_final"]), key="modelo_sim")

    x = pd.DataFrame([entrada])[PREDITORAS]
    p = float(MODELOS[modelo_sim].predict_proba(x)[0, 1])
    lim = float(RES["limiar_triagem"])
    v1, v2 = st.columns([1, 1])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40}}, domain={"x": [0, 1], "y": [0, 1]},
        title={"text": f"Probabilidade estimada ({modelo_sim})"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": COR[1] if p >= lim else COR[0]},
               "steps": [{"range": [0, lim * 100], "color": "#e6eef4"}, {"range": [lim * 100, 100], "color": "#f6e1dc"}],
               "threshold": {"line": {"color": "black", "width": 3}, "value": lim * 100}}))
    fig.update_layout(height=320, margin=dict(t=70, b=20, l=30, r=30), separators=",.")
    v1.plotly_chart(fig, width="stretch")
    if p >= lim:
        v1.error(f"Acima do limiar de triagem ({pct(lim)}): o modelo sugeriria encaminhar para exame confirmatório.")
    else:
        v1.success(f"Abaixo do limiar de triagem ({pct(lim)}).")
    pipe = MODELOS["Regressão logística"]
    zx = pipe[:-1].transform(x)[0]
    contrib = pd.DataFrame({"Variável": [ROTULOS[v] for v in PREDITORAS], "Contribuição": pipe[-1].coef_[0] * zx})
    contrib = contrib.sort_values("Contribuição")
    fig = px.bar(contrib, x="Contribuição", y="Variável", orientation="h",
                 color=np.where(contrib["Contribuição"] > 0, "Aumenta o risco", "Reduz o risco"),
                 color_discrete_map={"Aumenta o risco": COR[1], "Reduz o risco": COR[0]})
    fig.update_layout(title="Por que esse valor? (regressão logística)", xaxis_title="Contribuição no log-odds em relação à paciente média", legend_title="")
    v2.plotly_chart(fig, width="stretch")
    v2.caption("Cada barra é coeficiente × valor padronizado. Barras à direita empurram a probabilidade para cima.")

# ---------------------------------------------------------------- 6. sobre
with abas[5]:
    st.markdown(f"""
**Questão de pesquisa.** Quais variáveis clínicas de rotina estão mais associadas ao diagnóstico de diabetes, e com que desempenho um modelo de aprendizado de máquina identifica as pacientes com a doença?

**Dados.** Pima Indians Diabetes Database (NIDDK), {RES['n_total']} mulheres com 21 anos ou mais, 8 variáveis clínicas e o diagnóstico (prevalência de {pct(RES['prevalencia'])}).

**Método.** Zeros inválidos tratados como ausentes, imputação pela mediana no treino, padronização, regressão logística, árvore de decisão e random forest.
Os hiperparâmetros foram escolhidos por validação cruzada estratificada com 5 partições, e os modelos foram avaliados num teste separado de {RES['n_teste']} pacientes.

**Reprodução.** `pip install -r requirements.txt` → execute `notebooks/PI4_Diabetes.ipynb` → `streamlit run app.py`.

**Limitações.** A amostra é pequena e restrita a mulheres de uma única etnia, com dados de 1988. O desfecho foi medido em até 5 anos. Os resultados não se generalizam automaticamente para a população brasileira.
""")
    st.dataframe(df.drop(columns="Diagnóstico").head(50), width="stretch")
