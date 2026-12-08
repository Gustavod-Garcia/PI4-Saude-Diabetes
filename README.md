# Fatores clínicos associados ao diabetes — PI-4 (IESB)

Projeto Integrador Aplicado em Ciência de Dados e Inteligência Artificial IV
**Aluno:** Gustavo dos Santos Garcia (RA 242212004) · **Professora:** Simone de Araújo Góes Assis

**🩺 Dashboard online:** https://pi4-saude-diabetes-p8j6igmyqnhwqhbf83ukze.streamlit.app/

**Questão de pesquisa:** quais variáveis clínicas de rotina estão mais associadas ao diagnóstico de diabetes e com que desempenho um modelo de aprendizado de máquina identifica as pacientes com a doença?

## Resultados principais

| Indicador | Valor |
|---|---|
| Base | Pima Indians Diabetes (NIDDK): 768 pacientes, 8 variáveis, 34,9% com diabetes |
| Modelo final | Regressão logística (penalização L2, C = 0,1) |
| ROC-AUC na validação cruzada (5 partições) | 0,844 ± 0,016 |
| ROC-AUC no teste (154 pacientes) | 0,810 |
| Sensibilidade no teste, limiar 0,50 → limiar de triagem 0,29 | 48,1% → 81,5% |
| Fatores significativos (OR por 1 desvio-padrão) | Glicose 3,34 · IMC 2,03 · Gestações 1,47 · Histórico familiar 1,27 |

## Estrutura

```
├── app.py                      # Dashboard Streamlit (6 abas)
├── notebooks/PI4_Diabetes.ipynb # Notebook executável (17 etapas)
├── data/raw/diabetes.csv       # Base original (não alterada)
├── data/processed/             # Base tratada (zeros inválidos → ausentes)
├── models/                     # Modelos treinados (joblib)
├── results/                    # Métricas (JSON), tabelas (CSV) e figuras
├── docs/
│   ├── P1_Relatorio_Parcial_Diabetes.docx
│   ├── P1_Apresentacao_Diabetes.pptx
│   ├── P2_Artigo_Cientifico_Diabetes.docx
│   ├── P2_Artigo_Cientifico_Diabetes_com_capa.docx
│   ├── pdf/                    # versões em PDF do relatório e das duas versões do artigo
│   ├── P2_Apresentacao_Diabetes.pptx
│   └── Roteiro_Defesa.md
└── requirements.txt
```

## Como executar

```bash
git clone https://github.com/Gustavod-Garcia/PI4-Saude-Diabetes.git
cd PI4-Saude-Diabetes
pip install -r requirements.txt jupyter

# 1) Notebook (cerca de 2 minutos): abra notebooks/PI4_Diabetes.ipynb e rode "Restart & Run All"
jupyter nbconvert --to notebook --execute --inplace notebooks/PI4_Diabetes.ipynb   # alternativa pela linha de comando

# 2) Dashboard
streamlit run app.py     # abre em http://localhost:8501
```

O dashboard lê os arquivos gerados pelo notebook (`models/` e `results/`), então os números são os mesmos do notebook e do artigo. Os artefatos já estão no repositório, e o dashboard funciona sem rodar o notebook antes.

### Dashboard publicado

O dashboard está no Streamlit Community Cloud: https://pi4-saude-diabetes-p8j6igmyqnhwqhbf83ukze.streamlit.app/
Cada envio para a branch `main` atualiza o app automaticamente.

## Método (resumo)

1. Zeros fisiologicamente impossíveis (glicose, pressão, espessura da pele, insulina e IMC) foram convertidos em ausentes. O teste qui-quadrado indicou que a ausência não depende do desfecho.
2. Separação estratificada em treino (80%) e teste (20%), com semente 42.
3. Pipeline: imputação pela mediana (calculada só no treino) → padronização → modelo.
4. Regressão logística, árvore de decisão e random forest, com hiperparâmetros escolhidos por validação cruzada estratificada (5 partições, ROC-AUC).
5. Interpretação por razões de chances (statsmodels) e importância por permutação.
6. Limiar de triagem: o maior limiar com sensibilidade de pelo menos 80% nas previsões fora da partição do treino.
7. Análise de sensibilidade sem insulina e espessura da pele (a AUC muda menos de 0,01).

## Uso de IA

Ferramentas de IA generativa foram usadas como apoio na estruturação do código e na revisão dos textos, conforme declarado no artigo. As análises foram executadas e conferidas no notebook.

## Fonte dos dados

Smith, J. W. et al. (1988). *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus.* Proceedings of the Annual Symposium on Computer Application in Medical Care, p. 261–265. Cópia pública obtida em `plotly/datasets` (GitHub).
