# Roteiro de defesa — PI-4 (Diabetes)

Use este roteiro para ensaiar a apresentação. Os números vêm de `results/resultados.json`, os mesmos do artigo e do dashboard.

## Roteiro da fala (P2, cerca de 12 minutos)

| Slide | Tempo | O que dizer em uma frase |
|---|---|---|
| 1 Capa | 0:20 | Tema, autor e os três produtos: artigo, notebook e dashboard. |
| 2 Principais resultados | 1:00 | AUC de 0,81, glicose como fator dominante e 81,5% das diabéticas detectadas com o limiar de triagem. |
| 3 Problema | 1:00 | 589 milhões de adultos com diabetes e mais de 40% sem diagnóstico, por isso a triagem importa. |
| 4 Referencial | 1:00 | A literatura chega a 76–80% de acurácia, mas tem falhas de método (zeros, vazamento e uso só da acurácia). |
| 5 Dados | 1:00 | O zero representa exame não feito: virou ausente e foi imputado com a mediana do treino. |
| 6 Pipeline | 1:00 | Separação 80/20, validação cruzada com 5 partições e critério de escolha definido antes do teste. |
| 7 Matemática | 1:00 | Modelo logístico, razão de chances e por que a sensibilidade é a métrica central. |
| 8 Modelos | 1:00 | Logística e random forest empatam; a árvore é instável; fica a logística. |
| 9 Fatores | 1:00 | Glicose (×3,34), IMC (×2,03), gestações (×1,47) e histórico familiar (×1,27). |
| 10 Limiar | 1:00 | Com o limiar 0,29, a detecção passa de 26 para 44 das 54 diabéticas do teste. |
| 11–12 Dashboard | 2:00 | **Demonstração ao vivo** (veja abaixo). |
| 13 Conclusões | 0:40 | Responder à questão de pesquisa e citar as limitações. |

## Demonstração do dashboard (2 minutos)

1. Abra https://pi4-saude-diabetes-p8j6igmyqnhwqhbf83ukze.streamlit.app/ (se a internet falhar, rode `streamlit run app.py` na raiz do repositório). Abra o link uns minutos antes: o app pode levar 30 segundos para "acordar".
2. **Visão geral:** mova o filtro de idade para 40–81. A prevalência sobe de 34,9% para 52,2%.
3. **Qualidade dos dados:** escolha Insulina e mostre o pico criado pela imputação, que justifica a análise de sensibilidade.
4. **Modelos:** mova o limiar de 0,50 para 0,29 e mostre a matriz de confusão mudando (26 → 44 diabéticas detectadas).
5. **Simulador:** suba a glicose para 180 mg/dL. A probabilidade passa do limiar, e o gráfico mostra que a glicose é a maior contribuição.

## Perguntas prováveis e respostas

| Pergunta | Resposta curta |
|---|---|
| Por que não excluir as linhas com zero? | Isso eliminaria 49% da base. O qui-quadrado mostrou que a ausência não depende do desfecho (p > 0,16), o que é compatível com ausência ao acaso, situação em que a imputação é adequada. |
| Por que mediana e não média? | As variáveis são assimétricas (insulina tem assimetria de 2,17). A mediana não é puxada pelos valores extremos. |
| Por que imputar só no treino? | Para evitar vazamento: se a mediana usasse o teste, o modelo já teria "visto" um pouco do teste, e o desempenho ficaria inflado. Por isso a imputação está dentro do pipeline. |
| Por que manter os outliers? | São raros, clinicamente possíveis (17 gestações, insulina de 846) e aparecem justamente nas pacientes de maior risco. A padronização e as árvores limitam a influência deles. |
| A árvore teve 79% de acurácia no teste. Por que não escolhê-la? | Na validação cruzada ela teve a menor AUC (0,782) e a maior variação (±0,043). O teste tem só 154 pacientes, então cada paciente vale 0,65 ponto percentual. O critério foi fixado antes de olhar o teste. |
| A acurácia da logística (68,8%) não é baixa? | Com limiar de 0,5, sim, porque o modelo classifica como negativas muitas pacientes de risco intermediário. A AUC (0,81) mostra que ele ordena bem o risco. Com o limiar ajustado, a acurácia vai para 72,1% e a sensibilidade para 81,5%. |
| Como o limiar foi escolhido? | Pelo maior valor com sensibilidade de pelo menos 80% nas previsões fora da partição **do treino**. Só depois foi aplicado ao teste, onde a sensibilidade ficou em 81,5%. |
| O que significa OR = 3,34 para glicose? | A cada aumento de um desvio-padrão (cerca de 30 mg/dL), as chances de diabetes se multiplicam por 3,34, mantidas as demais variáveis constantes. |
| Por que a idade não foi significativa? | Na análise univariada ela é forte, mas está correlacionada com o número de gestações, que absorve parte do efeito no modelo múltiplo. A random forest dá mais peso à idade, o que sugere um efeito não linear. |
| Por que a insulina perdeu efeito? | Tem 48,7% de valores imputados e mede algo parecido com a glicose. Retirar insulina e espessura da pele muda a AUC em menos de 0,01. |
| O modelo serve para o Brasil? | Não diretamente. A amostra tem só mulheres Pima, com dados de 1988. Seria preciso revalidar com dados brasileiros, como os da atenção primária do SUS. Isso está nas limitações. |
| O que é ROC-AUC? | É a probabilidade de o modelo dar escore maior a uma paciente com diabetes do que a uma sem diabetes escolhidas ao acaso. 0,5 é o acaso, e 1 é a separação perfeita. |
| Por que penalização L2 (C = 0,1)? | Reduz o tamanho dos coeficientes e o sobreajuste. O C foi escolhido por validação cruzada entre 0,01, 0,1, 1 e 10. |
| Qual é o pseudo-R²? | 0,30 (McFadden). Valores entre 0,2 e 0,4 são considerados um bom ajuste para modelos logísticos. |
| Vocês usaram IA? | Sim, como apoio na estruturação do código e na revisão do texto, conforme declarado no artigo. As análises foram executadas e conferidas no notebook. |
