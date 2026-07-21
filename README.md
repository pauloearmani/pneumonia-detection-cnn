# Detecção Automática de Pneumonia em Radiografias de Tórax

Projeto da disciplina **Reconhecimento de Padrões** — Universidade Federal de Ouro Preto (UFOP), 2026/1.

Sistema de auxílio ao diagnóstico que classifica radiografias de tórax em **Normal** vs **Pneumonia**, utilizando aprendizado por transferência com **InceptionV3** pré-treinada no ImageNet, replicando a metodologia proposta por Kermany et al. (2018).

## Autores

- **Paulo Eduardo Armani**
- **Fabio Tavares**

Departamento de Computação — UFOP

## Resultados

Avaliação em conjunto de teste de 624 imagens da base *Chest X-Ray Images* (Kermany et al., 2018).

| Métrica | Valor |
|---|---|
| Acurácia | 87,82 % |
| Precisão (pneumonia) | 85,68 % |
| **Sensibilidade / Recall** | **96,67 %** |
| Especificidade | 73,08 % |
| F1-score | 90,84 % |
| AUC-ROC | 0,962 |

**Matriz de confusão** (Normal / Pneumonia):

|  | Previsto Normal | Previsto Pneumonia |
|---|---|---|
| **Real Normal** | 171 (VN) | 63 (FP) |
| **Real Pneumonia** | 13 (FN) | 377 (VP) |

Apenas 13 pneumonias em 390 casos passaram batido (falsos negativos) — comportamento adequado ao contexto médico.

## Estrutura do repositório

```
├── code/                                            Notebook Colab (TensorFlow / Keras)
│   └── Projeto2_Pneumonia_InceptionV3.ipynb
├── artigos/                                         Entregáveis (formato IEEE)
│   ├── Projeto1_Pneumonia_RaioX.docx                Entregável 1 — revisão + base de dados
│   └── Projeto2_Pneumonia_RaioX_Entregavel2.docx    Entregável 2 — metodologia + resultados
├── apresentacoes/                                   Slides e materiais de apoio
│   ├── Projeto1_Seminario_Pneumonia.pptx            Seminário 1 (S1)
│   ├── Projeto2_Seminario2.pptx                     Seminário 2 (S2)
│   ├── Projeto1_Guia_Apresentacao.docx              Roteiro e perguntas prováveis do S1
│   └── Teleprompter-S2-Pneumonia.html               Teleprompter interativo do S2
└── resultados/                                      Figuras e métricas geradas pelo notebook
    ├── figuras/
    │   ├── curvas_treino.png
    │   ├── matriz_confusao.png
    │   ├── curva_roc.png
    │   ├── gradcam.png
    │   ├── exemplos_classes.png
    │   └── distribuicao_classes.png
    └── metricas_finais.csv
```

## Como reproduzir

1. Abrir `code/Projeto2_Pneumonia_InceptionV3.ipynb` no [Google Colab](https://colab.research.google.com)
2. Ativar GPU: `Runtime` → `Change runtime type` → **T4 GPU**
3. Criar API token no [Kaggle](https://www.kaggle.com) em *Settings* → *Create New Token*
4. Aceitar as regras do dataset em <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>
5. `Runtime` → `Run all`

Tempo aproximado de treinamento: **~30 min** em GPU T4.

## Metodologia

- **Arquitetura**: InceptionV3 pré-treinada no ImageNet + cabeçote de classificação
  `GlobalAveragePooling2D → Dropout(0.3) → Dense(1, sigmoid)`
- **Base de dados**: *Chest X-Ray Images (Pneumonia)* — 5.856 imagens pediátricas (1–5 anos)
  - Treino: 5.232 · Validação: 16 · Teste: 624
  - Classes: Normal (1.583) · Pneumonia (4.273)
- **Estratégia de treinamento em duas fases**:
  - **Fase 1** — *Feature extraction* com base congelada (LR = 1 × 10⁻⁴)
  - **Fase 2** — *Fine-tuning* das últimas 50 camadas (LR = 1 × 10⁻⁵)
- **Otimizador**: Adam · **Loss**: binary_crossentropy · **Batch size**: 32
- **Aumento de dados**: rotação ±15°, zoom até 10 %, deslocamentos, flip horizontal
- **Balanceamento**: `class_weight` balanceado via scikit-learn
- **Callbacks**: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- **Explicabilidade**: Grad-CAM sobre a camada convolucional `mixed10`

## Referências principais

1. D. S. Kermany et al. (2018). "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning." *Cell*, 172(5), 1122–1131.
2. P. Rajpurkar et al. (2017). "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning." arXiv:1711.05225.
3. R. R. Selvaraju et al. (2017). "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." *Proc. IEEE ICCV*, 618–626.

A lista completa de referências está no artigo do Entregável 2 (`artigos/Projeto2_Pneumonia_RaioX_Entregavel2.docx`).

## Notas

- O modelo treinado (`inceptionv3_pneumonia_final.keras`, ~145 MB) **não está versionado** no repositório por exceder o limite do GitHub. Pode ser regenerado executando o notebook.
- Este é um trabalho didático — **não deve ser utilizado para diagnóstico clínico real** sem validação externa, aprovação regulatória e supervisão médica.

## Licença

Trabalho acadêmico produzido no âmbito da disciplina de Reconhecimento de Padrões — UFOP. Uso educacional livre.
