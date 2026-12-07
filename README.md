# Detecção de microcalcificações em mamografias (INbreast) com ResNet50

Classificação binária de patches 256 × 256 (PNG de 16 bits, com CLAHE): **1 = contém microcalcificação, 0 = não contém**.
ResNet50 pré-treinada na ImageNet (transfer learning, backbone congelado), quatro experimentos (Baseline, Data Augmentation, Class Weight e Augmentation + Class Weight) e avaliação com intervalos de confiança por paciente e Grad-CAM. O relatório completo está em `relatorio/`.

## Resultados no teste (limiar 0,5; 14 pacientes, 1.662 patches)

| Experimento | Acurácia | Precisão | Sensibilidade | Especificidade | F1 | AUC |
|---|---|---|---|---|---|---|
| Baseline | 0,860 | 0,953 | 0,659 | 0,981 | 0,779 | 0,908 |
| Data Augmentation | 0,863 | 0,894 | 0,720 | 0,949 | 0,798 | 0,908 |
| Class Weight | 0,841 | 0,797 | 0,772 | 0,883 | 0,784 | 0,901 |
| Augmentation + Class Weight | 0,815 | 0,723 | 0,820 | 0,812 | 0,769 | 0,897 |

Os intervalos de confiança de 95% (reamostrando pacientes) se sobrepõem entre os quatro experimentos; ver `3_avaliacao/resultados/metricas_teste_completas.csv` e o relatório.

## Estrutura

```
1_dados/        manifest dos patches, parâmetros de pré-processamento e descrição dos dados
2_treinamento/  pipeline de treino (notebook e .py) e logs de treino de cada experimento
                exploratorio/  versão inicial do pipeline (teste do ambiente, não gera resultados)
3_avaliacao/    métricas, intervalos de confiança, curvas, matrizes de confusão, Grad-CAM, tabelas e figuras
relatorio/      relatório resumido (PDF)
```

## Como reproduzir

1. `pip install -r requirements.txt` (Python 3.10+; os experimentos foram rodados em GPU no Google Colab).
2. Colocar os patches em `patches/{train,val,test}/{0,1}/` (ver `1_dados/README_dados.md`).
3. Treino: executar `2_treinamento/pipeline_data_augmentation.ipynb`. Cada experimento salva `best_model.keras` e `training_log.csv`.
4. Avaliação: ajustar `DATA_DIR`, `EXP_DIR` e `MANIFEST` no início de `3_avaliacao/avaliar_modelos.py` e rodar `python avaliar_modelos.py`. Gera predições, métricas com IC 95% por paciente, ROC e Precisão × Recall e Grad-CAM.
5. Figuras de matrizes de confusão e curvas de treino (sem GPU): `cd 3_avaliacao && python gerar_figuras.py`.

Os modelos `.keras` (~98 MB cada) não estão no repositório.

## Observações metodológicas

- Divisão por paciente, sem vazamento entre treino, validação e teste (verificado no manifest).
- Épocas escolhidas pela perda de validação; limiares alternativos (Youden e sensibilidade mínima) escolhidos na validação, nunca no teste.
- Treino com pré-processamento padrão da ResNet50 (`preprocess_input`); ao ler PNG de 16 bits, o Keras converte para 8 bits.
- `2_treinamento/exploratorio/primeiro_teste_resnet50.py` é uma versão inicial de 1 época para validar o ambiente; o pipeline dos resultados é o notebook.
