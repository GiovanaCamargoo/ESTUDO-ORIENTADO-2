# Dados

- `patches_manifest.csv`: uma linha por patch (8.937 no total). Colunas: `patch_path`, `file_id` (imagem de origem), `patient_id`, `split` (train/val/test), `label` (1 = contém microcalcificação, 0 = não contém), `source` (calc ou background), `birads` e `birads_class` da imagem de origem, `cx` e `cy` (centro do patch), `n_calc_in_patch` e `mask_coverage` (fração do patch coberta pela mama).
- `norm_stats.json`: parâmetros do pré-processamento (patch 256, CLAHE com clip 2,0 e blocos 8×8) e estatísticas de intensidade (média 0,502; desvio 0,220). O treinamento usa a normalização padrão da ResNet50 (`preprocess_input`), não estas estatísticas.
- Os **patches em PNG (16 bits)** não estão no repositório por tamanho. Estrutura esperada: `patches/{train,val,test}/{0,1}/*.png` (5.868 / 1.407 / 1.662 patches). Base original: INbreast (Moreira et al., 2012).

| Conjunto | Pacientes | Imagens | Patches | Classe 0 | Classe 1 |
|---|---|---|---|---|---|
| Treino | 81 | 284 | 5.868 | 4.128 | 1.740 |
| Validação | 13 | 62 | 1.407 | 993 | 414 |
| Teste | 14 | 60 | 1.662 | 1.040 | 622 |

A divisão é por paciente: nenhuma paciente aparece em mais de um conjunto.
