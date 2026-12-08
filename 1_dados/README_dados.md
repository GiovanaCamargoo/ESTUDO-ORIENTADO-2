# Preparação dos dados — INbreast (patches de microcalcificação)

Rodar de dentro da pasta `inbreast_prep` (no Prompt/Anaconda Prompt):

```bash
pip install -r requirements.txt
python 01_qc.py                       # usa a pasta padrão; outra pasta: --root "D:\...\INbreast Release 1.0"
python 02_split.py   --qc data_prep/qc_report.csv --out data_prep --seed 42
python 03_patches.py --splits data_prep/splits.csv --out data_prep --seed 42
# ablação para o relatório: mesmo split, sem CLAHE
python 03_patches.py --splits data_prep/splits.csv --out data_prep_noclahe --no_clahe --seed 42
```


## O que cada etapa faz

### 1. Controle de qualidade (`01_qc.py`)
| Verificação | Critério | Ação |
|---|---|---|
| Corrompida | `pydicom` não lê / pixel_array falha / formato inesperado / valores não finitos | exclui |
| Imagem constante | desvio-padrão ≈ 0 | exclui |
| Duplicata exata | MD5 dos pixels repetido | exclui (mantém a 1ª) |
| Quase-duplicata | correlação ≥ 0,995 entre miniaturas 128×128 | alerta (revisar) |
| Sem DICOM / sem linha na planilha | casamento por `File Name` | exclui |
| Lateralidade diferente entre planilha e nome do arquivo | — | exclui |
| Incidência fora de CC/MLO | ex.: a imagem `FB` da planilha | exclui |
| BI-RADS inválido | fora de 1–6/4a–4c | exclui |
| ROI fora da imagem | coordenada do XML além das dimensões do DICOM | exclui |
| `Micros = X` mas sem calcificação no XML | os negativos dessa imagem podem ter calcificação não anotada | exclui (`--keep_unannotated_micros` mantém) |
| Calcificação no XML mas sem `Micros = X` | a anotação do XML é a referência | alerta |
| MLO sem XML de músculo peitoral | — | alerta |

Saídas: `qc_report.csv` (todas as flags por imagem) e `qc_summary.txt` (números para o relatório).

### 2. Divisão por paciente (`02_split.py`)
- 70/15/15 com `StratifiedGroupKFold`: **o grupo é o paciente** (hash no nome do DICOM, já que a coluna
  `Patient ID` da planilha está como `removed`). Cada paciente tem até 4 imagens e a mesma calcificação aparece
  em CC e MLO; separar por imagem ou por patch vaza informação e infla as métricas.
- Estratificado por presença de calcificação × presença de nódulo (nódulos geram negativos difíceis e devem
  aparecer em todos os splits).
- A divisão é feita **antes** de gerar patches; cada patch herda o split da imagem.

### 3. Pré-processamento e patches (`03_patches.py`)
1. **Máscara da mama**: Otsu + maior componente conexo + fechamento morfológico; o fundo é zerado
   (remove marcadores e rótulos fora da mama). O **músculo peitoral** (XML da pasta PectoralMuscle) é retirado
   da máscara, então nenhum negativo sai do músculo; `--zero_pectoral` também o zera na imagem.
2. **Orientação**: todas as mamas viradas para a esquerda (as coordenadas do XML são espelhadas junto).
3. **Recorte** no retângulo da mama.
4. **Normalização** por percentis 0,5–99,5 dentro da mama → 16 bits.
5. **CLAHE** (clipLimit = 2,0; grade 8×8) na imagem recortada **inteira**, não em cada patch, para que todos
   os patches tenham o mesmo realce. É determinístico e aplicado igual em treino/val/teste (não é augmentation).
   É calculado em 256 níveis: no modo 16 bits do OpenCV o histograma tem 65 536 bins e o clipLimit quase não
   age (numa mamografia real do INbreast só clareava a imagem). Numa calcificação de teste, o contraste
   calcificação/vizinhança caiu com o CLAHE (o tecido em volta também é realçado) — por isso vale a ablação.
6. **Sem redimensionar a mamografia**: pixel ≈ 70 µm, uma microcalcificação tem ≈ 1–14 px.
7. **Patches 256×256** (o Dataset recorta 224: aleatório no treino, central em val/teste):
   - positivos (`label=1`): centrados nas calcificações do XML, com deslocamento aleatório de até ±64 px
     (para a calcificação não ficar sempre no centro) e distância mínima entre centros (evita patches quase iguais);
   - negativos (`label=0`): tecido mamário (≥ 80 % dentro da máscara) sem nenhuma calcificação anotada,
     tanto de imagens com calcificação (2 por positivo) quanto de imagens sem (10 por imagem).
8. `norm_stats.json`: média/desvio calculados **só no treino**.

Saídas: `patches/<split>/<label>/*.png` (PNG 16 bits), `patches_manifest.csv`, `preprocess_info.csv`,
`preprocess_info.csv` (flip, recorte, pixels de peitoral, nº de calcificações fora da mama),
`previews/` (imagens reduzidas com calcificações em vermelho, positivos em verde e negativos em azul — conferir
algumas antes de treinar).

## Tarefa
Detecção em nível de patch: **o patch contém microcalcificação?** O BI-RADS não é usado como rótulo porque
avalia a mama inteira (nódulo + calcificação + distorção etc.); não dá para atribuir o grau de suspeita só à
calcificação. As colunas de BI-RADS continuam no manifest apenas como metadado (ex.: para analisar erros).
