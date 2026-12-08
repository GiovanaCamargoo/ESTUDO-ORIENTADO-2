"""
Etapa 2 — Divisão treino / validação / teste POR PACIENTE (antes de gerar patches).

Por que por paciente: cada paciente tem até 4 imagens (L/R x CC/MLO) e a mesma calcificação aparece
nas duas incidências. Se uma imagem do paciente cair no treino e outra no teste, a métrica fica
inflada (vazamento). Patches herdam o split da imagem de onde vieram.

O paciente vem do hash no nome do DICOM (a coluna 'Patient ID' da planilha está como 'removed').

Uso:
    python 02_split.py --qc data_prep/qc_report.csv --out data_prep --val 0.15 --test 0.15 --seed 42
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def strata(r):
    """Estrato por imagem: 0 = sem calcificação e sem nódulo, 1 = sem calcificação com nódulo,
    2 = calcificação sem nódulo, 3 = calcificação com nódulo. Equilibra positivos e também os nódulos
    (fonte de negativos difíceis) entre os splits."""
    return 2 * int(bool(r.has_calc_annotation)) + int(bool(r.xls_mass))


def main(a):
    df = pd.read_csv(a.qc, dtype={"file_id": str, "pectoral_xml_path": str}, keep_default_na=False,
                     na_values=[""])
    df = df[df.include].copy()
    df["stratum"] = df.apply(strata, axis=1)

    # folds pequenos (5% cada) e depois agrupa: ~70/15/15 respeitando paciente e estrato.
    # Estratos com poucas imagens são fundidos para o StratifiedGroupKFold funcionar.
    n_folds = 20
    for small, parent in [(1, 0), (3, 2)]:
        if (df["stratum"] == small).sum() < n_folds:
            df.loc[df["stratum"] == small, "stratum"] = parent
    n_folds = int(min(n_folds, df["stratum"].value_counts().min(), df["patient_id"].nunique()))
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=a.seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["stratum"], groups=df["patient_id"])):
        fold[idx] = k
    n_test, n_val = round(a.test * n_folds), round(a.val * n_folds)
    df["split"] = np.where(fold < n_test, "test", np.where(fold < n_test + n_val, "val", "train"))

    # garantia: nenhum paciente em mais de um split
    per_pat = df.groupby("patient_id")["split"].nunique()
    assert (per_pat == 1).all(), "vazamento: paciente em mais de um split"

    cols = ["file_id", "patient_id", "dicom_path", "xml_path", "pectoral_xml_path", "laterality", "view", "birads", "birads_class",
            "acr", "xls_micros", "xls_mass", "has_calc_annotation", "stratum", "split"]
    df[cols].to_csv(Path(a.out) / "splits.csv", index=False)

    print("Imagens por split:\n", df.split.value_counts().to_string())
    print("\nPacientes por split:\n", df.groupby("split").patient_id.nunique().to_string())
    print("\nEstrato x split (0=sem calc/sem nódulo, 1=sem calc/nódulo, 2=calc/sem nódulo, 3=calc/nódulo):\n",
          pd.crosstab(df.stratum, df.split, margins=True).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--qc", default="data_prep/qc_report.csv")
    p.add_argument("--out", default="data_prep")
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
