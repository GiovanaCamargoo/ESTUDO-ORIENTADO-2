r"""
Etapa 1 — Controle de qualidade: imagens corrompidas, duplicadas e inconsistentes.

Uso (no Windows, os caminhos padrão já apontam para a pasta do INbreast; basta):
    python 01_qc.py
ou, com outra pasta:
    python 01_qc.py --root "D:\...\INbreast Release 1.0" --out data_prep

Saídas (em --out):
    qc_report.csv   uma linha por imagem, com todas as verificações e a coluna 'include'
    qc_summary.txt  resumo para o relatório
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import common as C


def main(a):
    root = Path(a.root)
    a.xls = a.xls or str(root / "INbreast.xls")
    a.dicoms = a.dicoms or str(root / "AllDICOMs")
    a.xml = a.xml or str(root / "AllXML")
    a.pectoral = a.pectoral or str(root / "PectoralMuscle" / "Pectoral Muscle XML")
    for p in [a.xls, a.dicoms, a.xml]:
        if not Path(p).exists():
            raise SystemExit(f"Não encontrei: {p}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    xls = C.load_xls(a.xls)
    dcm = C.index_dicoms(a.dicoms)

    # ---- casamento planilha <-> arquivos
    df = xls.merge(dcm, on="file_id", how="outer", indicator=True)
    df["missing_dicom"] = df["_merge"].eq("left_only")
    df["missing_in_xls"] = df["_merge"].eq("right_only")
    df = df.drop(columns="_merge")
    df["xml_path"] = df["file_id"].map(lambda f: str(Path(a.xml) / f"{f}.xml"))
    df["has_xml"] = df["xml_path"].map(lambda p: Path(p).exists())
    df["pectoral_xml_path"] = df["file_id"].map(lambda f: C.find_pectoral_xml(a.pectoral, f))
    df["pectoral_xml_path"] = df["pectoral_xml_path"].map(lambda p: str(p) if p else "")
    df["mlo_without_pectoral_xml"] = df["view"].eq("MLO") & df["pectoral_xml_path"].eq("")

    recs = []
    for idx, r in df.iterrows():
        rec = {"_idx": idx, "corrupted": False, "error": "", "height": np.nan, "width": np.nan,
               "constant_image": False, "md5": "", "n_calc_rois": 0, "n_cluster_rois": 0,
               "n_other_rois": 0, "roi_out_of_bounds": False, "xml_error": ""}
        img = None
        if not r.missing_dicom:
            try:
                img, meta = C.read_dicom(r.dicom_path)
                rec.update(meta)
                rec["height"], rec["width"] = img.shape
                if img.ndim != 2 or min(img.shape) < 500 or not np.isfinite(img).all():
                    raise ValueError(f"formato inesperado {img.shape}")
                rec["constant_image"] = bool(img.std() < 1e-3)
                rec["md5"] = hashlib.md5(img.tobytes()).hexdigest()
                rec["_thumb"] = C.thumbnail(img)
            except Exception as e:                         # arquivo truncado, header inválido, etc.
                rec["corrupted"], rec["error"] = True, f"{type(e).__name__}: {e}"[:200]
                img = None
        if r.has_xml:
            try:
                rois = C.parse_xml(r.xml_path)
                kinds = [C.roi_kind(x["name"]) for x in rois]
                rec["n_calc_rois"] = kinds.count("calcification")
                rec["n_cluster_rois"] = kinds.count("cluster")
                rec["n_other_rois"] = kinds.count("other")
                rec["roi_names"] = ";".join(sorted({x["name"] for x in rois}))
                if img is not None:
                    pts = np.concatenate([x["points"] for x in rois if len(x["points"])] or [np.zeros((0, 2))])
                    h, w = img.shape
                    rec["roi_out_of_bounds"] = bool(len(pts) and ((pts < -1).any() or (pts[:, 0] > w) .any()
                                                                   or (pts[:, 1] > h).any()))
            except Exception as e:
                rec["xml_error"] = f"{type(e).__name__}: {e}"[:200]
        recs.append(rec)
        print(f"\r{len(recs)}/{len(df)}", end="", flush=True)
    print()
    q = pd.DataFrame(recs).set_index("_idx")
    thumbs = q.pop("_thumb") if "_thumb" in q else pd.Series(np.nan, index=q.index)
    df = df.join(q)

    # ---- duplicatas exatas (mesmos pixels) e quase-duplicatas (hash perceptual)
    has_md5 = df["md5"].astype(bool)
    df["duplicate_exact"] = has_md5 & df["md5"].duplicated(keep="first")
    df["near_duplicate_of"] = ""
    valid = [(i, t) for i, t in thumbs.items() if isinstance(t, np.ndarray)]
    for k, (i, ti) in enumerate(valid):
        for j, tj in valid[:k]:
            if float((ti * tj).mean()) >= a.corr_tol and df.at[i, "md5"] != df.at[j, "md5"]:
                df.at[i, "near_duplicate_of"] = df.at[j, "file_id"]
                break
    df["duplicate_file_id"] = df["file_id"].duplicated(keep="first")

    # ---- inconsistências entre planilha, nome do arquivo e XML
    has_calc_xml = (df["n_calc_rois"] + df["n_cluster_rois"]) > 0
    df["micros_xls_but_no_xml_calc"] = df["xls_micros"].fillna(False).astype(bool) & ~has_calc_xml
    df["xml_calc_but_not_in_xls"] = has_calc_xml & ~df["xls_micros"].fillna(False).astype(bool)
    df["laterality_mismatch"] = df["fn_laterality"].notna() & df["laterality"].notna() & \
        (df["fn_laterality"] != df["laterality"])
    df["view_mismatch"] = df["fn_view"].notna() & df["view"].notna() & (df["fn_view"] != df["view"])
    df["view_not_cc_mlo"] = ~df["view"].isin(["CC", "MLO"])
    valid_birads = {"1", "2", "3", "4a", "4b", "4c", "5", "6"}
    df["birads_invalid"] = ~df["birads"].isin(valid_birads)
    df["no_patient_id"] = df["patient_id"].isna()

    # ---- decisão de inclusão (críticos excluem; os demais ficam só como alerta para revisão)
    critical = ["missing_dicom", "missing_in_xls", "corrupted", "constant_image", "duplicate_exact",
                "duplicate_file_id", "view_not_cc_mlo", "birads_invalid", "no_patient_id",
                "roi_out_of_bounds", "laterality_mismatch"]
    if not a.keep_unannotated_micros:
        # imagem com micros na planilha mas sem calcificação no XML: os "negativos" dela podem conter
        # calcificação não anotada -> ruído de rótulo na tarefa de detecção. Excluída por padrão.
        critical.append("micros_xls_but_no_xml_calc")
    warnings = ["xml_calc_but_not_in_xls", "view_mismatch",
                "near_duplicate_of", "xml_error", "mlo_without_pectoral_xml"]
    for c in critical:
        df[c] = df[c].fillna(False).astype(bool)
    df["exclude_reasons"] = df[critical].apply(lambda s: ";".join(s.index[s]), axis=1)
    df["warnings"] = df.apply(lambda r: ";".join(w for w in warnings if bool(r[w]) and w not in critical), axis=1)
    df["include"] = df["exclude_reasons"].eq("")
    df["birads_class"] = df["birads"].map(C.birads_class)
    df["has_calc_annotation"] = has_calc_xml

    df.to_csv(out / "qc_report.csv", index=False)

    lines = [f"Imagens na planilha: {len(xls)} | DICOMs encontrados: {len(dcm)}",
             f"Incluídas: {df.include.sum()} | Excluídas: {(~df.include).sum()}", "",
             "Motivos de exclusão (uma imagem pode ter mais de um):"]
    for c in critical:
        n = int(df[c].sum())
        if n:
            lines.append(f"  {c}: {n}  -> {', '.join(df.loc[df[c], 'file_id'].astype(str).head(10))}")
    lines += ["", "Alertas (não excluem, revisar manualmente):"]
    for w in warnings:
        n = int(df[w].astype(bool).sum())
        if n:
            lines.append(f"  {w}: {n}  -> {', '.join(df.loc[df[w].astype(bool), 'file_id'].astype(str).head(10))}")
    inc = df[df.include]
    lines += ["", f"Pacientes (incluídas): {inc.patient_id.nunique()}",
              f"Com anotação de calcificação no XML: {int(inc.has_calc_annotation.sum())}",
              f"Sem anotação de calcificação: {int((~inc.has_calc_annotation.astype(bool)).sum())}"]
    (out / "qc_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=C.DEFAULT_ROOT, help="pasta 'INbreast Release 1.0'")
    p.add_argument("--xls", default=None, help="padrão: <root>/INbreast.xls")
    p.add_argument("--dicoms", default=None, help="padrão: <root>/AllDICOMs")
    p.add_argument("--xml", default=None, help="padrão: <root>/AllXML")
    p.add_argument("--pectoral", default=None, help="padrão: <root>/PectoralMuscle/Pectoral Muscle XML")
    p.add_argument("--out", default="data_prep")
    p.add_argument("--corr_tol", type=float, default=0.995,
                   help="correlação mínima entre miniaturas 128x128 p/ considerar quase-duplicata")
    p.add_argument("--keep_unannotated_micros", action="store_true",
                   help="mantém imagens com Micros=X na planilha mas sem calcificação anotada no XML")
    main(p.parse_args())
