"""
Etapa 3 — Pré-processamento das mamografias e extração de patches.

Para cada imagem de splits.csv:
  máscara da mama -> mama orientada à esquerda -> recorte -> normalização por percentis -> CLAHE
  -> patches positivos (contêm microcalcificação anotada no XML) e negativos (tecido mamário sem calcificação).

Uso:
    python 03_patches.py --splits data_prep/splits.csv --out data_prep --neg_ratio 2 --seed 42
    python 03_patches.py ... --no_clahe --out data_prep_noclahe     # para a ablação com/sem CLAHE

Saídas:
    patches/<split>/<0|1>/<file_id>_<k>.png   (PNG 16 bits, PATCH_SIZE x PATCH_SIZE)
    patches_manifest.csv                      uma linha por patch (é o que o Dataset lê)
    norm_stats.json                           média/desvio dos patches de TREINO (para normalizar)
    previews/<file_id>.png                    imagem pré-processada reduzida com os patches desenhados
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import common as C

P = C.PATCH_SIZE
H = P // 2


def crop(img, cx, cy):
    """Recorta P x P centrado em (cx, cy). Sempre devolve P x P: o que cair fora da imagem vira zero."""
    h, w = img.shape[:2]
    out = np.zeros((P, P), dtype=img.dtype)
    x0, y0 = int(round(cx)) - H, int(round(cy)) - H
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + P, w), min(y0 + P, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def calc_points_in_box(pts, cx, cy, margin=0):
    if len(pts) == 0:
        return 0
    inside = (np.abs(pts[:, 0] - cx) < H + margin) & (np.abs(pts[:, 1] - cy) < H + margin)
    return int(inside.sum())


def positive_centers(calc_pts, clusters, mask, rng, min_dist, max_pos):
    """Centros que cobrem as calcificações sem patches quase idênticos (distância mínima entre centros)."""
    cands = list(calc_pts)
    for poly in clusters:                      # clusters sem calcificação individual: amostra dentro do polígono
        if len(poly) >= 3:
            x0, y0 = poly.min(0); x1, y1 = poly.max(0)
            for _ in range(20):
                q = (rng.uniform(x0, x1), rng.uniform(y0, y1))
                if cv2.pointPolygonTest(poly.reshape(-1, 1, 2), q, False) >= 0:
                    cands.append(np.array(q, dtype=np.float32))
    rng.shuffle(cands)
    chosen = []
    for c in cands:
        if all(np.hypot(*(c - s)) >= min_dist for s in chosen):
            chosen.append(c)
        if len(chosen) >= max_pos:
            break
    out = []
    for c in chosen:                           # jitter: calcificação não fica sempre no centro (evita viés)
        j = rng.uniform(-P / 4, P / 4, size=2)
        out.append(c + j)
    return out


def negative_centers(calc_pts, clusters, mask, rng, n, min_cov=0.8, tries=4000):
    ys, xs = np.where(mask)
    out = []
    boxes = [(p.min(0), p.max(0)) for p in clusters if len(p)]
    for _ in range(tries):
        if len(out) >= n or len(xs) == 0:
            break
        k = rng.integers(len(xs)); cx, cy = float(xs[k]), float(ys[k])
        if calc_points_in_box(calc_pts, cx, cy, margin=P // 8):
            continue
        if any((cx + H > lo[0]) and (cx - H < hi[0]) and (cy + H > lo[1]) and (cy - H < hi[1]) for lo, hi in boxes):
            continue
        if crop(mask.astype(np.uint8), cx, cy).mean() < min_cov:
            continue
        if any(abs(cx - a) < H and abs(cy - b) < H for a, b in out):   # negativos sem sobreposição grande
            continue
        out.append((cx, cy))
    return [np.array(c, dtype=np.float32) for c in out]


def main(a):
    out = Path(a.out); rng = np.random.default_rng(a.seed)
    df = pd.read_csv(a.splits, dtype={"file_id": str})
    (out / "previews").mkdir(parents=True, exist_ok=True)
    rows, prep_rows, bad_images = [], [], []

    for i, r in enumerate(df.itertuples()):
        img, _ = C.read_dicom(r.dicom_path)
        rois = C.parse_xml(r.xml_path) if Path(r.xml_path).exists() else []
        pec_path = r.pectoral_xml_path if isinstance(r.pectoral_xml_path, str) and r.pectoral_xml_path else None
        rois += C.pectoral_rois(pec_path)
        im, mask, rois, info = C.preprocess(img, rois, apply_clahe=not a.no_clahe)

        # músculo peitoral: sai da máscara (negativos só de tecido mamário); opcionalmente zerado na imagem
        pec = C.polygon_mask(mask.shape, [x for x in rois if C.roi_kind(x["name"]) == "pectoral"])
        info["pectoral_px"] = int(pec.sum())
        if pec.any():
            mask = mask & ~pec
            if a.zero_pectoral:
                im = im.copy(); im[pec] = 0

        calc = [x["points"].mean(0) for x in rois if C.roi_kind(x["name"]) == "calcification" and len(x["points"])]
        calc_pts = np.array(calc, dtype=np.float32).reshape(-1, 2)
        clusters = [x["points"] for x in rois if C.roi_kind(x["name"]) == "cluster" and len(x["points"]) >= 3]
        # calcificação fora da mama = anotação/registro suspeito (conferir no preview)
        ij = np.round(calc_pts).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < mask.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < mask.shape[0])
        info["n_calc"] = int(len(calc_pts))
        inside = np.zeros(len(calc_pts), bool)
        inside[ok] = mask[ij[ok, 1], ij[ok, 0]] | pec[ij[ok, 1], ij[ok, 0]]
        info["n_calc_outside_breast"] = int((~inside).sum())
        prep_rows.append({"file_id": r.file_id, **info})
        if info["n_calc_outside_breast"]:
            bad_images.append(r.file_id)
        # positivos só a partir de calcificações dentro da mama; TODAS continuam proibidas para negativos
        pos_pts = calc_pts[inside]
        h_im, w_im = im.shape
        clusters_in = [c for c in clusters
                       if ((c[:, 0] >= 0) & (c[:, 0] < w_im) & (c[:, 1] >= 0) & (c[:, 1] < h_im)).any()]

        pos = positive_centers(pos_pts, clusters_in, mask, rng, a.min_dist, a.max_pos) if (len(pos_pts) or clusters_in) else []
        n_neg = max(a.neg_ratio * len(pos), a.min_neg) if pos else a.neg_normal
        neg = negative_centers(calc_pts, clusters, mask, rng, n_neg)

        items = [(c, 1, "calc") for c in pos] + [(c, 0, "background") for c in neg]
        for k, (c, label, src) in enumerate(items):
            patch = crop(im, *c)
            n_in = calc_points_in_box(calc_pts, *c)
            if label == 1 and n_in == 0 and not clusters:
                continue                                  # segurança: positivo tem de conter calcificação
            rel = Path("patches") / r.split / str(label) / f"{r.file_id}_{k:03d}.png"
            (out / rel.parent).mkdir(parents=True, exist_ok=True)
            if patch.shape != (P, P) or not cv2.imwrite(str(out / rel), patch):
                raise RuntimeError(f"falha ao salvar {out / rel} (shape {patch.shape})")
            rows.append({"patch_path": str(rel), "file_id": r.file_id, "patient_id": r.patient_id,
                         "split": r.split, "label": label, "source": src,
                         "birads": r.birads, "birads_class": r.birads_class,
                         "cx": round(float(c[0]), 1), "cy": round(float(c[1]), 1),
                         "n_calc_in_patch": n_in,
                         "mask_coverage": round(float(crop(mask.astype(np.uint8), *c).mean()), 3)})

        if i < a.previews or info["n_calc_outside_breast"]:
            s = 1024 / max(im.shape)
            pv = cv2.resize((im >> 8).astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            pv = cv2.cvtColor(pv, cv2.COLOR_GRAY2BGR)
            for p in calc_pts:
                cv2.circle(pv, (int(p[0] * s), int(p[1] * s)), 2, (0, 0, 255), -1)
            for c, label, _ in items:
                col = (0, 255, 0) if label else (255, 128, 0)
                x0, y0 = int((c[0] - H) * s), int((c[1] - H) * s)
                cv2.rectangle(pv, (x0, y0), (x0 + int(P * s), y0 + int(P * s)), col, 1)
            cv2.imwrite(str(out / "previews" / f"{r.file_id}.png"), pv)
        print(f"\r{i + 1}/{len(df)}  patches={len(rows)}", end="", flush=True)
    print()

    man = pd.DataFrame(rows)
    man.to_csv(out / "patches_manifest.csv", index=False)
    pd.DataFrame(prep_rows).to_csv(out / "preprocess_info.csv", index=False)

    # média/desvio só do treino (usar estes valores em val/test evita vazamento)
    tr = man[man.split == "train"].sample(min(2000, (man.split == "train").sum()), random_state=a.seed)
    vals = np.concatenate([cv2.imread(str(out / p), cv2.IMREAD_UNCHANGED).ravel() / 65535.0
                           for p in tr.patch_path]) if len(tr) else np.array([0.0])
    stats = {"mean": float(vals.mean()), "std": float(vals.std()), "patch_size": P,
             "clahe": not a.no_clahe, "clahe_clip": C.CLAHE_CLIP, "clahe_tiles": list(C.CLAHE_TILES)}
    (out / "norm_stats.json").write_text(json.dumps(stats, indent=2))

    print("\nPatches por split e rótulo (1 = microcalcificação):")
    print(pd.crosstab(man.split, man.label, margins=True).to_string())
    print("\nnorm_stats:", stats)
    if bad_images:
        print(f"\nATENÇÃO: {len(bad_images)} imagem(ns) com calcificação anotada fora da mama/da imagem "
              f"(não viraram positivos; conferir em previews/): {', '.join(bad_images[:20])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--splits", default="data_prep/splits.csv")
    p.add_argument("--out", default="data_prep")
    p.add_argument("--neg_ratio", type=int, default=2, help="negativos por positivo nas imagens com calcificação")
    p.add_argument("--min_neg", type=int, default=5, help="mínimo de negativos por imagem com calcificação")
    p.add_argument("--neg_normal", type=int, default=10, help="negativos por imagem sem calcificação")
    p.add_argument("--max_pos", type=int, default=40, help="máximo de patches positivos por imagem")
    p.add_argument("--min_dist", type=float, default=P / 2, help="distância mínima (px) entre centros positivos")
    p.add_argument("--previews", type=int, default=30, help="quantas imagens salvar em previews/")
    p.add_argument("--no_clahe", action="store_true")
    p.add_argument("--zero_pectoral", action="store_true", help="zera o músculo peitoral na imagem (padrão: só exclui dos negativos)")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
