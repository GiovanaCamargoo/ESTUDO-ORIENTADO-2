# -*- coding: utf-8 -*-
"""
Avaliação, métricas e Grad-CAM dos 4 experimentos (Baseline, Data Augmentation,
Class Weight, Augmentation + Class Weight).

Pode ser executado no Google Colab (GPU) ou localmente; os caminhos estão na seção CONFIG.
Estrutura esperada:

  DATA_DIR/ train|val|test / 0|1 / *.png        (patches 256x256, 16 bits, já com CLAHE)
  EXP_DIR/  baseline|augmentation|class_weight|augmentation_class_weight / best_model.keras
  MANIFEST  patches_manifest.csv                  (para mapear patch -> paciente)

Saídas (em OUT_DIR): predições por patch, tabela de métricas (com IC 95% por paciente),
curvas ROC e Precisão-Recall, análise de limiar e figuras de Grad-CAM.

Nota: o pré-processamento abaixo é idêntico ao usado no treino
(image_dataset_from_directory -> preprocess_input da ResNet50, sem dividir por 65535).
"""
import os, json, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_curve, precision_recall_curve
from tensorflow.keras.applications.resnet50 import preprocess_input

from metricas import (metricas_binarias, limiar_youden, limiar_sens_minima,
                      bootstrap_por_paciente, matriz_confusao)

# ----------------------------------------------------------------------------- CONFIG
DATA_DIR = "patches"                                  # contém train/, val/ e test/
EXP_DIR = "experimentos"                              # contém as 4 subpastas com best_model.keras
MANIFEST = "../1_dados/patches_manifest.csv"
OUT_DIR = "resultados"

IMG_SIZE = (256, 256)
BATCH = 32
SEED = 42
N_BOOT = 1000                      # reamostragens do bootstrap por paciente
SENS_MIN = 0.85                    # ponto de operação "triagem": sensibilidade mínima na validação
N_GRADCAM = 4                      # exemplos por categoria (TP, TN, FP, FN)

EXPERIMENTOS = {                   # nome para tabelas -> subpasta
    "Baseline": "baseline",
    "Data Augmentation": "augmentation",
    "Class Weight": "class_weight",
    "Augmentation + Class Weight": "augmentation_class_weight",
}
# -----------------------------------------------------------------------------

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "gradcam"), exist_ok=True)


def carregar_split(nome):
    ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, nome), labels="inferred", label_mode="int",
        class_names=["0", "1"], image_size=IMG_SIZE, batch_size=BATCH, shuffle=False)
    caminhos = list(ds.file_paths)                      # mesma ordem das predições
    y = np.concatenate([l.numpy() for _, l in ds])
    return ds, caminhos, y


def mapa_paciente():
    """nome do arquivo (ex.: 20586908_000.png) -> id da paciente."""
    m = pd.read_csv(MANIFEST)
    m["arquivo"] = m["patch_path"].str.replace("\\", "/", regex=False).str.split("/").str[-1]
    assert m["arquivo"].is_unique, "nomes de patch repetidos no manifest"
    return dict(zip(m["arquivo"], m["patient_id"])), m


def prever(modelo, ds):
    ds_pp = ds.map(lambda x, y: (preprocess_input(tf.cast(x, tf.float32)), y),
                   num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    return modelo.predict(ds_pp, verbose=0)[:, 1]       # prob. da classe 1 (microcalcificação)


# ------------------------------------------------------------------------- Grad-CAM
def construir_gradcam(modelo):
    """Grad-CAM para o modelo ResNet50 aninhado (backbone + cabeça densa)."""
    backbone = next(l for l in modelo.layers
                    if isinstance(l, tf.keras.Model) and "resnet" in l.name.lower())
    ultima_conv = backbone.get_layer("conv5_block3_out")
    feat = tf.keras.Model(backbone.inputs, [ultima_conv.output, backbone.output])
    cabeca = [modelo.get_layer(n) for n in
              ["global_average_pool", "dropout_1", "dense_128", "dropout_2", "class_probabilities"]]

    def cam(x_pp, classe=1):
        with tf.GradientTape() as tape:
            conv, h = feat(x_pp, training=False)
            for camada in cabeca:
                h = camada(h, training=False)
            score = h[:, classe]
        grads = tape.gradient(score, conv)
        pesos = tf.reduce_mean(grads, axis=(1, 2))
        mapa = tf.nn.relu(tf.reduce_sum(conv * pesos[:, None, None, :], axis=-1))
        mapa = mapa / (tf.reduce_max(mapa, axis=(1, 2), keepdims=True) + 1e-8)
        mapa = tf.image.resize(mapa[..., None], IMG_SIZE)[..., 0]
        return mapa.numpy()
    return cam


def figura_gradcam(modelo, nome, imgs_uint8, y, p, limiar, caminhos):
    cam = construir_gradcam(modelo)
    pred = (p >= limiar).astype(int)
    cats = {"TP (acertou: tem calcificação)": (y == 1) & (pred == 1),
            "TN (acertou: sem calcificação)": (y == 0) & (pred == 0),
            "FP (alarme falso)": (y == 0) & (pred == 1),
            "FN (calcificação perdida)": (y == 1) & (pred == 0)}
    fig, eixos = plt.subplots(len(cats), N_GRADCAM * 2, figsize=(2.2 * N_GRADCAM * 2, 2.4 * len(cats)))
    for i, (titulo, mask) in enumerate(cats.items()):
        idx = np.where(mask)[0]
        # TP/TN: mais confiantes; FP/FN: erros mais confiantes (os mais informativos)
        ordem = np.argsort(-np.abs(p[idx] - limiar))[:N_GRADCAM]
        idx = idx[ordem]
        for j in range(N_GRADCAM):
            a_img, a_cam = eixos[i, 2 * j], eixos[i, 2 * j + 1]
            a_img.axis("off"); a_cam.axis("off")
            if j >= len(idx):
                continue
            k = idx[j]
            x = imgs_uint8[k][None].astype("float32")
            mapa = cam(preprocess_input(x.copy()))[0]
            a_img.imshow(imgs_uint8[k].astype("uint8"), cmap="gray")
            a_cam.imshow(imgs_uint8[k].astype("uint8"), cmap="gray")
            a_cam.imshow(mapa, cmap="jet", alpha=0.45)
            a_img.set_title(f"p1={p[k]:.2f}", fontsize=8)
            a_cam.set_title(os.path.basename(caminhos[k])[:14], fontsize=7)
        eixos[i, 0].text(-0.1, 0.5, titulo, transform=eixos[i, 0].transAxes, rotation=90,
                         va="center", ha="right", fontsize=8)
    plt.suptitle(f"Grad-CAM (classe 1 = microcalcificação) — {nome}", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "gradcam", f"gradcam_{nome.replace(' ', '_').replace('+', 'mais')}.png"), dpi=150)
    plt.close()


# ------------------------------------------------------------------------------ MAIN
def main():
    pac_map, manifest = mapa_paciente()
    ds_val, cam_val, y_val = carregar_split("val")
    ds_te, cam_te, y_te = carregar_split("test")
    pac_te = np.array([pac_map[os.path.basename(c)] for c in cam_te])
    print(f"val={len(y_val)} | teste={len(y_te)} patches de {len(set(pac_te))} pacientes")

    # imagens de teste em uint8 só para o Grad-CAM (≈330 MB)
    imgs_te = np.concatenate([x.numpy().astype("uint8") for x, _ in ds_te])

    linhas, curvas = [], {}
    for nome, sub in EXPERIMENTOS.items():
        caminho = os.path.join(EXP_DIR, sub, "best_model.keras")
        if not os.path.exists(caminho):
            print("!! não encontrado:", caminho); continue
        print("\n==", nome)
        modelo = tf.keras.models.load_model(caminho)
        p_val, p_te = prever(modelo, ds_val), prever(modelo, ds_te)

        pd.DataFrame({"arquivo": [os.path.basename(c) for c in cam_te], "paciente": pac_te,
                      "y_true": y_te, "prob_classe1": p_te}).to_csv(
            os.path.join(OUT_DIR, f"predicoes_teste_{sub}.csv"), index=False)

        # três pontos de operação; limiares sempre escolhidos na VALIDAÇÃO (nunca no teste)
        pontos = {"limiar 0,50": 0.5,
                  "Youden (val)": limiar_youden(y_val, p_val),
                  f"sens≥{SENS_MIN:.2f} (val)": limiar_sens_minima(y_val, p_val, SENS_MIN)}
        for rotulo, thr in pontos.items():
            m = metricas_binarias(y_te, p_te, thr)
            ic = bootstrap_por_paciente(y_te, p_te, pac_te, thr, B=N_BOOT, seed=SEED)
            linha = {"Experimento": nome, "Ponto de operação": rotulo, **m}
            for k, (lo, hi) in ic.items():
                linha[f"{k}_IC95"] = f"{lo:.3f}–{hi:.3f}"
            linhas.append(linha)
        curvas[nome] = (y_te, p_te)

        if np.any(y_te == 1):
            figura_gradcam(modelo, nome, imgs_te, y_te, p_te, 0.5, cam_te)
        del modelo; tf.keras.backend.clear_session()

    tab = pd.DataFrame(linhas)
    tab.round(4).to_csv(os.path.join(OUT_DIR, "metricas_teste_completas.csv"),
                        index=False, encoding="utf-8-sig")
    print(tab[tab["Ponto de operação"] == "limiar 0,50"][
        ["Experimento", "acuracia", "precisao", "sensibilidade", "especificidade", "f1", "auc"]].round(3))

    # ---- ROC e Precisão-Recall
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for nome, (y, p) in curvas.items():
        fpr, tpr, _ = roc_curve(y, p); ax[0].plot(fpr, tpr, label=f"{nome}")
        pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr, label=f"{nome}")
    ax[0].plot([0, 1], [0, 1], "--", color="gray"); ax[0].set_title("ROC (teste)")
    ax[0].set_xlabel("1 - especificidade"); ax[0].set_ylabel("sensibilidade")
    ax[1].axhline(np.mean(y_te), ls="--", color="gray"); ax[1].set_title("Precisão × Recall (teste)")
    ax[1].set_xlabel("recall (sensibilidade)"); ax[1].set_ylabel("precisão")
    for a in ax: a.grid(alpha=.3); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "roc_e_precisao_recall.png"), dpi=150)

    json.dump({"n_teste": int(len(y_te)), "n_pacientes_teste": int(len(set(pac_te))),
               "proporcao_classe1_teste": float(np.mean(y_te))},
              open(os.path.join(OUT_DIR, "resumo_teste.json"), "w"), indent=2)
    print("\nPronto. Saídas em:", OUT_DIR)


if __name__ == "__main__":
    main()
