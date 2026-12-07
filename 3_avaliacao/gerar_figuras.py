"""Gera, a partir dos CSVs (sem precisar de GPU/TensorFlow):
 - figuras/matrizes_confusao.png : matrizes de confusão (limiar 0,5 e limiar de Youden da validação)
 - figuras/curvas_treinamento.png: loss e acurácia de treino/validação dos 4 experimentos
Uso: python gerar_figuras.py   (rodar dentro da pasta 3_avaliacao)
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

NOMES = {"Baseline": "baseline", "Data Augmentation": "augmentation",
         "Class Weight": "class_weight", "Augmentation + Class Weight": "augmentation_class_weight"}

# ---- matrizes de confusão
d = pd.read_csv("resultados/metricas_teste_completas.csv")
for rot, arq in [("limiar 0,50", "matrizes_confusao.png"), ("Youden (val)", "matrizes_confusao_youden.png")]:
    fig, ax = plt.subplots(2, 2, figsize=(10, 8.5))
    for a, (nome, _) in zip(ax.ravel(), NOMES.items()):
        r = d[(d.Experimento == nome) & (d["Ponto de operação"] == rot)].iloc[0]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]]).astype(int)
        pct = cm / cm.sum(1, keepdims=True) * 100
        a.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cm[i,j]}\n({pct[i,j]:.1f}%)", ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
        a.set_xticks([0, 1]); a.set_xticklabels(["Predito 0", "Predito 1"])
        a.set_yticks([0, 1]); a.set_yticklabels(["Real 0", "Real 1"])
        a.set_title(f"{nome}\n(limiar {r.limiar:.2f}; sens {r.sensibilidade:.2f}, espec {r.especificidade:.2f})", fontsize=10)
    plt.suptitle(f"Matrizes de confusão no teste — {rot}", fontsize=13)
    plt.tight_layout(); plt.savefig("figuras/" + arq, dpi=150); plt.close()

# ---- curvas de treinamento
fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for a, (nome, pasta) in zip(ax.ravel(), NOMES.items()):
    h = pd.read_csv(f"../2_treinamento/resultados_treino/{pasta}/training_log.csv"); ep = h.epoch + 1
    a.plot(ep, h.loss, "-o", ms=3, label="loss treino"); a.plot(ep, h.val_loss, "--o", ms=3, label="loss validação")
    b = a.twinx(); b.plot(ep, h.accuracy, "-s", ms=3, color="tab:green", label="acurácia treino")
    b.plot(ep, h.val_accuracy, "--s", ms=3, color="tab:red", label="acurácia validação")
    a.set_title(nome); a.set_ylabel("loss"); b.set_ylabel("acurácia"); a.grid(alpha=.3)
    l1, n1 = a.get_legend_handles_labels(); l2, n2 = b.get_legend_handles_labels()
    a.legend(l1 + l2, n1 + n2, fontsize=7, loc="center right")
for a in ax[1]: a.set_xlabel("época")
plt.suptitle("Curvas de treinamento (loss e acurácia)", fontsize=13)
plt.tight_layout(); plt.savefig("figuras/curvas_treinamento.png", dpi=150)
print("figuras geradas")
