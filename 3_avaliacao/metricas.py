"""Funções de métrica (somente numpy/sklearn, sem TensorFlow).

Convenção do projeto: classe 1 = patch COM microcalcificação (positivo);
classe 0 = patch SEM microcalcificação (negativo).
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def matriz_confusao(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return tn, fp, fn, tp


def _div(a, b):
    return float(a) / b if b else float("nan")


def metricas_binarias(y_true, y_score, limiar=0.5):
    """Todas as métricas pedidas na atividade, para um limiar de decisão."""
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    y_pred = (y_score >= limiar).astype(int)
    tn, fp, fn, tp = matriz_confusao(y_true, y_pred)
    sens = _div(tp, tp + fn)            # recall / sensibilidade
    espec = _div(tn, tn + fp)
    prec = _div(tp, tp + fp)            # VPP
    vpn = _div(tn, tn + fn)
    f1 = _div(2 * prec * sens, prec + sens) if (prec + sens) else float("nan")
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _div(tp * tn - fp * fn, den) if den else float("nan")
    auc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else float("nan")
    ap = average_precision_score(y_true, y_score) if len(np.unique(y_true)) == 2 else float("nan")
    return dict(limiar=limiar, acuracia=_div(tp + tn, tp + tn + fp + fn), precisao=prec,
                sensibilidade=sens, especificidade=espec, vpn=vpn, f1=f1,
                acuracia_balanceada=(sens + espec) / 2, mcc=mcc, auc=auc,
                auc_pr=ap, TN=tn, FP=fp, FN=fn, TP=tp)


def limiar_youden(y_true, y_score):
    """Limiar que maximiza sensibilidade + especificidade - 1 (escolher na VALIDAÇÃO)."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    return float(thr[np.argmax(tpr - fpr)])


def limiar_sens_minima(y_true, y_score, sens_min=0.85):
    """Maior limiar que ainda garante sensibilidade >= sens_min (escolher na VALIDAÇÃO)."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    ok = np.where(tpr >= sens_min)[0]
    return float(thr[ok[0]]) if len(ok) else float(thr[-1])


def bootstrap_por_paciente(y_true, y_score, pacientes, limiar=0.5, B=1000, seed=42,
                           chaves=("auc", "sensibilidade", "especificidade", "f1", "acuracia")):
    """IC 95% reamostrando PACIENTES (não patches).

    Patches da mesma paciente são muito parecidos entre si; reamostrar patch a patch
    daria um intervalo falsamente estreito. Aqui cada sorteio leva a paciente inteira.
    """
    y_true = np.asarray(y_true); y_score = np.asarray(y_score); pacientes = np.asarray(pacientes)
    rng = np.random.default_rng(seed)
    ids = np.unique(pacientes)
    idx_por_pac = {p: np.where(pacientes == p)[0] for p in ids}
    vals = {k: [] for k in chaves}
    for _ in range(B):
        sorteio = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([idx_por_pac[p] for p in sorteio])
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = metricas_binarias(y_true[idx], y_score[idx], limiar)
        for k in chaves:
            vals[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in vals.items()}
