import numpy as np
from sklearn.metrics import roc_auc_score


def macro_f1_score(y_true, y_pred):
    true_values = np.asarray(y_true)
    pred_values = np.asarray(y_pred)
    labels = sorted(set(true_values.tolist()) | set(pred_values.tolist()))
    if not labels:
        return 0.0
    scores = []
    for label in labels:
        true_mask = true_values == label
        pred_mask = pred_values == label
        true_positive = int((true_mask & pred_mask).sum())
        false_positive = int((~true_mask & pred_mask).sum())
        false_negative = int((true_mask & ~pred_mask).sum())
        precision_den = true_positive + false_positive
        recall_den = true_positive + false_negative
        precision = true_positive / precision_den if precision_den else 0.0
        recall = true_positive / recall_den if recall_den else 0.0
        scores.append(2.0 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores))


def compute_score(action_true, action_pred, point_true, point_pred,
                  winner_true, winner_prob):
    """Compute competition-aligned metrics.

    Args:
        action_true: array of true action labels
        action_pred: array of predicted action labels
        point_true: array of true point labels
        point_pred: array of predicted point labels
        winner_true: array of true winner labels (0/1)
        winner_prob: array of predicted winner probabilities

    Returns:
        dict with action_f1, point_f1, winner_auc, overall_score
    """
    action_f1 = macro_f1_score(action_true, action_pred)
    point_f1 = macro_f1_score(point_true, point_pred)

    if len(np.unique(winner_true)) < 2:
        winner_auc = 0.5
    else:
        try:
            winner_auc = roc_auc_score(winner_true, winner_prob)
            if np.isnan(winner_auc):
                winner_auc = 0.5
        except ValueError:
            winner_auc = 0.5  # fallback if only one class present

    overall = 0.4 * action_f1 + 0.4 * point_f1 + 0.2 * winner_auc

    return {
        "action_f1": action_f1,
        "point_f1": point_f1,
        "winner_auc": winner_auc,
        "overall_score": overall,
    }
