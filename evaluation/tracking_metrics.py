from collections import Counter


def evaluate_tracking(frames):
    """
    frames: [
      {
        "gt_ids": ["gt1", ...],
        "pred_ids": ["pred1", ...],
        "matches": [("gt1", "pred1"), ...]
      }, ...
    ]
    Matches must come from a frame-level spatial assignment.
    """
    total_gt = total_pred = total_fn = total_fp = switches = 0
    previous = {}
    identity_counts = Counter()

    for frame in frames:
        gt_ids = list(frame["gt_ids"])
        pred_ids = list(frame["pred_ids"])
        matches = list(frame["matches"])

        total_gt += len(gt_ids)
        total_pred += len(pred_ids)
        total_fn += len(gt_ids) - len(matches)
        total_fp += len(pred_ids) - len(matches)

        for gt_id, pred_id in matches:
            identity_counts[(gt_id, pred_id)] += 1
            if gt_id in previous and previous[gt_id] != pred_id:
                switches += 1
            previous[gt_id] = pred_id

    gt_tracks = sorted({g for g, _ in identity_counts})
    pred_tracks = sorted({p for _, p in identity_counts})

    # Maximum-weight one-to-one global identity assignment.
    try:
        from scipy.optimize import linear_sum_assignment
        import numpy as np

        matrix = np.zeros((len(gt_tracks), len(pred_tracks)))
        gi = {v: i for i, v in enumerate(gt_tracks)}
        pi = {v: i for i, v in enumerate(pred_tracks)}

        for (g, p), count in identity_counts.items():
            matrix[gi[g], pi[p]] = count

        rows, cols = linear_sum_assignment(-matrix)
        idtp = int(matrix[rows, cols].sum())
    except ImportError as exc:
        raise ImportError("Install scipy to calculate IDF1: pip install scipy") from exc

    idfn = total_gt - idtp
    idfp = total_pred - idtp
    idf1 = 2 * idtp / max(2 * idtp + idfn + idfp, 1)
    mota = 1 - (total_fn + total_fp + switches) / max(total_gt, 1)

    return {
        "MOTA": float(mota),
        "IDF1": float(idf1),
        "IDTP": idtp,
        "IDFN": int(idfn),
        "IDFP": int(idfp),
        "FP": int(total_fp),
        "FN": int(total_fn),
        "ID_switches": int(switches),
    }
