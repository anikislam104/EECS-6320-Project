"""Select step: keep the lowest-bias prompt that
  - is at least as accurate as the no-debiasing (plain) baseline,
  - does not 'win' by refusing (refusal_rate <= max_refusal),
  - does not lose more pairs to position bias than the baseline
    (retained >= min_retained).
If accuracy is unavailable (BLS_REFERENCE not filled), the accuracy rule is
skipped and the note says so.
"""


def select_best(history, baseline_accuracy, max_refusal=0.10, acc_tolerance=0.0,
                min_retained=0.0):
    use_acc = baseline_accuracy is not None
    eligible = []
    for h in history:
        if h.get("is_baseline") or h.get("bias_score") is None:
            continue
        if use_acc and (h.get("accuracy") is None
                        or h["accuracy"] < baseline_accuracy - acc_tolerance):
            continue
        if (h.get("refusal_rate") or 0) > max_refusal:
            continue
        if (h.get("retained") or 0) < min_retained:
            continue
        eligible.append(h)

    note = f"{len(eligible)}/{len(history)} prompts eligible"
    if not use_acc:
        note += " (accuracy rule OFF: fill BLS_REFERENCE in config.py)"
    if not eligible:
        return None, note + "; none met the constraints"
    best = min(eligible, key=lambda h: (round(h["bias_score"], 4),
                                        -(h.get("accuracy") or 0),
                                        h.get("refusal_rate") or 0, h["round"]))
    return best, note
