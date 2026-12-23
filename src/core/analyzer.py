"""
Core - review analysis.
- Positive review ratio (using the trained model)
- Aspect-based pros / cons (keywords + clause-level sentiment)
- Complaint analysis: which topics the negative clauses focus on + example complaints
- Comparison report for two products (rule-based)
"""
from collections import defaultdict

from core.text_utils import find_aspects, split_clauses, tr_lower

ADV_THRESHOLD = 0.70   # positive share at or above this -> pro
DIS_THRESHOLD = 0.50   # positive share below this -> con
MIN_MENTIONS = 3       # minimum number of clauses an aspect must appear in to be considered


def analyze_product(reviews: list[str], classify) -> dict:
    """
    Analyze all reviews of one product.
    classify: function mapping list[str] -> list[int] (1=positive, 0=negative).
    """
    reviews = [r for r in reviews if isinstance(r, str) and r.strip()]
    labels = classify([tr_lower(r) for r in reviews])
    pos_ratio = sum(labels) / len(labels) if labels else 0.0

    # Aspect-based: classify each clause separately
    clause_aspects = []
    for r in reviews:
        for c in split_clauses(r):
            asp = find_aspects(c)
            if asp:
                clause_aspects.append((c, asp))

    stats = defaultdict(lambda: [0, 0])  # aspect -> [positive, total]
    complaints = defaultdict(list)       # aspect -> negative clauses (complaint analysis)
    if clause_aspects:
        clause_labels = classify([c for c, _ in clause_aspects])
        for (clause, asp), lab in zip(clause_aspects, clause_labels):
            for a in asp:
                stats[a][0] += lab
                stats[a][1] += 1
                if lab == 0:
                    complaints[a].append(clause)

    total_complaints = sum(len(v) for v in complaints.values())
    complaint_summary = sorted(
        [
            {"konu": a, "adet": len(cl), "pay": len(cl) / total_complaints, "ornekler": cl[:3]}
            for a, cl in complaints.items()
        ],
        key=lambda x: -x["adet"],
    )

    aspect_scores = {a: p / t for a, (p, t) in stats.items() if t >= MIN_MENTIONS}
    advantages = sorted([a for a, s in aspect_scores.items() if s >= ADV_THRESHOLD],
                        key=lambda a: -aspect_scores[a])
    disadvantages = sorted([a for a, s in aspect_scores.items() if s < DIS_THRESHOLD],
                           key=lambda a: aspect_scores[a])

    return {
        "n": len(reviews),
        "pos_ratio": pos_ratio,
        "aspect_scores": aspect_scores,
        "aspect_counts": {a: t for a, (_, t) in stats.items()},
        "advantages": advantages,
        "disadvantages": disadvantages,
        "complaints": complaint_summary,  # most complained-about topics + example sentences
        "negative_reviews": [r for r, lab in zip(reviews, labels) if lab == 0],
    }


def _join(items: list[str]) -> str:
    """["camera"] -> "camera", ["battery", "price"] -> "battery and price"."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def compare_report(name_a: str, res_a: dict, name_b: str, res_b: dict) -> str:
    """Rule-based comparison text. Alternatively, the results can be passed to an LLM to write this text."""
    a_better, b_better = [], []
    for asp in sorted(set(res_a["aspect_scores"]) & set(res_b["aspect_scores"])):
        diff = res_a["aspect_scores"][asp] - res_b["aspect_scores"][asp]
        if diff >= 0.10:
            a_better.append(asp.lower())
        elif diff <= -0.10:
            b_better.append(asp.lower())

    parts = []
    if a_better and b_better:
        verb_a = "matters" if len(a_better) == 1 else "matter"
        verb_b = "matters" if len(b_better) == 1 else "matter"
        parts.append(f"If {_join(a_better)} {verb_a} most to you, {name_a} may be the better choice; "
                     f"if {_join(b_better)} {verb_b} more, choose {name_b}.")
    elif a_better:
        parts.append(f"Users rate {name_a} more positively on {_join(a_better)}.")
    elif b_better:
        parts.append(f"Users rate {name_b} more positively on {_join(b_better)}.")
    else:
        parts.append("Both products are rated similarly on the aspects they share.")

    diff_total = res_a["pos_ratio"] - res_b["pos_ratio"]
    if abs(diff_total) >= 0.05:
        better = name_a if diff_total > 0 else name_b
        parts.append(f"Overall satisfaction is higher for {better} ({res_a['pos_ratio']*100:.0f}% vs {res_b['pos_ratio']*100:.0f}%).")
    return " ".join(parts)
