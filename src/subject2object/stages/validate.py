"""Stage 5b — validation statistics (optional).

Human validation is deliberately outside the automated pipeline: raters are
people. If rater judgments are supplied, this stage computes exploratory
validation summaries; otherwise it reports that it is waiting for them.
It never fabricates judgments.

These summaries differ from the paper: d-prime clamps pooled rates rather than
using the log-linear correction for each rater, and kappa averages agreement
between rater pairs rather than comparing judgments with real/foil status.
The odds ratio also uses a pooled count correction rather than a rater-clustered
logistic fit. Use paper/validation_statistics.py to reproduce main Table 4.

Expected CSV columns: rater_id, item_id (or response_id), network_type,
item_type ('real'/'foil'), endorsed (0/1).
"""
from __future__ import annotations

import pandas as pd

from .base import Stage, StageResult

STATS_CSV = "validation_statistics.csv"


def d_prime(hit_rate: float, fa_rate: float, n_signal: int, n_noise: int) -> float:
    """d' with rates clamped at 0.5/n and 1 - 0.5/n; not log-linear correction."""
    try:
        from scipy.stats import norm
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scipy is required for validation statistics") from exc
    h = min(max(hit_rate, 0.5 / n_signal), 1 - 0.5 / n_signal)
    f = min(max(fa_rate, 0.5 / n_noise), 1 - 0.5 / n_noise)
    return float(norm.ppf(h) - norm.ppf(f))


def cohens_kappa(table: pd.DataFrame) -> float:
    """Unweighted kappa from a rater-by-item endorsement matrix."""
    try:
        from sklearn.metrics import cohen_kappa_score
    except ImportError:
        cohen_kappa_score = None
    cols = list(table.columns)
    scores = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pair = table[[cols[i], cols[j]]].dropna()
            if len(pair) < 2 or pair.nunique().min() < 2:
                continue
            if cohen_kappa_score is not None:
                scores.append(cohen_kappa_score(pair.iloc[:, 0], pair.iloc[:, 1]))
            else:
                po = float((pair.iloc[:, 0] == pair.iloc[:, 1]).mean())
                p1 = float(pair.iloc[:, 0].mean()); p2 = float(pair.iloc[:, 1].mean())
                pe = p1 * p2 + (1 - p1) * (1 - p2)
                scores.append((po - pe) / (1 - pe) if pe < 1 else 0.0)
    return round(sum(scores) / len(scores), 3) if scores else float("nan")


class ValidateStage(Stage):
    name = "validate"
    produces = (STATS_CSV,)

    def run(self) -> StageResult:
        ratings_path = self.path("rater_judgments.csv")
        if not ratings_path.exists():
            return StageResult(
                self.name, "skipped",
                {
                    "reason": "no rater_judgments.csv found",
                    "note": (
                        "This stage requires human judgments, which the pipeline does not "
                        f"generate. Place rater judgments at {ratings_path} to compute "
                        "d', odds ratios and kappa. All other stages run without it."
                    ),
                },
            )

        df = pd.read_csv(ratings_path)
        rows = []
        for dom, sub in df.groupby("network_type"):
            real = sub[sub.item_type == "real"]
            foil = sub[sub.item_type == "foil"]
            if not len(real) or not len(foil):
                continue
            hr = float(real.endorsed.mean())
            fa = float(foil.endorsed.mean())
            a = int(real.endorsed.sum()); b = len(real) - a
            c = int(foil.endorsed.sum()); d = len(foil) - c
            odds = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
            wide = sub.pivot_table(
                index=sub.columns[sub.columns.isin(["item_id", "response_id"])][0],
                columns="rater_id", values="endorsed", aggfunc="first",
            )
            rows.append({
                "domain": dom,
                "real_endorsed_pct": round(100 * hr, 1),
                "foil_endorsed_pct": round(100 * fa, 1),
                "d_prime": round(d_prime(hr, fa, len(real), len(foil)), 2),
                "odds_ratio": round(odds, 2),
                "cohens_kappa": cohens_kappa(wide),
                "n_real": len(real), "n_foil": len(foil),
                "n_raters": int(sub.rater_id.nunique()),
            })

        out = pd.DataFrame(rows)
        out.to_csv(self.path(STATS_CSV), index=False)
        return StageResult(self.name, "ok", {"domains": len(out)},
                           [str(self.path(STATS_CSV))])
