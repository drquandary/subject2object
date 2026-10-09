"""Reproduce main Table 4 from anonymized validation_trials.csv (SI S9).

Overall d-prime uses pooled rates. Per-rater d-prime uses log-linear rates;
endorsement intervals are Wilson; odds ratios use independence-working GEE
with robust rater-clustered covariance; analytic kappa compares each judgment
with the item's real/foil status. No network data or model calls are needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, ttest_1samp
import statsmodels.api as sm
from statsmodels.stats.inter_rater import cohens_kappa
from statsmodels.stats.proportion import proportion_confint


def reproduce(trials: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = {"network", "rater_id", "item_type", "answer"}
    if not required <= set(trials.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(trials.columns))}")
    if not trials.answer.isin(["yes", "no"]).all():
        raise ValueError("Every answer must be yes or no")
    if not trials.item_type.isin(["real", "foil"]).all():
        raise ValueError("Every item_type must be real or foil")
    trials = trials.assign(
        yes=(trials.answer == "yes").astype(int),
        real=(trials.item_type == "real").astype(int),
    )
    rows, details = [], {}
    for domain in ["conceptual", "emotional", "sensory"]:
        s = trials[trials.network == domain]
        real, foil = s[s.real == 1], s[s.real == 0]
        if real.empty or foil.empty:
            raise ValueError(f"{domain}: real and foil trials are both required")
        hit, false_alarm = real.yes.mean(), foil.yes.mean()
        overall_d = float(norm.ppf(hit) - norm.ppf(false_alarm))
        per_rater = []
        for _, group in s.groupby("rater_id"):
            r, f = group[group.real == 1], group[group.real == 0]
            if r.empty or f.empty:
                raise ValueError("Each rater needs real and foil trials")
            per_rater.append(
                norm.ppf((r.yes.sum() + 0.5) / (len(r) + 1))
                - norm.ppf((f.yes.sum() + 0.5) / (len(f) + 1))
            )
        test = ttest_1samp(per_rater, 0)
        wilson = proportion_confint(real.yes.sum(), len(real), method="wilson")
        fit = sm.GEE(
            s.yes, sm.add_constant(s.real), groups=s.rater_id,
            family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence(),
        ).fit(cov_type="robust")
        odds = float(np.exp(fit.params["real"]))
        odds_ci = np.exp(fit.conf_int().loc["real"]).to_numpy()
        table = pd.crosstab(s.real, s.yes).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0
        ).to_numpy()
        kappa = cohens_kappa(table)
        p_text = "p < 0.001" if test.pvalue < 0.001 else f"p = {test.pvalue:.3f}"
        rows.append({
            "Domain": domain.capitalize(),
            "P(Yes | real) [95% CI]": f"{100*hit:.1f}% [{100*wilson[0]:.1f}, {100*wilson[1]:.1f}]",
            "P(Yes | foil)": f"{100*false_alarm:.1f}%",
            "d′": f"{overall_d:.2f}",
            "One-sample t test on per-rater d′": f"t({int(test.df)}) = {test.statistic:.2f}, {p_text}",
            "Odds ratio [95% CI]": f"{odds:.2f} [{odds_ci[0]:.2f}, {odds_ci[1]:.2f}]",
            "Cohen’s κ [95% CI]": f"{kappa.kappa:.2f} [{kappa.kappa_low:.3f}, {kappa.kappa_upp:.3f}]",
        })
        details[domain] = {
            "raters": len(per_rater), "judgments": len(s),
            "real_yes": int(real.yes.sum()), "real_trials": len(real),
            "foil_yes": int(foil.yes.sum()), "foil_trials": len(foil),
            "trials_per_rater": {str(k): int(v) for k, v in s.groupby("rater_id").size().value_counts().items()},
            "hit_rate": float(hit), "false_alarm_rate": float(false_alarm),
            "overall_d_prime": overall_d, "per_rater_mean_d_prime": float(np.mean(per_rater)),
            "t": float(test.statistic), "df": int(test.df), "t_p": float(test.pvalue),
            "real_yes_wilson_ci": [float(v) for v in wilson],
            "odds_ratio": odds, "odds_ratio_ci": odds_ci.tolist(),
            "odds_ratio_p": float(fit.pvalues["real"]),
            "kappa": float(kappa.kappa),
            "kappa_ci": [float(kappa.kappa_low), float(kappa.kappa_upp)],
        }
    return pd.DataFrame(rows), details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("table4.csv"))
    args = parser.parse_args()
    table, details = reproduce(pd.read_csv(args.trials))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    args.output.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
