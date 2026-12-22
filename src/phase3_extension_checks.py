"""کنترل مستقل با وزن‌های اغتشاش‌یافته و کنتراست‌های مجاور."""

import numpy as np
import pandas as pd
from scipy import stats
from phase3_stats import read, OUT, ROOT


def verify_extra(data):
    raw = read()
    old = pd.read_csv(ROOT / "reports/phase1/weighted_sleep_by_group.csv")
    for label in ["full", "trim"]:

        def section(k):
            t = data[k]
            return t[t["sample"] == label].set_index("key")

        tab, cs, tt = map(section, ["cells", "contrasts", "tests"])
        d = raw.loc[(raw.RIDAGEYR >= 20) & raw.SLD012.notna()]
        if label == "trim":
            d = d[d.SLD012.between(3, 13.5)]
        sex = d.RIAGENDR.map({1: "M", 2: "F"})
        edu = d.DMDEDUC2.map({1: "1", 2: "2", 3: "3", 4: "4", 5: "5"})
        mar = d.DMDMARTZ.map({1: "A1", 2: "A2", 3: "A3"})
        inc = pd.cut(
            d.INDFMPIR,
            [0, 1, 2, 4, np.inf],
            right=False,
            labels=["I1", "I2", "I3", "I4"],
        )
        lower = sex.where(d.DMDEDUC2.between(1, 4)) + "L"
        codes = pd.concat(
            [
                pd.get_dummies(group, dtype=float)
                for group in [sex, mar, inc, sex + edu, lower]
            ],
            axis=1,
        )
        mask = codes[tab.index].to_numpy()
        np.testing.assert_equal(mask.sum(axis=0), tab.n.to_numpy())
        if label == "full":
            np.testing.assert_allclose(
                tab.loc[["M", "F", "A1", "A2", "A3"], "estimate"],
                old.iloc[[0, 1, 7, 8, 9], 5],
            )
            assert tab.loc["F", "short_n"] + tab.loc["M", "short_n"] == 1636
            assert tt.loc["Q7_mean", "n"] == 7686 and tt.loc["Q6", "n"] == 6421
        x = d.SLD012.to_numpy()
        w = d.WTINT2YR.to_numpy()
        eps = 1e-4
        # هر بار یکی از جفت‌خوشه‌ها در جهت مخالف تغییر می‌کند
        flags = pd.get_dummies(d.SDMVSTRA, dtype=float).to_numpy().T * (
            d.SDMVPSU.to_numpy() * 2 - 3
        )
        assert set(d.SDMVPSU.unique()) == {1, 2}
        weights = w * np.vstack((np.ones(len(w)), 1 + eps * flags, 1 - eps * flags))

        def values(response):
            a = (weights * response) @ mask / (weights @ mask)
            return dict(
                zip(tab.index, np.vstack((a[0], (a[1:16] - a[16:]) / (2 * eps))).T)
            )

        h = values(x)
        p = values((x < 7) * 100.0)

        def eq(actual, expected):
            np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=2e-6)

        for key in tab.index:
            eq(h[key][0], tab.loc[key, "estimate"])
            eq(np.linalg.norm(h[key][1:]), tab.loc[key, "se"])
            eq(p[key][0], tab.loc[key, "short_pct"])
        contrasts = {"Q1": 60 * (h["F"] - h["M"]), "Q2": p["F"] - p["M"]}
        for key in cs.index:
            if "-" in key:
                a, b = key.split("-")
                contrasts[key] = 60 * (h[a] - h[b])
        gaps = []
        for j in "12345":
            delta = 60 * (h["F" + j] - h["M" + j])
            contrasts["E" + j] = delta
            gaps.append(delta)
        for j in "1234":
            contrasts["E" + j + "vs5"] = gaps[int(j) - 1] - gaps[4]
        for name, arr, factor in [("hours", h, 60), ("short", p, 1)]:
            for g in "FM":
                contrasts[g + "_" + name] = factor * (arr[g + "L"] - arr[g + "5"])
            contrasts["Q7_" + name] = factor * (
                (arr["FL"] - arr["ML"]) - (arr["F5"] - arr["M5"])
            )
        assert set(contrasts) == set(cs.index)
        for k, v in contrasts.items():
            se = np.linalg.norm(v[1:])
            eq([v[0], se], cs.loc[k, ["estimate", "se"]].to_numpy(dtype=float))
            if k in tt.index:
                eq(2 * stats.t.cdf(-abs(v[0] / se), 15), tt.loc[k, "p"])
        for k, v in [
            ("Q3", [h[s] for s in ["A1", "A2", "A3"]]),
            ("Q6", [h[s] for s in ["I1", "I2", "I3", "I4"]]),
            ("Q7_mean", gaps),
        ]:
            dif = np.diff(v, axis=0)
            rank = len(dif)
            coeff = np.linalg.lstsq(dif[:, 1:], dif[:, 0], rcond=None)[0]
            f = coeff @ coeff * (16 - rank) / (15 * rank)
            eq(f, tt.loc[k, "value"])
            eq(stats.f.sf(f, rank, 16 - rank), tt.loc[k, "p"])
        for _, family in tt.groupby("family"):
            ordered = family.sort_values("p")
            running = 0
            for j, row in enumerate(ordered.itertuples()):
                running = min(1, max(running, row.p * (len(family) - j)))
                eq(running, row.p_holm)
    print(
        "PASS: all additional contrasts, domain counts, survey SEs, Wald tests and adjusted probabilities, both samples."
    )


if __name__ == "__main__":
    verify_extra(
        {
            name: pd.read_csv(OUT / f"extra_{name}.csv")
            for name in ["tests", "cells", "contrasts"]
        }
    )
