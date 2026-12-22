"""استنباط دامنه‌ای تکمیلی برای جنس، تأهل، نسبت درآمد و تعامل تحصیلات با جنس."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from phase3_stats import read, OUT, DF, holm, interval, test, Survey


def analyze_extra(d, trim=False):
    design = Survey(d)
    x, sex, mar, z, edu = [
        d[k].to_numpy()
        for k in ("SLD012", "RIAGENDR", "DMDMARTZ", "INDFMPIR", "DMDEDUC2")
    ]
    base = (d.RIDAGEYR.to_numpy() >= 20) & np.isfinite(x)
    if trim:
        base &= (x != 2) & (x != 14)
    masks = {"M": base & (sex == 1), "F": base & (sex == 2)}
    masks.update({f"A{i}": base & (mar == i) for i in (1, 2, 3)})
    bands = np.digitize(z, [1, 2, 4]) + 1
    masks.update({f"I{i}": base & np.isfinite(z) & (bands == i) for i in (1, 2, 3, 4)})
    for g in ("M", "F"):
        for i in range(1, 6):
            masks[g + str(i)] = masks[g] & (edu == i)
        masks[g + "L"] = masks[g] & np.isin(edu, [1, 2, 3, 4])
    cells, est, tests, diag = [], [], [], []
    w = design.w

    # یک ستون برای برآورد و سپس یک ستون برای اختلاف سهم دو واحد هر طبقه
    def calc(a, b):
        wt = w * b
        mu = wt[b] @ a[b] / wt.sum()
        u = design.total(np.where(b, wt * (a - mu) / wt.sum(), 0.0))
        return np.r_[mu, u[::2] - u[1::2]]

    mu = {}
    pc = {}
    for k, b in masks.items():
        mu[k] = calc(x, b)
        pc[k] = calc(100.0 * (x < 7), b)
        counts = design.total(b)
        row = interval(k, b.sum(), mu[k][0], mu[k][1:])
        short = interval(k, b.sum(), pc[k][0], pc[k][1:])
        row.update(
            short_n=int((b & (x < 7)).sum()),
            short_pct=short["estimate"],
            pct_lower=short["lower"],
            pct_upper=short["upper"],
            sd=x[b].std(ddof=1),
            psus=np.count_nonzero(counts),
            min_psu_n=int(counts.min()),
        )
        cells.append(row)

    def contrast(name, keys, v, unit="min", family=None):
        n = np.logical_or.reduce([masks[k] for k in keys]).sum()
        row = interval(name, n, v[0], v[1:])
        row["unit"] = unit
        est.append(row)
        if family:
            tests.append({**test(row), "family": family, "n": int(n)})

    def global_test(name, keys, values):
        c = np.array(values[:-1]) - values[-1]
        q = c[:, 0]
        V = c[:, 1:] @ c[:, 1:].T
        k = len(q)
        assert np.linalg.matrix_rank(V) == k
        F = (DF - k + 1) / (DF * k) * (q @ np.linalg.solve(V, q))
        n = np.logical_or.reduce([masks[j] for j in keys]).sum()
        tests.append(
            dict(
                key=name,
                n=int(n),
                stat="F",
                value=F,
                df1=k,
                df2=DF - k + 1,
                p=stats.f.sf(F, k, DF - k + 1),
                family="six",
            )
        )

    contrast("Q1", "FM", 60 * (mu["F"] - mu["M"]), family="six")
    contrast("Q2", "FM", pc["F"] - pc["M"], "pp", "six")
    for name, keys in [("Q3", ["A1", "A2", "A3"]), ("Q6", ["I1", "I2", "I3", "I4"])]:
        global_test(name, keys, [mu[j] for j in keys])
        for a, b in combinations(keys, 2):
            contrast(
                a + "-" + b,
                [a, b],
                60 * (mu[a] - mu[b]),
                family="marital" if name == "Q3" else "income",
            )
        raw = [x[masks[k]] for k in keys]
        n = np.array([len(a) for a in raw])
        g = len(n)
        precision = n / np.array([a.var(ddof=1) for a in raw])
        den = (g * g - 1) / (
            3 * np.sum((1 - precision / precision.sum()) ** 2 / (n - 1))
        )
        for method, (f, p) in [
            ("Levene_median", stats.levene(*raw, center="median")),
            ("ANOVA", stats.f_oneway(*raw)),
            ("Welch", stats.f_oneway(*raw, equal_var=False)),
        ]:
            diag.append(
                dict(
                    key=name,
                    method=method,
                    F=f,
                    p=p,
                    df1=g - 1,
                    df2=den if method == "Welch" else n.sum() - g,
                )
            )
    gaps = []
    for i in "12345":
        keys = ["F" + i, "M" + i]
        delta = 60 * (mu[keys[0]] - mu[keys[1]])
        gaps.append(delta)
        contrast("E" + i, keys, delta)
    global_test("Q7_mean", [s + i for s in "FM" for i in "12345"], gaps)
    for i in range(4):
        contrast(
            "E" + str(i + 1) + "vs5",
            [s + j for s in "FM" for j in (str(i + 1), "5")],
            gaps[i] - gaps[-1],
        )
    for metric, store, scale, unit in [
        ("hours", mu, 60, "min"),
        ("short", pc, 1, "pp"),
    ]:
        diffs = {}
        for g in "FM":
            diffs[g] = scale * (store[g + "L"] - store[g + "5"])
            contrast(g + "_" + metric, [g + "L", g + "5"], diffs[g], unit)
        contrast(
            "Q7_" + metric,
            ["FL", "F5", "ML", "M5"],
            diffs["F"] - diffs["M"],
            unit,
            "six" if metric == "short" else None,
        )
    for family, n in [("six", 6), ("marital", 3), ("income", 6)]:
        group = [a for a in tests if a["family"] == family]
        assert len(group) == n
        for row, adj in zip(group, holm([a["p"] for a in group])):
            row["p_holm"] = adj
    return dict(cells=cells, contrasts=est, tests=tests, diagnostics=diag)


def extend():
    d = read()
    a, b = analyze_extra(d), analyze_extra(d, True)
    out = {}
    for name in a:
        t = pd.concat(
            [
                pd.DataFrame(rows[name]).assign(sample=label)
                for label, rows in [("full", a), ("trim", b)]
            ],
            ignore_index=True,
        )
        t.to_csv(
            OUT / f"extra_{name}.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
        )
        out[name] = t
    return out


if __name__ == "__main__":
    extend()
