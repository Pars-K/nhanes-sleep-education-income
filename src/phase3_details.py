"""جدول‌های توضیحی جدید، بدون تغییر آزمون‌های از پیش تعیین‌شده."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from phase3_stats import OUT, read, Survey, DF, LEVELS
from phase3_figures import finish, teal, red, navy


def details(tables, extra, plot=True):
    d = read()
    s = Survey(d)
    x, y, edu, sex, mar, z = [
        d[v].to_numpy()
        for v in ["SLD012", "SLD013", "DMDEDUC2", "RIAGENDR", "DMDMARTZ", "INDFMPIR"]
    ]
    ok = (d.RIDAGEYR.to_numpy() >= 20) & np.isfinite(x)
    g = ok & np.isin(edu, range(1, 6))
    inc = ok & np.isfinite(z)
    pair = ok & np.isfinite(y)
    w = s.w
    result = {}

    def save(name, rows):
        t = pd.DataFrame(rows)
        t.to_csv(
            OUT / (name + ".csv"),
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
        )
        result[name] = t

    rows = []
    for label, b in [
        ("all", ok),
        ("education", g),
        ("L", g & (edu < 5)),
        ("H", g & (edu == 5)),
        ("M", ok & (sex == 1)),
        ("F", ok & (sex == 2)),
        ("paired", pair),
        ("income", inc),
        ("missing_income", ok & ~inc),
    ]:
        event = b & (x < 7)
        rows.append(
            dict(
                key=label,
                n=b.sum(),
                short_n=event.sum(),
                sum_weights=w[b].sum(),
                sum_weighted_hours=w[b] @ x[b],
                short_weight=w[event].sum(),
                raw_mean=x[b].mean(),
                weighted_mean=np.average(x[b], weights=w[b]),
                pct=100 * w[event].sum() / w[b].sum(),
            )
        )
    save("weighted_components", rows)
    e = tables["estimates"].query("sample=='full'").set_index("key")
    np.testing.assert_allclose(
        rows[2]["pct"] - rows[3]["pct"], e.loc["gap_pp", "estimate"]
    )
    rows = []
    for label, b in [
        ("less", pair & (y < x)),
        ("same", pair & (y == x)),
        ("more", pair & (y > x)),
    ]:
        m = np.average(60 * (y[b] - x[b]), weights=w[b])
        p = w[b].sum() / w[pair].sum()
        rows.append(
            dict(
                direction=label,
                n=b.sum(),
                weighted_pct=p * 100,
                mean_minutes=m,
                contribution_minutes=p * m,
            )
        )
    save("paired_components", rows)
    np.testing.assert_allclose(
        sum(v["contribution_minutes"] for v in rows), e.loc["paired_min", "estimate"]
    )
    rows = []
    for name, groups in [
        ("education", [ok & (edu == k) for k in range(1, 6)]),
        ("marital", [ok & (mar == k) for k in range(1, 4)]),
        ("income", [inc & (np.digitize(z, [1, 2, 4]) == k) for k in range(4)]),
    ]:
        q = len(groups) - 1
        allg = np.logical_or.reduce(groups)
        for mode in ["unit", "survey"]:
            w0 = np.ones(len(w)) if mode == "unit" else w
            ms = []
            ds = []
            for b in groups:
                mu = np.average(x[b], weights=w0[b])
                den = w0[b].sum()
                u = s.total(np.where(b, w0 * (x - mu) / den, 0.0))
                ms.append(mu)
                ds.append(u[::2] - u[1::2])
            # همان آزمون و همان درجات آزادی با دو انتخاب وزن برای بررسی حساسیت
            diff = np.diff(ms)
            C = np.diff(ds, axis=0)
            W = diff @ np.linalg.solve(C @ C.T, diff)
            F = W * (DF - q + 1) / (q * DF)
            p = stats.f.sf(F, q, DF - q + 1)
            if mode == "survey":
                ref = tables["tests"] if name == "education" else extra["tests"]
                key = {"education": "education", "income": "Q6", "marital": "Q3"}[name]
                np.testing.assert_allclose(
                    ref.query("sample=='full' and key==@key").iloc[0].value, F
                )
            rows.append(
                dict(
                    variable=name,
                    weights=mode,
                    n=allg.sum(),
                    W=W,
                    F=F,
                    df1=q,
                    df2=DF - q + 1,
                    p=p,
                    range_min=60 * np.ptp(ms),
                )
            )
    save("design_comparison", rows)
    rows = []
    for name, cat, levels in [
        ("education", edu, 5),
        ("marital", mar, 3),
        ("income", np.where(np.isfinite(z), 1 + np.digitize(z, [1, 2, 4]), np.nan), 4),
    ]:
        vs = [x[ok & (cat == k)] for k in range(1, levels + 1)]
        allv = np.concatenate(vs)
        ssb = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in vs)
        ssw = sum(np.sum((v - v.mean()) ** 2) for v in vs)
        df1 = levels - 1
        df2 = len(allv) - levels
        F = (ssb / df1) / (ssw / df2)
        np.testing.assert_allclose(F, stats.f_oneway(*vs).statistic)
        np.testing.assert_allclose(ssb + ssw, allv.var() * len(allv))
        rows.append(
            dict(
                variable=name,
                ss_between=ssb,
                ss_within=ssw,
                df1=df1,
                df2=df2,
                ms_between=ssb / df1,
                ms_within=ssw / df2,
                F=F,
                eta2=ssb / (ssb + ssw),
            )
        )
    save("anova_components", rows)
    if plot:
        cell = extra["cells"].query("sample=='full'").set_index("key")
        fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.4))
        for ax, keys, title in zip(
            axes,
            [["A1", "A2", "A3"], ["I1", "I2", "I3", "I4"]],
            ["گروه تأهل", "گروه درآمد"],
        ):
            a = cell.loc[keys]
            ax.errorbar(
                np.arange(1, len(keys) + 1),
                a.estimate,
                yerr=a.upper - a.estimate,
                fmt="o",
                color=teal,
                ms=7,
                capsize=5,
                lw=2,
            )
            ax.set_xticks(range(1, len(keys) + 1))
            ax.set_ylim(7.43, 8.08)
            ax.set_xlim(0.45, len(keys) + 0.55)
            ax.set_xlabel(title)
            ax.set_ylabel("میانگین وزندار خواب (ساعت)")
            ax.grid(axis="y", color="#dce5e7")
            ax.tick_params(length=0)
        fig.tight_layout()
        finish(fig, "income_marital")
        fig, ax = plt.subplots(figsize=(8.6, 3.5))
        for letter, lab, col, offset, marker in [
            ("M", "مردان", navy, -0.10, "s"),
            ("F", "زنان", red, 0.10, "o"),
        ]:
            a = cell.loc[[letter + str(j) for j in range(1, 6)]]
            ax.errorbar(
                a.estimate,
                np.arange(5, 0, -1) + offset,
                xerr=a.upper - a.estimate,
                fmt=marker,
                color=col,
                ms=6,
                capsize=3,
                lw=1.7,
                label=lab,
            )
        ax.set_yticks(range(5, 0, -1), LEVELS)
        ax.set_ylim(0.5, 5.5)
        ax.set_xlabel("میانگین وزندار خواب روز کاری (ساعت)")
        ax.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1))
        ax.grid(axis="x", color="#dce5e7")
        ax.tick_params(length=0)
        finish(fig, "education_levels_sex")
    return result
