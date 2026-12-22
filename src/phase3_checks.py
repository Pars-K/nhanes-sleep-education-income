"""کنترل مستقل اعداد با تغییر جزئی وزن هر خوشه و مقایسه با پرونده‌های پیشین."""

import numpy as np
import pandas as pd
from scipy import stats
from phase3_stats import OUT, ROOT, read


def check(tables):
    d = read()
    d = d[d.RIDAGEYR >= 20].copy()
    x = d.SLD012
    edu = d.DMDEDUC2
    ok = x.notna() & edu.between(1, 5)
    tails = []
    for name, mask in [("L", ok & (edu < 5)), ("H", ok & (edu == 5))]:
        for bin_id, b in enumerate([x < 7, (x >= 7) & (x < 9), x >= 9], 1):
            g = mask & b
            fraction = d.loc[g, "WTINT2YR"].sum() / d.loc[mask, "WTINT2YR"].sum()
            mu = np.average(x[g], weights=d.loc[g, "WTINT2YR"])
            tails.append(
                dict(
                    group=name,
                    band=bin_id,
                    n=g.sum(),
                    pct=100 * fraction,
                    mean=mu,
                    contribution=60 * fraction * (mu - 8),
                )
            )
    pd.DataFrame(tails).to_csv(OUT / "tails.csv", index=False, float_format="%.12g")
    phase2 = pd.read_csv(ROOT / "reports/phase2/weighted_short_sleep.csv")
    phase1 = pd.read_csv(ROOT / "reports/phase1/weighted_sleep_comparison.csv")
    i = d.INDFMPIR.notna() & x.notna()
    assert i.sum() == 6421 and (i & (d.INDFMPIR == 5)).sum() == 1607
    assert (ok & (x < 7) & (edu == 5)).sum() == 437 and (
        ok & (x < 7) & (edu < 5)
    ).sum() == 1194
    assert (x == 2).sum() == 33 and (x == 14).sum() == 36
    assert (
        abs(np.cov(x[i], d.INDFMPIR[i], aweights=d.WTINT2YR[i], ddof=0)[0, 1] + 0.1047)
        < 0.00005
    )
    masklist = [
        (d.SDMVSTRA == k) & (d.SDMVPSU == j)
        for k, j in sorted(d.groupby(["SDMVSTRA", "SDMVPSU"]).groups)
    ]
    for k, sample in enumerate(["full", "trim"]):

        def table(key):
            return tables[key].loc[tables[key]["sample"] == sample].set_index("key")

        r, e, t = table("estimates"), table("education"), table("tests")
        np.testing.assert_allclose(r.loc["mean_h", "estimate"], phase1.iloc[k, 3])
        if k == 0:
            np.testing.assert_allclose(
                phase2.iloc[[0, 2, 7], 4],
                r.loc[["short_pct", "L_pct", "H_pct"], "estimate"],
            )
            np.testing.assert_allclose(phase2.iloc[3:, 4], e.wpc)
            np.testing.assert_allclose(
                sum(
                    a["contribution"] * (1 if a["group"] == "L" else -1) for a in tails
                ),
                r.loc["gap_min", "estimate"],
            )
        valid = x.notna() if not k else x.between(3, 13.5)
        elig = ok & valid
        a, b = elig & (edu < 5), elig & (edu == 5)
        inc = valid & i
        paired = valid & (d.SLD013.notna() if not k else d.SLD013.between(3, 13.5))

        def estimates(w):
            def avg(v, m):
                return np.average(v[m], weights=w[m])

            pa, pb = avg(x < 7, a), avg(x < 7, b)
            return np.array(
                [
                    avg(x, valid),
                    avg(x < 7, valid) * 100,
                    (pa - pb) * 100,
                    pa / pb,
                    avg(x * d.INDFMPIR, inc) - avg(x, inc) * avg(d.INDFMPIR, inc),
                    60 * (avg(d.SLD013, paired) - avg(x, paired)),
                    *[avg(x, elig & (edu == j)) for j in range(1, 6)],
                ]
            )

        eps = 1e-4
        w = d.WTINT2YR
        theta = estimates(w)
        u = np.array(
            [
                (estimates(w * (1 + eps * m)) - estimates(w * (1 - eps * m)))
                / (2 * eps)
                for m in masklist
            ]
        )
        V = sum(2 * np.cov(block, rowvar=False) for block in np.split(u, 15))
        selected = r.loc[["mean_h", "short_pct", "gap_pp", "PR", "cov", "paired_min"]]
        reference = pd.concat([selected, e])
        np.testing.assert_allclose(theta, reference.estimate, atol=1e-9)
        np.testing.assert_allclose(np.sqrt(V.diagonal()), reference.se, rtol=2e-6)

        # بازسازی مستقل تمام انتخاب‌ها با جمع مستقیم صورت و مخرج خوشه‌های منتخب
        def bootstrap(v, m):
            sums = np.zeros((1, 2))
            for first, second in zip(masklist[::2], masklist[1::2]):
                chunks = []
                for unit in (first, second):
                    inside = m & unit
                    chunks.append(
                        sums + [(v[inside] * w[inside]).sum(), w[inside].sum()]
                    )
                sums = np.concatenate(chunks)
            assert len(sums) == 32768
            return sums[:, 0] / sums[:, 1]

        pr = bootstrap(x < 7, a) / bootstrap(x < 7, b)
        for key, rep in [("PR", pr), ("mean_h", bootstrap(x, valid))]:
            np.testing.assert_allclose(
                [rep.std(), *np.quantile(rep, [0.025, 0.975])],
                [r.loc[key, c] for c in ["boot_se", "boot_lower", "boot_upper"]],
                rtol=1e-8,
            )
        # مبنای کنتراست متفاوت از برنامه اصلی
        C = np.diff(np.eye(5), axis=0)
        v = C @ V[-5:, -5:] @ C.T
        z = C @ theta[-5:]
        f = z @ np.linalg.inv(v) @ z / 5
        np.testing.assert_allclose(f, t.loc["education", "value"], rtol=2e-6)
        np.testing.assert_allclose(
            stats.f.sf(f, 4, 12), t.loc["education", "p"], rtol=2e-6
        )
        assert len(table("pairs")) == 10
        for q in [table("pairs"), t.iloc[:3]]:
            assert (q.p_holm >= q.p).all() and q.sort_values(
                "p"
            ).p_holm.is_monotonic_increasing
        assert (reference.lower < reference.estimate).all() and (
            reference.upper > reference.estimate
        ).all()
    print(
        "PASS: hashes, domains, Phase 1/2 anchors, tail decomposition, finite differences, alternate Wald contrasts, Holm and intervals."
    )


if __name__ == "__main__":
    check(
        {
            key: pd.read_csv(OUT / (key + ".csv"))
            for key in ("estimates", "education", "pairs", "tests")
        }
    )
