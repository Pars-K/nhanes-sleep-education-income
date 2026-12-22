"""برآورد دامنه‌ای، خطی‌سازی تیلور و بازنمونه‌گیری طبقه‌ای برای دوره مشخص NHANES."""

from pathlib import Path
from hashlib import sha256
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase3"
FIG = ROOT / "figures/phase3"
DF = 15
T = stats.t.ppf(0.975, DF)
LEVELS = (
    "کمتر از پایه نهم",
    "نهم تا دوازدهم بدون دیپلم",
    "دیپلم یا معادل",
    "دانشگاه ناتمام یا کاردانی",
    "کارشناسی یا بالاتر",
)


def read():
    for line in (ROOT / "data/SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    demo, sleep = [pd.read_sas(ROOT / f"data/raw/{s}_L.xpt") for s in ("DEMO", "SLQ")]
    assert sleep.SEQN.isin(demo.SEQN).all()
    d = demo.merge(sleep, on="SEQN", how="left", validate="one_to_one").sort_values(
        "SEQN"
    )
    assert len(d) == 11933 and d.RIDAGEYR.ge(20).sum() == 7809
    assert d.WTINT2YR.gt(0).all() and not d[["SDMVSTRA", "SDMVPSU"]].isna().any().any()
    assert d.groupby("SDMVSTRA").SDMVPSU.nunique().tolist() == [2] * DF
    for s in (d.SLD012, d.SLD013):
        assert s.dropna().isin([2, *np.arange(3, 14, 0.5), 14]).all()
    assert d.INDFMPIR.dropna().between(0, 5).all()
    return d.reset_index(drop=True)


def holm(ps):
    ps = np.array(ps)
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    adj[order] = np.minimum(
        1, np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1))
    )
    return adj


class Survey:
    def __init__(self, d):
        self.psu = d.groupby(["SDMVSTRA", "SDMVPSU"], sort=True).ngroup().to_numpy()
        self.w = d.WTINT2YR.to_numpy()
        # هر سطر یک انتخاب کامل از جفت خوشه‌های هر طبقه است.
        bit = (np.arange(2**DF)[:, None] >> np.arange(DF)) & 1
        self.mult = 2 * np.stack([bit, 1 - bit], axis=2).reshape(-1, 2 * DF).astype(
            float
        )

    def total(self, values):
        return np.bincount(self.psu, weights=values, minlength=2 * DF)

    def mean(self, v, mask):
        wt = self.w * mask
        den = self.total(wt)
        num = self.total(wt * np.where(mask, v, 0.0))
        if np.any(den <= 0):
            raise ValueError("این تحلیل برای حضور هر دامنه در هر 30 واحد طراحی شده است")
        mu = num.sum() / den.sum()
        infl = (num - mu * den) / den.sum()
        # برای دو خوشه در هر طبقه، واریانس مجموع مربع اختلاف دو سهم است.
        delta = infl[::2] - infl[1::2]
        rep = (self.mult @ num) / (self.mult @ den)
        return mu, delta, rep


def interval(key, n, m, u, rep=None, log=False):
    se = np.linalg.norm(u)
    if log:
        ci = np.exp(np.log(m) + np.array([-1, 1]) * T * se / m)
    else:
        ci = m + np.array([-1, 1]) * T * se
    row = dict(key=key, n=int(n), estimate=m, se=se, lower=ci[0], upper=ci[1])
    if rep is not None:
        a, b = np.quantile(rep, [0.025, 0.975])
        row.update(
            boot_mean=np.mean(rep),
            boot_se=np.std(rep, ddof=0),
            boot_lower=a,
            boot_upper=b,
            boot_skew=stats.skew(rep),
        )
    return row


def test(row):
    t = row["estimate"] / row["se"]
    return dict(
        key=row["key"], stat="t", value=t, df1=1, df2=DF, p=2 * stats.t.sf(abs(t), DF)
    )


def analyze(d, trim=False):
    s = Survey(d)
    x, y, e, z = [d[k].to_numpy() for k in ["SLD012", "SLD013", "DMDEDUC2", "INDFMPIR"]]
    base = d.RIDAGEYR.to_numpy() >= 20
    ok = base & np.isfinite(x)
    if trim:
        ok &= (x > 2) & (x < 14)
    edu = ok & np.isin(e, [1, 2, 3, 4, 5])
    low, high = edu & (e < 5), edu & (e == 5)
    inc = ok & np.isfinite(z)
    paired = ok & np.isfinite(y)
    if trim:
        paired &= (y > 2) & (y < 14)
    short = 100.0 * (x < 7)
    rows, tests, groups, pairs, boot = [], [], [], [], {}

    def save(key, mask, est, log=False):
        row = interval(key, mask.sum(), *est, log=log)
        rows.append(row)
        boot[key] = est[2]
        return row

    def diff(key, v, g, h):
        a, b = s.mean(v, g), s.mean(v, h)
        return save(key, g | h, tuple(i - j for i, j in zip(a, b)))

    save("mean_h", ok, s.mean(x, ok))
    save("short_pct", ok, s.mean(short, ok))
    a, b = s.mean(short, low), s.mean(short, high)
    save("L_pct", low, a)
    save("H_pct", high, b)
    save(
        "PR", edu, (a[0] / b[0], (a[1] - a[0] / b[0] * b[1]) / b[0], a[2] / b[2]), True
    )
    rd = diff("gap_pp", short, low, high)
    diff("gap_min", 60 * x, low, high)
    # کوواریانس جمعیتی = میانگین حاصل‌ضرب حول مرکز. در هر بازنمونه مراکز را دوباره می‌سازیم.
    mx, _, rx = s.mean(x, inc)
    mz, _, rz = s.mean(z, inc)
    mc, uc, rc = s.mean((x - mx) * (z - mz), inc)
    cv = save("cov", inc, (mc, uc, rc - (rx - mx) * (rz - mz)))
    for label, mask in [
        ("poor", inc & (z < 1)),
        ("other", inc & (z >= 1)),
        ("no_income", ok & ~inc),
        ("known_income", inc),
    ]:
        save(label, mask, s.mean(x, mask))
    diff("poverty_min", 60 * x, inc & (z < 1), inc & (z >= 1))
    paired_row = save("paired_min", paired, s.mean(60 * (y - x), paired))
    for key, v in [("work_pair", x), ("off_pair", y)]:
        save(key, paired, s.mean(v, paired))
    means, dev, raw = [], [], []
    for i, label in enumerate(LEVELS, 1):
        mask = edu & (e == i)
        m, u, r = s.mean(x, mask)
        means.append(m)
        dev.append(u)
        v = x[mask]
        raw.append(v)
        row = interval(f"E{i}", mask.sum(), m, u)
        row.update(
            label=label,
            unweighted=v.mean(),
            sd=v.std(ddof=1),
            skew=stats.skew(v),
            excess=stats.kurtosis(v),
            min_psu_n=int(s.total(mask).min()),
            pc=short[mask].mean(),
            wpc=s.mean(short, mask)[0],
        )
        groups.append(row)
    means, dev = np.array(means), np.array(dev)
    D = dev[:-1] - dev[-1]
    q = means[:-1] - means[-1]
    V = D @ D.T
    assert np.linalg.matrix_rank(V) == 4
    W = q @ np.linalg.solve(V, q)
    F = W * (DF - 4 + 1) / (4 * DF)
    tests.append(
        dict(
            key="education",
            stat="F",
            value=F,
            df1=4,
            df2=DF - 3,
            p=stats.f.sf(F, 4, DF - 3),
        )
    )
    tests.extend([test(rd), test(cv)])
    for row, p in zip(tests, holm([a["p"] for a in tests])):
        row["p_holm"] = p
    tests.append(test(paired_row))
    for i, j in combinations(range(5), 2):
        row = interval(
            f"{i+1}-{j+1}",
            len(raw[i]) + len(raw[j]),
            60 * (means[i] - means[j]),
            60 * (dev[i] - dev[j]),
        )
        row.update(test(row))
        pairs.append(row)
    for row, p in zip(pairs, holm([a["p"] for a in pairs])):
        row["p_holm"] = p
    # نسخه آموزشی بدون وزن، با فرض استقلال اشخاص
    diag = []
    for key, fn in [
        ("Brown-Forsythe", stats.levene),
        ("ANOVA", stats.f_oneway),
        ("Welch", lambda *a: stats.f_oneway(*a, equal_var=False)),
    ]:
        f, p = fn(*raw)
        diag.append(dict(key=key, F=f, p=p))
    n = np.array([len(v) for v in raw])
    w = n / np.array([v.var(ddof=1) for v in raw])
    for row in diag:
        row.update(
            df1=4,
            df2=(
                8 / np.sum((1 - w / w.sum()) ** 2 / (n - 1))
                if row["key"] == "Welch"
                else n.sum() - 5
            ),
        )
    eta = sum(len(v) * (v.mean() - x[edu].mean()) ** 2 for v in raw) / np.sum(
        (x[edu] - x[edu].mean()) ** 2
    )
    diag[1]["eta2"] = eta
    return (
        dict(
            estimates=rows, tests=tests, education=groups, pairs=pairs, diagnostics=diag
        ),
        boot,
    )


def compute():
    OUT.mkdir(exist_ok=True, parents=True)
    FIG.mkdir(exist_ok=True, parents=True)
    d = read()
    main, boot = analyze(d)
    sensitivity, _ = analyze(d, True)
    tables = {}
    for key in main:
        table = pd.concat(
            [
                pd.DataFrame(rows[key]).assign(sample=name)
                for name, rows in [("full", main), ("trim", sensitivity)]
            ],
            ignore_index=True,
        )
        table.to_csv(
            OUT / f"{key}.csv", index=False, encoding="utf-8-sig", float_format="%.12g"
        )
        tables[key] = table
    return tables, boot


if __name__ == "__main__":
    compute()
