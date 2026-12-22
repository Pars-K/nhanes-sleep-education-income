"""جدول‌ها و نمودار نتایج تکمیلی فاز سوم."""

import numpy as np
import matplotlib.pyplot as plt
from phase3_figures import navy, teal, red, finish
from phase3_stats import LEVELS, ROOT


def extra_report(data, table, ci, pval):
    def sub(k, label="full"):
        t = data[k]
        return t[t["sample"] == label].set_index("key")

    g = sub("cells")
    c = sub("contrasts")
    tests = sub("tests")
    trim = sub("tests", "trim")
    keys = ["Q1", "Q2", "Q3", "Q6", "Q7_mean", "Q7_short"]
    assert list(np.round(tests.loc[keys, "p_holm"], 4)) == [
        0.0028,
        0.0038,
        0.0249,
        0.1499,
        0.0249,
        0.1499,
    ]
    assert list(tests.query("family=='marital' and p_holm<0.05").index) == [
        "A1-A3",
        "A2-A3",
    ]
    assert trim.loc["Q3", "p_holm"] > 0.05
    parts = {}

    def group_table(keys, labels):
        return table(
            "گروه | تعداد | میانگین ساعت | خطای استاندارد | فاصله 95 درصد",
            [
                (
                    label,
                    int(g.loc[k, "n"]),
                    f"{g.loc[k,'estimate']:.3f}",
                    f"{g.loc[k,'se']:.3f}",
                    ci(g.loc[k], 3),
                )
                for k, label in zip(keys, labels)
            ],
        )

    def differences(keys, labels):
        return table(
            "مقایسه | اختلاف | فاصله 95 درصد | p خام | p هولم",
            [
                (
                    label,
                    f"{c.loc[k,'estimate']:.2f}",
                    ci(c.loc[k]),
                    pval(tests.loc[k, "p"]),
                    pval(tests.loc[k, "p_holm"]),
                )
                for k, label in zip(keys, labels)
            ],
        )

    parts["sex"] = table(
        "جنس | تعداد | میانگین ساعت | زیر 7 ساعت، نفر | درصد وزندار | فاصله درصد",
        [
            (
                label,
                int(g.loc[k, "n"]),
                f"{g.loc[k,'estimate']:.3f}",
                int(g.loc[k, "short_n"]),
                f"{g.loc[k,'short_pct']:.2f}",
                ci(g.loc[k], 2, "pct_"),
            )
            for k, label in [("F", "زن"), ("M", "مرد")]
        ],
    )
    parts["sexdiff"] = differences(["Q1", "Q2"], ["مدت، دقیقه", "شیوع، واحد درصد"])
    parts["marriage"] = group_table(
        ["A1", "A2", "A3"],
        [
            "1 • متأهل یا دارای شریک",
            "2 • بیوه، مطلقه یا جداشده",
            "3 • هرگز ازدواج‌نکرده",
        ],
    )
    parts["income4"] = group_table(
        ["I1", "I2", "I3", "I4"],
        [
            "1 • کمتر از 1",
            "2 • از 1 تا کمتر از 2",
            "3 • از 2 تا کمتر از 4",
            "4 • دست‌کم 4",
        ],
    )
    for fam in ["marital", "income"]:
        pairs = tests[tests.family == fam].index
        parts[fam + "_pairs"] = differences(
            pairs, [f"`{k[1]} − {k[-1]}`" for k in pairs]
        )
    parts["edu_sex"] = table(
        "سطح | زنان، نفر | مردان، نفر | زنان، ساعت | مردان، ساعت | اختلاف، دقیقه",
        [
            (
                f"{j} • " + LEVELS[j - 1],
                int(g.loc[f"F{j}", "n"]),
                int(g.loc[f"M{j}", "n"]),
                f"{g.loc[f'F{j}','estimate']:.3f}",
                f"{g.loc[f'M{j}','estimate']:.3f}",
                f"{c.loc[f'E{j}','estimate']:+.2f}",
            )
            for j in range(1, 6)
        ],
    )
    parts["short_edu"] = table(
        "جنس | پایین‌تر، درصد | کارشناسی و بالاتر، درصد | اختلاف | فاصله اختلاف",
        [
            (
                label,
                f"{g.loc[k+'L','short_pct']:.2f}",
                f"{g.loc[k+'5','short_pct']:.2f}",
                f"{c.loc[k+'_short','estimate']:.2f}",
                ci(c.loc[k + "_short"]),
            )
            for k, label in [("F", "زن"), ("M", "مرد")]
        ],
    )
    titles = [
        "میانگین خواب زنان و مردان",
        "خواب کوتاه در زنان و مردان",
        "سه گروه تأهل",
        "چهار گروه درآمدی",
        "تعامل در میانگین خواب",
        "تعامل در شیوع خواب کوتاه",
    ]
    parts["extra_tests"] = table(
        "فرضیه | آماره | p خام | p هولم | p هولم بدون دو انتها",
        [
            (
                title,
                (
                    "t(15)"
                    if tests.loc[k, "stat"] == "t"
                    else f"F({tests.loc[k,'df1']},{tests.loc[k,'df2']})"
                )
                + f" = {tests.loc[k,'value']:.3f}",
                pval(tests.loc[k, "p"]),
                pval(tests.loc[k, "p_holm"]),
                pval(trim.loc[k, "p_holm"]),
            )
            for k, title in zip(keys, titles)
        ],
    )
    # مقیاس مشترک و فاصله مستقیم اختلاف برای هر سطح
    fig, ax = plt.subplots(figsize=(8.8, 3))
    ax.axvline(0, color=navy, ls="--", lw=1.2)
    for i in range(1, 6):
        row = c.loc[f"E{i}"]
        ax.errorbar(
            row.estimate,
            6 - i,
            xerr=row.upper - row.estimate,
            fmt="o",
            ms=7,
            capsize=4,
            lw=2.2,
            color=teal,
        )
    ax.set_yticks(range(5, 0, -1), LEVELS)
    ax.set_xticks(np.arange(-40, 41, 10))
    ax.set_xlim(-42, 42)
    ax.set_ylim(0.45, 5.55)
    ax.set_xlabel("میانگین زنان منهای مردان (دقیقه)")
    ax.grid(axis="x", color="#dfe6e9")
    ax.tick_params(length=0)
    finish(fig, "education_by_sex")
    source = (ROOT / "src/phase3_extra_text.md").read_text(encoding="utf-8")
    for k, v in parts.items():
        assert "{{" + k + "}}" in source
        source = source.replace("{{" + k + "}}", v)
    return source
