"""تولید جدول‌های تفصیلی از خروجی‌های تازه محاسبه‌شده."""

from phase3_details import details
from phase3_stats import OUT
import pandas as pd


def detail_tables(tables, extra, table, ci, pval):
    d = details(tables, extra)
    a = d["weighted_components"].set_index("key")
    out = {}
    out["weighted_detail"] = table(
        "دامنه | تعداد | مجموع وزن | مجموع وزن × ساعت | وزن خواب کوتاه",
        [
            (
                label,
                int(a.loc[k, "n"]),
                *[
                    f"{a.loc[k,v]/1e6:.4f}"
                    for v in ("sum_weights", "sum_weighted_hours", "short_weight")
                ],
            )
            for k, label in zip(
                ("all", "education", "L", "H"),
                (
                    "همه پاسخ‌های خواب",
                    "با پاسخ تحصیلات",
                    "پایین‌تر از کارشناسی",
                    "کارشناسی یا بالاتر",
                ),
            )
        ],
    )
    t = tables["tests"].query("sample=='full'").set_index("key")
    out["holm_main"] = table(
        "آزمون | p خام | حد هولم | p اصلاح‌شده",
        [
            (label, pval(t.loc[k, "p"]), f"{.05/(3-i):.5f}", pval(t.loc[k, "p_holm"]))
            for i, (k, label) in enumerate(
                [
                    ("gap_pp", "شیوع و تحصیلات"),
                    ("cov", "کوواریانس"),
                    ("education", "پنج میانگین"),
                ]
            )
        ],
    )
    tails = pd.read_csv(OUT / "tails.csv").set_index(["group", "band"])
    out["tail_detail"] = table(
        "بازه خواب | سهم L، درصد | سهم H، درصد | دقیقه L | دقیقه H | تفاضل دقیقه",
        [
            (
                label,
                f"{tails.loc[('L',i),'pct']:.2f}",
                f"{tails.loc[('H',i),'pct']:.2f}",
                f"{tails.loc[('L',i),'contribution']:+.2f}",
                f"{tails.loc[('H',i),'contribution']:+.2f}",
                f"{tails.loc[('L',i),'contribution']-tails.loc[('H',i),'contribution']:+.2f}",
            )
            for i, label in enumerate(["کمتر از 7", "7 تا کمتر از 9", "9 و بیشتر"], 1)
        ],
    )
    x = d["design_comparison"].set_index(["variable", "weights"])
    out["weights_methods"] = table(
        "متغیر | وزن | دامنه، دقیقه | آماره F | p خام",
        [
            (
                label,
                desc,
                f"{x.loc[(k,mode),'range_min']:.2f}",
                f"{x.loc[(k,mode),'F']:.3f}",
                pval(x.loc[(k, mode), "p"]),
            )
            for k, label in [
                ("education", "تحصیلات"),
                ("marital", "تأهل"),
                ("income", "درآمد"),
            ]
            for mode, desc in [("unit", "برابر"), ("survey", "مصاحبه")]
        ],
    )
    out["paired_detail"] = table(
        "غیرکاری در قیاس با کاری | تعداد | درصد وزندار | میانگین دقیقه | سهم از کل، دقیقه",
        [
            (
                label,
                v.n,
                f"{v.weighted_pct:.2f}",
                f"{v.mean_minutes:+.2f}",
                f"{v.contribution_minutes:+.2f}",
            )
            for label, v in zip(
                ["کمتر", "برابر", "بیشتر"], d["paired_components"].itertuples()
            )
        ],
    )

    def sel(n, which="full"):
        return extra[n].loc[extra[n]["sample"] == which].set_index("key")

    g, h = sel("cells"), sel("cells", "trim")
    c, r = sel("contrasts"), sel("contrasts", "trim")

    def change(keys):
        return table(
            "گروه | تعداد اولیه | حذف موقت | میانگین اولیه | میانگین محدود | تغییر، دقیقه",
            [
                (
                    k,
                    int(g.loc[k, "n"]),
                    int(g.loc[k, "n"] - h.loc[k, "n"]),
                    f"{g.loc[k,'estimate']:.3f}",
                    f"{h.loc[k,'estimate']:.3f}",
                    f"{60*(h.loc[k,'estimate']-g.loc[k,'estimate']):+.2f}",
                )
                for k in keys
            ],
        )

    out["mar_change"] = change(["A1", "A2", "A3"])
    out["inc_change"] = change(["I1", "I2", "I3", "I4"])
    out["interact"] = table(
        "سطح در قیاس با 5 | تفاضل، دقیقه | خطای استاندارد | فاصله 95 درصد | بدون دو انتها",
        [
            (
                f"{i} در برابر 5",
                f"{c.loc[k,'estimate']:+.2f}",
                f"{c.loc[k,'se']:.2f}",
                ci(c.loc[k]),
                f"{r.loc[k,'estimate']:+.2f}",
            )
            for i, k in enumerate(["E1vs5", "E2vs5", "E3vs5", "E4vs5"], 1)
        ],
    )
    out["twogaps"] = table(
        "مقایسه | اندازه | خطای استاندارد | فاصله 95 درصد | بدون دو انتها",
        [
            (
                label,
                f"{c.loc[k,'estimate']:+.2f}",
                f"{c.loc[k,'se']:.2f}",
                ci(c.loc[k]),
                f"{r.loc[k,'estimate']:+.2f}",
            )
            for k, label in [
                ("F_hours", "زنان، دقیقه"),
                ("M_hours", "مردان، دقیقه"),
                ("Q7_hours", "تفاضل، دقیقه"),
                ("F_short", "زنان، واحد درصد"),
                ("M_short", "مردان، واحد درصد"),
                ("Q7_short", "تفاضل، واحد درصد"),
            ]
        ],
    )
    return out
