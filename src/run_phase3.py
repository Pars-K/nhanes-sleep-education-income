"""بازتولید تحلیل‌ها، آزمون‌های کنترل، نمودارها و مستند فارسی فاز سوم."""

import argparse
import os
from pathlib import Path
import re

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from phase3_stats import compute, OUT, ROOT
from phase3_figures import draw
from phase3_checks import check
from phase3_layout import layout, print_pdf
from phase3_extension import extend
from phase3_extension_checks import verify_extra
from phase3_extra_report import extra_report
from phase3_detail_tables import detail_tables


def table(header, rows):
    def line(items):
        return (
            "| "
            + " | ".join(
                str(x) if i == 0 else "`" + str(x) + "`" for i, x in enumerate(items)
            )
            + " |"
        )

    return (
        "| "
        + header
        + " |\n|"
        + "---|" * (1 + header.count("|"))
        + "\n"
        + "\n".join(line(row) for row in rows)
    )


def ci(x, d=2, prefix=""):
    return f"[{x[prefix+'lower']:.{d}f}, {x[prefix+'upper']:.{d}f}]"


def pval(p):
    return f"{p:.3g}" if p < 0.001 else f"{p:.4f}"


def report(tables, extra):
    def sel(key, sample="full"):
        t = tables[key]
        return t[t["sample"] == sample].set_index("key")

    r = sel("estimates")
    s = sel("estimates", "trim")
    e = sel("education")
    pa = sel("pairs")
    pb = sel("pairs", "trim")
    diag = sel("diagnostics")
    t = sel("tests")
    u = sel("tests", "trim")
    # متن تفسیری مربوط به همین نسخه داده است و در صورت تغییر نتیجه به بازبینی نیاز دارد.
    assert [round(v, 4) for v in t.p_holm.iloc[:3]] == [0.1118, 0, 0.0472]
    assert round(u.loc["education", "p_holm"], 4) == 0.0454
    assert list(pb.index[pb.p_holm < 0.05]) == ["2-4", "2-5"]
    assert (pa.p_holm > 0.05).all()

    def simple(items):
        return table(
            "کمیت | تعداد | برآورد | خطای استاندارد | فاصله 95 درصد",
            [
                (
                    label,
                    int(r.loc[k, "n"]),
                    f"{r.loc[k,'estimate']:.{d}f}",
                    f"{r.loc[k,'se']:.{d}f}",
                    ci(r.loc[k], d),
                )
                for label, k, d in items
            ],
        )

    parts = detail_tables(tables, extra, table, ci, pval)
    parts["overall"] = simple(
        [("میانگین خواب، ساعت", "mean_h", 3), ("خواب کوتاه، درصد", "short_pct", 2)]
    )
    parts["income"] = simple(
        [("کوواریانس", "cov", 4), ("زیر خط فقر منهای بقیه، دقیقه", "poverty_min", 2)]
    )
    parts["groups"] = table(
        "گروه | تعداد | خواب کوتاه | درصد وزندار | فاصله 95 درصد",
        [
            (label, int(r.loc[k, "n"]), n, f"{r.loc[k,'estimate']:.2f}", ci(r.loc[k]))
            for label, k, n in [
                ("پایین‌تر از کارشناسی", "L_pct", 1194),
                ("کارشناسی یا بالاتر", "H_pct", 437),
            ]
        ],
    )
    parts["bootstrap"] = table(
        "اندازه اثر | برآورد | فاصله تحلیلی | فاصله بوت‌استرپ | خطای بوت‌استرپ",
        [
            (
                label,
                f"{r.loc[k,'estimate']:.3f}",
                ci(r.loc[k], 3),
                ci(r.loc[k], 3, "boot_"),
                f"{r.loc[k,'boot_se']:.3f}",
            )
            for label, k in [("اختلاف، واحد درصد", "gap_pp"), ("نسبت شیوع", "PR")]
        ],
    )
    parts["edu"] = table(
        "سطح تحصیلات | تعداد | میانگین | فاصله 95 درصد | انحراف معیار",
        [
            (k[1] + " • " + v.label, v.n, f"{v.estimate:.3f}", ci(v, 3), f"{v.sd:.2f}")
            for k, v in e.iterrows()
        ],
    )
    parts["diag"] = table(
        "روش | F | درجات آزادی | p خام",
        [
            (label, f"{v.F:.3f}", f"4, {v.df2:.1f}", pval(v.p))
            for label, (_, v) in zip(
                ["لوین حول میانه", "آنووای معمولی", "ولچ"], diag.iterrows()
            )
        ],
    )
    parts["pairs"] = table(
        "جفت | اختلاف | فاصله 95 درصد | p خام | p هولم | p هولم بدون انتها",
        [
            (
                f"`{k}`",
                f"{v.estimate:.2f}",
                ci(v),
                pval(v.p),
                pval(v.p_holm),
                pval(pb.loc[k, "p_holm"]),
            )
            for k, v in pa.iterrows()
        ],
    )
    sr = []
    for label, k, d in [
        ("میانگین، ساعت", "mean_h", 3),
        ("اختلاف، واحد درصد", "gap_pp", 3),
        ("کوواریانس", "cov", 4),
        ("پنج سطح تحصیلات", "education", 3),
        ("اختلاف روزها، دقیقه", "paired_min", 2),
    ]:

        def value(a, b):
            if k == "education":
                return f"F = {b.loc[k,'value']:.3f} ({int(a.loc['gap_pp','n'])})"
            return f"{a.loc[k,'estimate']:.{d}f} ({int(a.loc[k,'n'])})"

        def pv(b):
            if k in ("mean_h", "paired_min"):
                return "—"
            return pval(b.loc[k, "p_holm"])

        sr.append((label, value(r, t), value(s, u), pv(t), pv(u)))
    parts["sens"] = table("کمیت | اصلی | بدون دو انتها | p اصلی | p حساسیت", sr)
    source = (ROOT / "src/phase3_text.md").read_text(encoding="utf-8")
    source = source.rstrip() + "\n\n" + extra_report(extra, table, ci, pval)
    for name, data in parts.items():
        source = source.replace("{{" + name + "}}", data)
    assert "{{" not in source and not re.search("[۰-۹٠-٩]", source)
    html = OUT / "report.html"
    count = layout(source, html)
    text = "\n\n".join(
        line[2:] if line.startswith(("~ ", "= ")) else line
        for line in source.splitlines()
        if line.strip()
    )
    text = text.replace("|\n\n|", "|\n|")
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(count - 1, "sections written")
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--chromium", type=Path)
    args = parser.parse_args()
    tables, boot = compute()
    check(tables)
    draw(tables, boot)
    extra = extend()
    verify_extra(extra)
    html = report(tables, extra)
    if not args.html_only:
        print_pdf(html, OUT.parent / "phase3.pdf", args.chromium)


if __name__ == "__main__":
    main()
