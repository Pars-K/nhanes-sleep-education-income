"""نمودارهای فاز سوم با قلم فارسی و رقم‌های لاتین."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from phase3_stats import FIG, OUT

navy, teal, red = "#163751", "#007D76", "#BD512D"


def finish(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=190, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def draw(tables, boot):
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans Arabic", "DejaVu Sans"],
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bdcbd1",
            "xtick.color": navy,
            "ytick.color": navy,
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.unicode_minus": False,
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(9, 3))
    for ax, key, title in zip(
        axs, ["mean_h", "PR"], ["میانگین خواب روز کاری (ساعت)", "نسبت شیوع خواب کوتاه"]
    ):
        a = boot[key]
        r = tables["estimates"].query("key == @key").iloc[0]
        ax.hist(
            a,
            bins=35,
            weights=np.full(len(a), 100 / len(a)),
            color="#8acbc5",
            edgecolor="white",
            linewidth=0.4,
        )
        for x in [r.boot_lower, r.boot_upper]:
            ax.axvline(x, color=red, lw=1.6, ls="--")
        ax.axvline(r.estimate, color=navy, lw=2)
        ax.set_xlabel(title)
        ax.set_ylabel("درصد بازنمونه‌ها")
        ax.tick_params(length=0)
    fig.tight_layout()
    finish(fig, "sampling")
    fig, ax = plt.subplots(figsize=(8.8, 3.3))
    E = tables["education"]
    for y, name, color, label in [
        (0.12, "full", teal, "همه پاسخ‌ها"),
        (-0.12, "trim", red, "بدون دو رده انتهایی"),
    ]:
        sub = E[E["sample"] == name]
        ax.errorbar(
            sub.estimate,
            np.arange(5, 0, -1) + y,
            xerr=sub.upper - sub.estimate,
            fmt="o",
            color=color,
            label=label,
            capsize=4,
            lw=2,
            ms=6,
        )
    ax.set_yticks(range(5, 0, -1), sub.label.tolist())
    ax.set_ylim(0.4, 5.6)
    ax.set_xlabel("میانگین وزندار خواب روز کاری (ساعت)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
    ax.grid(axis="x", color="#dce5e7")
    ax.tick_params(length=0)
    finish(fig, "education")
    fig, ax = plt.subplots(figsize=(8.8, 2.3))
    d = pd.read_csv(OUT / "tails.csv")
    for y, key in [(1, "L"), (0, "H")]:
        left = 0
        for a, c in zip(d.loc[d.group == key, "pct"], [red, "#d8e6ec", teal]):
            ax.barh(y, a, left=left, height=0.58, color=c)
            ax.text(
                left + a / 2,
                y,
                f"{a:.2f}%",
                ha="center",
                va="center",
                color=navy if c == "#d8e6ec" else "white",
                weight="bold",
            )
            left += a
    ax.set_yticks([1, 0], ["پایین‌تر از کارشناسی", "کارشناسی یا بالاتر"])
    ax.set_xlim(0, 100)
    ax.tick_params(length=0)
    ax.set_xlabel("درصد وزندار افراد هر گروه")
    finish(fig, "tails")
