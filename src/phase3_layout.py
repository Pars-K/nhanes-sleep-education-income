"""صفحه‌آرایی از متن UTF-8 و چاپ همان نسخه HTML با مرورگر محلی."""

from html import escape
import re
import os
from pathlib import Path
import subprocess
import shutil
from uuid import uuid4

CSS = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
body{margin:0;background:#e5edef;color:#172f44;--ink:#123650;--accent:#00736d;--pale:#ecf6f4;font:10.5pt/2 'Noto Sans Arabic',Tahoma,sans-serif}
body.private{--ink:#45355c;--accent:#8c452a;--pale:#fcf2e9;font-size:11.3pt}
section{width:210mm;min-height:296.6mm;padding:13mm 17mm 17mm;position:relative;background:white;margin:7mm auto;break-after:page}
section:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center;color:var(--accent);font-size:9pt;font-weight:bold}
header{border-bottom:2px solid var(--accent);padding-bottom:2mm}
footer{position:absolute;bottom:7mm;left:17mm;right:17mm;padding-top:1.6mm;border-top:1px solid #cddadd;color:#53697b;font-size:8pt}
h1,h2{margin:3mm 0 1mm;color:var(--ink);line-height:1.75}
h1{font-size:18pt;margin:4mm 0 3mm} h2{font-size:12.4pt;color:var(--accent)}
p{margin:1.6mm 0;text-align:justify} aside{border-right:3px solid var(--accent);background:var(--pale);padding:2.5mm 4mm;margin:3mm 0;font-weight:500}
table{width:100%;border-collapse:collapse;margin:3mm 0;font-size:9.3pt;line-height:1.7;font-variant-numeric:tabular-nums}
td,th{padding:1.7mm 1.4mm;text-align:center;border-bottom:1px solid #d9e2e6}
td:first-child,th:first-child{text-align:right}
tr:nth-child(odd){background:#f2f6f8}
th{background:var(--ink);color:white;font-weight:600}
bdi,code{font-family:Arial,sans-serif;direction:ltr;unicode-bidi:isolate;font-variant-numeric:tabular-nums;display:inline-block}
td bdi{font-size:10pt}
.formal section:nth-child(7) td,.formal section:nth-child(7) th{padding:1mm 1.3mm;line-height:1.55}
.formal section:nth-child(6) img{width:92%;margin:auto}
code{color:var(--ink);font-weight:bold}
div.math{margin:2mm 0;text-align:center;direction:ltr;background:#f4f7f9;padding:1.7mm;font:11.3pt/1.6 Cambria,serif}
small{display:block;line-height:1.9;font-size:9pt;color:#405d70;margin:1.6mm 0}
figure{margin:3mm 0} img{width:100%;display:block} figcaption{font-size:8.8pt;color:#425e6f;margin-top:1mm;line-height:1.8}
a{color:var(--accent);text-underline-offset:3px}
@media print{body{background:white;-webkit-print-color-adjust:exact;print-color-adjust:exact}section{margin:0}}
"""


def inline(s):
    s = escape(s)
    s = re.sub(r"`([^`]+)`", r'<bdi dir="ltr">\1</bdi>', s)
    return re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)", r'<a href="\2">\1</a>', s)


def layout(source, path, private=False):
    data = source.strip().split("\n# ")
    title = data[0].splitlines()[0].lstrip("# ")
    style = "private" if private else "formal"
    head = (
        "یادداشت‌های شخصی  /  خارج از تحویل"
        if private
        else "آمار و کاربردهای آن   /   فاز سوم   /   مسیر الف"
    )
    foot = (
        "دفتر بازبینی شخصی   •   خواب، تحصیلات و درآمد"
        if private
        else "استنباط آماری   •   بزرگسالان 20 ساله و بالاتر"
    )
    html = [
        f'<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>{title}</title><style>{CSS}</style><body class="{style}">'
    ]
    for num, p in enumerate(data, 1):
        lines = p.strip().splitlines()
        html.append(
            f'<section><header><span>{head}</span><bdi>NHANES  /  2021–2023</bdi></header><h1>{inline(lines[0].lstrip("# "))}</h1>'
        )
        inside = False
        for line in lines[1:] + [""]:
            ln = line.strip()
            if ln.startswith("|"):
                cells = ln.strip("|").split("|")
                if all(set(v.strip()) <= set("-:") for v in cells):
                    continue
                tag = "td" if inside else "th"
                if not inside:
                    html.append("<table>")
                inside = True
                html.append(
                    "<tr>"
                    + "".join(f"<{tag}>{inline(c.strip())}</{tag}>" for c in cells)
                    + "</tr>"
                )
                continue
            if inside:
                html.append("</table>")
            inside = False
            if not ln:
                continue
            if ln.startswith("!["):
                label, src = ln[2:-1].split("](")
                html.append(
                    f'<figure><img src="{src}" alt="{escape(label)}"><figcaption>{inline(label)}</figcaption></figure>'
                )
            elif ln.startswith("## "):
                html.append("<h2>" + inline(ln[3:]) + "</h2>")
            elif ln.startswith("> "):
                html.append("<aside>" + inline(ln[2:]) + "</aside>")
            elif ln.startswith("~ "):
                html.append("<small>" + inline(ln[2:]) + "</small>")
            elif ln.startswith("= "):
                html.append('<div class="math">' + escape(ln[2:]) + "</div>")
            else:
                html.append("<p>" + inline(ln) + "</p>")
        html.append(
            f"<footer><span>{foot}</span><bdi>{num:02} / {len(data):02}</bdi></footer></section>"
        )
    html.append("</body></html>")
    path.write_text("\n".join(html), encoding="utf-8")
    return len(data)


def print_pdf(html, pdf, browser=None):
    if not browser:
        options = [
            shutil.which(c) for c in ("msedge", "chromium", "google-chrome", "chrome")
        ]
        for folder in ["ProgramFiles(x86)", "ProgramFiles"]:
            for exe in (
                "Microsoft/Edge/Application/msedge.exe",
                "Google/Chrome/Application/chrome.exe",
            ):
                options.append(Path(os.environ.get(folder, ".")) / exe)
        browser = next((v for v in options if v and Path(v).is_file()), None)
    if not browser:
        raise RuntimeError(
            "مسیر مرورگر را با --chromium بدهید یا از --html-only استفاده کنید."
        )
    profile = os.environ.get("PHASE3_PRINT_PROFILE")
    dest = pdf.resolve().with_name(f"phase3-{uuid4().hex}.pdf")
    temp_profile = pdf.resolve().parent / f"profile-{uuid4().hex[:10]}"
    try:
        result = subprocess.run(
            [
                str(browser),
                "--headless",
                "--disable-gpu",
                "--disable-crash-reporter",
                "--disable-breakpad",
                "--no-first-run",
                "--disable-extensions",
                "--no-pdf-header-footer",
                f"--user-data-dir={profile or temp_profile}",
                f"--print-to-pdf={dest}",
                html.resolve().as_uri(),
            ],
            input=b"",
            capture_output=True,
            timeout=60,
        )
        if result.returncode or not dest.exists():
            raise RuntimeError(result.stderr[-1200:])
        dest.replace(pdf)
    finally:
        dest.unlink(missing_ok=True)
        if not profile and temp_profile.is_dir():
            shutil.rmtree(temp_profile, ignore_errors=True)
