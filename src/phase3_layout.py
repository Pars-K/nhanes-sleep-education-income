"""صفحه‌آرایی از متن UTF-8 و چاپ همان نسخه HTML با مرورگر محلی."""

from html import escape
import re
import os
from pathlib import Path
import subprocess
import shutil
from uuid import uuid4

CSS = """
@page {
 size:A4;margin:21mm 18mm 20mm;
 @top-left {content:"NHANES   /   2021–2023";font:9pt Arial; color:#516576}
 @top-right {content:"__HEADER__";font:11pt 'XB Niloofar';color:#15695f;direction:rtl}
 @bottom-right {content:"__FOOT__";font:10.6pt 'XB Niloofar';color:#516576;direction:rtl}
 @bottom-left {content:counter(page)"    /    "counter(pages);font:9pt Arial;color:#15695f;direction:ltr}
}
*{box-sizing:border-box}
body{margin:0;background:white;color:#172c38;--ink:#123650;--accent:#006d63;--pale:#eff7f5;font:14pt/1.68 'XB Niloofar',Tahoma,sans-serif}
body.private{--ink:#48355f;--accent:#934624;--pale:#fff4eb;font-size:14pt}
body.formal{line-height:1.58}
.formal h2.appendix-start{break-before:page;margin-top:0}
.appendix-start ~ p{line-height:1.5;margin-bottom:2mm}
.appendix-start ~ table :is(td,th){padding:1.1mm 1.35mm}
.appendix-start ~ table{margin:2.5mm 0 2mm}
h1,h2,h3{color:var(--ink);line-height:1.48;font-weight:700;break-after:avoid;break-inside:avoid}
h1{font-size:24pt;margin:0 0 4mm}
h2{font-size:18pt;margin:6mm 0 2.5mm;padding-top:3.6mm;border-top:1.4pt solid var(--accent)}
h3{font-size:16pt;margin:3.6mm 0 1.2mm;color:var(--accent)}
p{margin:0 0 2.6mm;text-align:justify;widows:2;orphans:2}
aside{border-right:3px solid var(--accent);background:var(--pale);padding:2.6mm 4mm;margin:3mm 0 4mm;break-inside:avoid}
table{width:100%;border-collapse:collapse;margin:3mm 0 3.5mm;font-size:12.2pt;line-height:1.43;break-inside:avoid;font-variant-numeric:tabular-nums}
td,th{padding:1.45mm 1.35mm;text-align:center;border-bottom:1px solid #cedde2}
td:first-child,th:first-child{text-align:right}
tbody tr:nth-child(even){background:#f1f6f8}
th{background:var(--ink);color:white;font-weight:700}
bdi{font:10.6pt/1.4 Arial,sans-serif;direction:ltr;unicode-bidi:isolate;font-variant-numeric:tabular-nums;display:inline-block}
td bdi{font-size:10pt}
.math{margin:2.5mm 0 3mm;text-align:center;direction:ltr;background:#f3f7fa;padding:2mm;font:11.6pt/1.6 Cambria,serif;break-inside:avoid}
small{display:block;line-height:1.58;font-size:12pt;color:#38596d;margin:1.6mm 0 3mm;break-inside:avoid}
figure{margin:4mm 0;break-inside:avoid}
img{width:100%;display:block}
figcaption{font-size:12pt;color:#38596d;margin-top:1.2mm;line-height:1.55}
a{color:var(--accent);text-underline-offset:3px}
nav{font-size:12.7pt;line-height:1.46;margin-bottom:4mm}
nav a{display:block;text-decoration:none;padding:1mm 1mm;border-bottom:0.6pt solid #dfe8eb}
nav a:hover{background:var(--pale)}
@media print{body{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
@media screen{html{background:#e8f0f1}body{max-width:870px;margin:24px auto;padding:clamp(14px,6vw,62px);box-shadow:0 3px 18px #16375117}table{display:block;overflow:auto}tbody,thead{display:table;width:100%;table-layout:fixed}td,th{overflow-wrap:anywhere}.math{overflow:auto}}
"""


def inline(s):
    s = escape(s)
    s = re.sub(r"`([^`]+)`", r'<bdi dir="ltr">\1</bdi>', s)
    return re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)", r'<a href="\2">\1</a>', s)


def layout(source, path, private=False):
    """جریان پیوسته متن با جدول و تصویر یکپارچه و فهرست قابل کلیک."""
    headings = [
        line[2:].strip() for line in source.splitlines() if line.startswith("# ")
    ]
    title = headings[0]
    header = "دفتر شخصی تحلیل" if private else "آمار و کاربردهای آن   /   فاز سوم"
    footer = (
        "مرور و بازبینی محاسبات" if private else "خواب روز کاری در بزرگسالان آمریکا"
    )
    css = CSS.replace("__HEADER__", header).replace("__FOOT__", footer)
    style = "private" if private else "formal"
    html = [
        f'<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title><style>{css}</style></head><body class="{style}">'
    ]
    group = []
    section = -1
    for line in source.splitlines() + [""]:
        ln = line.strip()
        if ln.startswith("|"):
            cells = ln.strip("|").split("|")
            if not all(set(v.strip()) <= set("-:") for v in cells):
                group.append(cells)
            continue
        if group:
            html.append("<table><thead>")
            for idx, cells in enumerate(group):
                assert len(cells) == len(group[0]), cells
                tag = "th" if idx == 0 else "td"
                html.append(
                    "<tr>"
                    + "".join(f"<{tag}>{inline(c.strip())}</{tag}>" for c in cells)
                    + "</tr>"
                )
                if idx == 0:
                    html.append("</thead><tbody>")
            html.append("</tbody></table>")
            group = []
        if not ln:
            continue
        if ln == "[contents]":
            html.append(
                "<nav>"
                + "".join(
                    f'<a href="#part{i}">{inline(t)}</a>'
                    for i, t in enumerate(headings[1:], 1)
                )
                + "</nav>"
            )
        elif ln.startswith("# "):
            section += 1
            tag = "h1" if section == 0 else "h2"
            start = ' class="appendix-start"' if ln.startswith("# پیوست الف.") else ""
            html.append(f'<{tag} id="part{section}"{start}>{inline(ln[2:])}</{tag}>')
        elif ln.startswith("## "):
            html.append(f"<h3>{inline(ln[3:])}</h3>")
        elif ln.startswith("!["):
            label, src = ln[2:-1].split("](")
            assert (path.parent / src).is_file()
            html.append(
                f'<figure><img src="{src}" alt="{escape(label)}"><figcaption>{inline(label)}</figcaption></figure>'
            )
        elif ln.startswith("> "):
            html.append("<aside>" + inline(ln[2:]) + "</aside>")
        elif ln.startswith("~ "):
            html.append("<small>" + inline(ln[2:]) + "</small>")
        elif ln.startswith("= "):
            html.append('<div class="math">' + escape(ln[2:]) + "</div>")
        else:
            html.append("<p>" + inline(ln) + "</p>")
    html.append("</body></html>")
    path.write_text(chr(10).join(html), encoding="utf-8")
    return len(headings)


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
