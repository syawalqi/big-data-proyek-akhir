#!/usr/bin/env python3
"""Render Week-12 Markdown report into plain black-and-white HTML, DOCX, and PDF."""
import argparse
import html
import re
import struct
import subprocess
import textwrap
from pathlib import Path
from urllib.parse import unquote, urlparse
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]


def inline(text: str, base: Path) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", escaped)

    def link(m):
        target = html.unescape(m[2])
        uri = target if "://" in target else (base / target).resolve().as_uri()
        return '<a href="' + html.escape(uri, quote=True) + '">' + m[1] + "</a>"

    return re.sub(r"\[([^]]+)\]\(([^)]+)\)", link, escaped)


def render_table(lines: list[str], base: Path) -> str:
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return ""
    header = rows[0]
    body = rows[2:]  # skip separator row
    parts = ['<table width="610" border="1" cellspacing="0" cellpadding="4"><thead><tr>']
    for h in header:
        parts.append(f"<th>{inline(h, base)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in body:
        parts.append("<tr>")
        for cell in row:
            parts.append(f"<td>{inline(cell, base)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def render_markdown(path: Path) -> str:
    path = path.resolve()
    base = path.parent
    out = []
    para = []
    code = None
    list_tag = None
    table_buf = []

    def flush_para():
        if para:
            out.append("<p>" + inline(" ".join(para), base) + "</p>")
            para.clear()

    def flush_list():
        nonlocal list_tag
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None

    def flush_table():
        if table_buf:
            out.append(render_table(table_buf, base))
            table_buf.clear()

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            flush_para()
            flush_list()
            flush_table()
            if code is None:
                code = []
            else:
                wrapped = "\n".join(
                    sub.rstrip()
                    for x in code
                    for sub in (
                        textwrap.wrap(x, 86, replace_whitespace=False, drop_whitespace=False)
                        if len(x) > 86
                        else [x]
                    )
                )
                out.append("<pre>" + html.escape(wrapped) + "</pre>")
                code = None
            continue
        if code is not None:
            code.append(line)
            continue

        if line.strip().startswith("|") and line.strip().endswith("|"):
            flush_para()
            flush_list()
            table_buf.append(line)
            continue
        flush_table()

        if not line.strip():
            flush_para()
            flush_list()
            continue

        if line.strip() == "---":
            flush_para()
            flush_list()
            out.append("<hr>")
            continue

        if line.startswith("#"):
            flush_para()
            flush_list()
            level = min(4, len(line) - len(line.lstrip("#")))
            label = line.lstrip("# ").strip()
            out.append(f"<h{level}>{inline(label, base)}</h{level}>")
            continue

        m = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", line.strip())
        if m:
            flush_para()
            flush_list()
            img = (base / m[2]).resolve()
            if not img.is_file():
                raise FileNotFoundError(img)
            out.append(
                '<p class="figure"><img src="'
                + html.escape(img.as_uri(), quote=True)
                + '" width="560" alt="'
                + html.escape(m[1], quote=True)
                + '"></p>'
            )
            out.append('<p class="caption">' + html.escape(m[1]) + "</p>")
            continue

        if line.startswith("- "):
            flush_para()
            if list_tag != "ul":
                flush_list()
                out.append("<ul>")
                list_tag = "ul"
            out.append("<li>" + inline(line[2:], base) + "</li>")
            continue

        om = re.match(r"^\d+\.\s+(.*)$", line)
        if om:
            flush_para()
            if list_tag != "ol":
                flush_list()
                out.append("<ol>")
                list_tag = "ol"
            out.append("<li>" + inline(om.group(1), base) + "</li>")
            continue

        flush_list()
        para.append(line.strip())

    flush_para()
    flush_list()
    flush_table()
    return "\n".join(out)


def embed_and_fix_docx(docx_path: Path):
    with ZipFile(docx_path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    ET.register_namespace("", "http://schemas.openxmlformats.org/package/2006/relationships")
    rel = ET.fromstring(files["word/_rels/document.xml.rels"])
    doc = files["word/document.xml"].decode("utf-8")
    count = 0
    for r in rel:
        if r.get("Type", "").endswith("/image") and r.get("TargetMode") == "External":
            source = Path(unquote(urlparse(r.get("Target")).path))
            count += 1
            target = f"media/figure-{count:02d}.png"
            files["word/" + target] = source.read_bytes()
            doc = doc.replace('r:link="' + r.get("Id") + '"', 'r:embed="' + r.get("Id") + '"')
            r.set("Target", target)
            r.attrib.pop("TargetMode")
    files["word/_rels/document.xml.rels"] = ET.tostring(rel, encoding="utf-8", xml_declaration=True)
    types = files["[Content_Types].xml"].decode("utf-8")
    if 'Extension="png"' not in types:
        types = types.replace("</Types>", '<Default Extension="png" ContentType="image/png"/></Types>')
    files["[Content_Types].xml"] = types.encode("utf-8")

    # Fix aspect ratios
    dims = {}
    for r in rel:
        if r.get("Type", "").endswith("/image"):
            img_bytes = files["word/" + r.get("Target")]
            w, h = struct.unpack(">II", img_bytes[16:24])
            dims[r.get("Id")] = (w, h)

    def resize(m):
        block = m[0]
        rid = re.search(r'r:embed="([^"]+)"', block)[1]
        w, h = dims[rid]
        cx = 5400000
        cy = round(cx * h / w)
        block = re.sub(r'<wp:extent cx="[0-9]+" cy="[0-9]+"/>', f'<wp:extent cx="{cx}" cy="{cy}"/>', block)
        return re.sub(r'<a:ext cx="[0-9]+" cy="[0-9]+"/>', f'<a:ext cx="{cx}" cy="{cy}"/>', block)

    doc = re.sub(r"<w:drawing>.*?</w:drawing>", resize, doc)
    files["word/document.xml"] = doc.encode("utf-8")

    tmp = docx_path.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    tmp.replace(docx_path)
    print(f"Embedded {count} figures and verified {len(dims)} aspect ratios in {docx_path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", required=True)
    parser.add_argument("--out-stem", required=True)
    args = parser.parse_args()

    md_path = Path(args.markdown).resolve()
    out_dir = ROOT / "deliverables/week12"
    src_dir = ROOT / "docs/week12/source"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    css = """
    @page { size: A4; margin: 1.8cm 2cm; }
    body { font-family: "Liberation Sans", Arial, sans-serif; font-size: 10.5pt; line-height: 1.25; color: #000; background: #fff; }
    h1 { font-size: 15pt; color: #000; margin: 0 0 8pt; }
    h2 { font-size: 12.5pt; color: #000; margin: 14pt 0 6pt; page-break-after: avoid; }
    h3 { font-size: 11pt; color: #000; margin: 10pt 0 4pt; page-break-after: avoid; }
    p { margin: 0 0 7pt; }
    ul, ol { margin: 0 0 8pt; padding-left: 18pt; }
    li { margin-bottom: 4pt; }
    code, pre { font-family: "Liberation Mono", monospace; color: #000; }
    code { font-size: 9pt; }
    pre { font-size: 8.5pt; line-height: 1.15; white-space: pre-wrap; border: 1px solid #000; padding: 6pt; background: #fff; }
    table { width: 16.2cm; table-layout: fixed; border-collapse: collapse; margin: 8pt 0 10pt; font-size: 8.5pt; page-break-inside: avoid; }
    th, td { border: 1px solid #000; padding: 3.5pt 4pt; text-align: left; vertical-align: top; color: #000; background: #fff; }
    th { font-weight: bold; }
    .figure { text-align: center; margin: 10pt 0 3pt; page-break-inside: avoid; }
    .caption { text-align: center; font-size: 9pt; font-style: italic; margin: 0 0 10pt; color: #000; }
    img { width: 15.2cm; height: auto; }
    a { color: #000; text-decoration: underline; }
    hr { border: 0; border-top: 1px solid #000; margin: 10pt 0; }
    """

    body_html = render_markdown(md_path)
    html_path = src_dir / f"{args.out_stem}.html"
    html_path.write_text(
        f'<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">'
        f"<title>{html.escape(args.out_stem)}</title><style>{css}</style></head>"
        f"<body>{body_html}</body></html>",
        encoding="utf-8",
    )
    print(f"Wrote HTML: {html_path}")

    # Convert HTML -> DOCX via LibreOffice Writer (isolated profile)
    lo_profile = "file:///tmp/lo-week12-profile"
    subprocess.run(
        [
            "libreoffice",
            f"-env:UserInstallation={lo_profile}",
            "--headless",
            "--convert-to",
            "docx:Office Open XML Text",
            "--outdir",
            str(out_dir),
            str(html_path),
        ],
        check=True,
    )
    docx_path = out_dir / f"{args.out_stem}.docx"
    embed_and_fix_docx(docx_path)

    # Convert embedded DOCX -> source PDF -> strict grayscale PDF via Ghostscript
    subprocess.run(
        [
            "libreoffice",
            f"-env:UserInstallation={lo_profile}",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(src_dir),
            str(docx_path),
        ],
        check=True,
    )
    src_pdf = src_dir / f"{args.out_stem}.pdf"
    pdf_path = out_dir / f"{args.out_stem}.pdf"
    subprocess.run(
        [
            "gs",
            "-q",
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=pdfwrite",
            "-sColorConversionStrategy=Gray",
            "-dProcessColorModel=/DeviceGray",
            "-dOverrideICC",
            "-dAutoRotatePages=/None",
            f"-sOutputFile={pdf_path}",
            str(src_pdf),
        ],
        check=True,
    )
    print(f"Exported: {docx_path} and grayscale {pdf_path}")


if __name__ == "__main__":
    main()
