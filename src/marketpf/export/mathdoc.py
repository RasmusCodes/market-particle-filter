"""Render docs/math/*.md (Markdown with $inline$ and $$display$$ LaTeX) to HTML with MathML.

MathML is rendered natively by current browsers, so the terminal needs no JavaScript math library and the same
Markdown files render on GitHub.  The Markdown subset: headings, paragraphs, lists, fenced code, tables, bold,
italic, inline code and links.  Math is cut out before the Markdown pass so underscores and asterisks inside
formulas are never read as emphasis.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

try:
    from latex2mathml.converter import convert as _l2m
except ImportError:          # optional dependency: fall back to showing the LaTeX source
    _l2m = None


def tex(src: str, display: bool) -> str:
    src = src.strip()
    if _l2m is not None:
        try:
            return _l2m(src, display="block" if display else "inline")
        except Exception:  # noqa: BLE001 - an unsupported command must not break the page
            pass
    cls = "tex-block" if display else "tex-inline"
    return f'<code class="{cls}">{html.escape(src)}</code>'


def _inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", lambda m: f"<code>{m.group(1)}</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', s)
    return s


def render(md: str) -> str:
    out, keep = [], {}

    def stash(v: str) -> str:
        k = f"\x00{len(keep)}\x00"
        keep[k] = v
        return k

    # fenced code first, then display and inline math
    md = re.sub(r"```[a-z]*\n(.*?)```", lambda m: "\n" + stash(f"<pre><code>{html.escape(m.group(1))}</code></pre>") + "\n", md, flags=re.S)
    md = re.sub(r"\$\$(.+?)\$\$", lambda m: "\n" + stash(tex(m.group(1), True)) + "\n", md, flags=re.S)
    md = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", lambda m: stash(tex(m.group(1), False)), md)

    lines = md.split("\n")
    i, para, lst, ltype = 0, [], [], None

    def flush_para():
        if para:
            out.append("<p>" + _inline(" ".join(para)) + "</p>")
            para.clear()

    def flush_list():
        nonlocal ltype
        if lst:
            out.append(f"<{ltype}>" + "".join(f"<li>{_inline(x)}</li>" for x in lst) + f"</{ltype}>")
            lst.clear()
            ltype = None

    while i < len(lines):
        ln = lines[i].rstrip()
        st = ln.strip()
        if not st:
            flush_para(); flush_list(); i += 1; continue
        if st in keep and keep[st].startswith(("<pre", "<math", "<code class=\"tex-block")):
            flush_para(); flush_list(); out.append(st); i += 1; continue
        m = re.match(r"(#{1,4})\s+(.*)", st)
        if m:
            flush_para(); flush_list()
            lvl = min(len(m.group(1)) + 1, 5)
            text = m.group(2)
            slug = re.sub(r"[^a-z0-9]+", "-", re.sub(r"\x00\d+\x00", "", text).lower()).strip("-")
            out.append(f'<h{lvl} id="{slug}">{_inline(text)}</h{lvl}>')
            i += 1; continue
        if st.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-{2,}", lines[i + 1].strip()):
            flush_para(); flush_list()
            hdr = [c.strip() for c in st.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append('<table class="mpf-table"><thead><tr>' + "".join(f"<th>{_inline(h)}</th>" for h in hdr) +
                       "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rows) +
                       "</tbody></table>")
            continue
        m = re.match(r"([-*]|\d+\.)\s+(.*)", st)
        if m:
            flush_para()
            t = "ol" if m.group(1)[0].isdigit() else "ul"
            if ltype and ltype != t:
                flush_list()
            ltype = t
            lst.append(m.group(2))
            i += 1
            while i < len(lines) and lines[i].startswith(("  ", "\t")) and lines[i].strip() and not re.match(r"([-*]|\d+\.)\s", lines[i].strip()):
                lst[-1] += " " + lines[i].strip()
                i += 1
            continue
        flush_list()
        para.append(st)
        i += 1
    flush_para(); flush_list()
    s = "\n".join(out)
    for _ in range(3):                  # placeholders may sit inside other placeholders' surroundings
        for k, v in keep.items():
            s = s.replace(html.escape(k, quote=False), v).replace(k, v)
    return s


def render_dir(folder: Path) -> str:
    files = sorted(Path(folder).glob("*.md"))
    toc, parts = [], []
    for f in files:
        md = f.read_text(encoding="utf-8")
        m = re.search(r"^#\s+(.*)$", md, flags=re.M)
        title = m.group(1) if m else f.stem
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        toc.append(f'<li><a href="#{slug}">{html.escape(title)}</a></li>')
        parts.append(f'<article class="mpf-math-doc" data-source="docs/math/{f.name}">{render(md)}</article>')
    return ('<nav class="mpf-card"><h3>Contents</h3><ol class="mpf-toc">' + "".join(toc) + "</ol></nav>\n" + "\n".join(parts))
