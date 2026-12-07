"""Convert Paper.tex into an editable Word file, TemporalGraphNetwork(Paper).docx.

Handles only the LaTeX subset Paper.tex uses. Numbers for sections, figures, tables,
equations and references come from a real LaTeX build (Paper.aux / Paper.bbl), so they
match the PDF. Display equations and TikZ figures are rendered to PNG with tectonic.

Needs: tectonic on PATH, python-docx, pymupdf.
Usage (from conference_paper_2/):
    tectonic Paper.tex --keep-intermediates --outdir BUILD
    python scripts/tex_to_docx.py BUILD
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parents[1]
BUILD = Path(sys.argv[1]).resolve()
OUT = HERE / "TemporalGraphNetwork(Paper).docx"
TMP = Path(tempfile.mkdtemp(prefix="tex2docx_"))
FONT, BODY = "Times New Roman", Pt(10)

tex = (HERE / "Paper.tex").read_text()
aux = (BUILD / "Paper.aux").read_text()
bbl = (BUILD / "Paper.bbl").read_text()
LABELS = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))
BIBKEYS = re.findall(r"\\bibitem\{([^}]+)\}", bbl)
CITE = {k: i + 1 for i, k in enumerate(BIBKEYS)}

# ---------------------------------------------------------------- text conversion
ACCENTS = {r'\v{s}': 'š', r'\"a': 'ä', r'\"o': 'ö', r'\"u': 'ü', r"\'e": 'é', r"\'a": 'á', r'\`e': 'è'}
SYM = {
    r'\Delta': 'Δ', r'\Phi': 'Φ', r'\alpha': 'α', r'\gamma': 'γ', r'\lambda': 'λ', r'\rho': 'ρ',
    r'\tau': 'τ', r'\omega': 'ω', r'\sigma': 'σ', r'\pm': '±', r'\ge': '≥', r'\le': '≤', r'\in': '∈',
    r'\to': '→', r'\times': '×', r'\propto': '∝', r'\setminus': '∖', r'\dots': '…', r'\ldots': '…',
    r'\cos': 'cos', r'\sin': 'sin', r'\infty': '∞', r'\odot': '⊙', r'\|': '‖',
}
MATHFONT = {('mathbb', 'R'): 'ℝ', ('mathcal', 'G'): '𝒢', ('mathcal', 'H'): 'ℋ', ('mathcal', 'N'): '𝒩',
            ('boldsymbol', r'\omega'): '𝛚', ('mathbf', 'M'): '𝐌'}


def group(s, i):
    """Return (content, end) of the brace group starting at s[i] == '{'."""
    assert s[i] == '{', s[i:i + 30]
    depth = 0
    for j in range(i, len(s)):
        depth += {'{': 1, '}': -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces: " + s[i:i + 40])


def math_runs(m):
    """TeX inline math -> list of (text, 'sub'|'sup'|None)."""
    for (font, ch), u in MATHFONT.items():
        m = m.replace(f'\\{font}{{{ch}}}', u)
    for k in sorted(SYM, key=len, reverse=True):  # before \text{} removal, which would glue \Delta\text{F1}
        m = re.sub(re.escape(k) + r'(?![a-zA-Z])', SYM[k], m)
    m = re.sub(r'\\text\{([^}]*)\}', r'\1', m)
    m = re.sub(r'Δ\s+', 'Δ', m)
    m = m.replace(r'\!', '').replace(r'\,', ' ').replace('{,}', ',').replace(r'\{', '{').replace(r'\}', '}')
    m = re.sub(r'\s*([=<>≤≥∈→±∝×])\s*', r' \1 ', m).strip()
    m = m.replace('{ ', '{').replace(' }', '}')
    runs, buf, i = [], '', 0
    while i < len(m):
        c = m[i]
        if c in '_^':
            runs.append((buf, None)); buf = ''
            if m[i + 1] == '{':
                body, i = group(m, i + 1)
            else:
                body, i = m[i + 1], i + 2
            runs.append((body.replace('{', '').replace('}', ''), 'sub' if c == '_' else 'sup'))
            continue
        if c not in '{}':
            buf += c
        i += 1
    runs.append((buf, None))
    out = [(t.replace('  ', ' '), v) for t, v in runs if t]
    assert not any('\\' in t for t, _ in out), f"unconverted math: {m}"
    return out


def resolve_refs(s):
    s = re.sub(r'\\ref\{([^}]+)\}', lambda r: LABELS[r.group(1)], s)
    return re.sub(r'\\cite\{([^}]+)\}', lambda r: '[' + ','.join(
        str(CITE[k.strip()]) for k in r.group(1).split(',')) + ']', s)


def tex_runs(s):
    """LaTeX paragraph -> list of (text, style dict)."""
    s = resolve_refs(' '.join(s.split()))
    for k, v in ACCENTS.items():
        s = s.replace('{' + k + '}', v).replace(k, v)
    s = (s.replace('~', ' ').replace('---', '—').replace('--', '–').replace(r'\%', '%').replace(r'\&', '&')
         .replace(r'\_', '_').replace(r'\\', ' ').replace(r'\ ', ' ').replace(r'\,', ' ').replace('``', '“').replace("''", '”')
         .replace(r'\noindent', ''))
    out, i, buf = [], 0, ''

    def flush(style=None):
        nonlocal buf
        if buf:
            out.append((buf, style or {}))
        buf = ''

    while i < len(s):
        if s[i] == '$':
            flush()
            j = s.index('$', i + 1)
            for t, v in math_runs(s[i + 1:j]):
                out.append((t, {'vert': v, 'italic': len(t.strip()) == 1 and t.strip().isalpha()}))
            i = j + 1
            continue
        mcmd = re.match(r'\\(textbf|emph|textsf|texttt|textit|em)\{', s[i:])
        if mcmd:
            flush()
            body, end = group(s, i + len(mcmd.group(0)) - 1)
            style = {'textbf': {'bold': True}, 'emph': {'italic': True}, 'textit': {'italic': True},
                     'em': {'italic': True}, 'textsf': {}, 'texttt': {'mono': True}}[mcmd.group(1)]
            for t, st in tex_runs(body):
                out.append((t, {**st, **style}))
            i = end
            continue
        if s[i] in '{}':
            i += 1
            continue
        buf += s[i]
        i += 1
    flush()
    text = ''.join(t for t, _ in out)
    assert '\\' not in text and '$' not in text, f"unconverted LaTeX: {text[:200]}"
    return out


def add_runs(p, runs, size=BODY):
    for t, st in runs:
        r = p.add_run(t)
        r.font.name, r.font.size = FONT, size
        r.bold, r.italic = st.get('bold'), st.get('italic')
        if st.get('mono'):
            r.font.name = 'Courier New'
        if st.get('vert') == 'sub':
            r.font.subscript = True
        if st.get('vert') == 'sup':
            r.font.superscript = True


# ---------------------------------------------------------------- rendering
PREAMBLE = (r"\usepackage{amsmath,amssymb,tikz}\usetikzlibrary{arrows.meta,positioning,fit}")


def render(body, name, display=False):
    src = (r"\documentclass[border=2pt" + (",varwidth=15cm" if display else "") + "]{standalone}"
           + PREAMBLE + r"\begin{document}" + body + r"\end{document}")
    f = TMP / f"{name}.tex"
    f.write_text(src)
    subprocess.run(["tectonic", "--chatter", "minimal", str(f), "--outdir", str(TMP)], check=True, capture_output=True)
    return pdf_png(TMP / f"{name}.pdf", name)


def pdf_png(pdf, name):
    page = pymupdf.open(pdf)[0]
    png = TMP / f"{name}.png"
    page.get_pixmap(dpi=300).save(png)
    return png, page.rect.width / 72  # natural width in inches


# ---------------------------------------------------------------- document
doc = Document(str(OUT)) if OUT.exists() else Document()
body_el = doc.element.body
for el in list(body_el):
    if el.tag != qn('w:sectPr'):
        body_el.remove(el)
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
    setattr(sec, side, Inches(1))
TEXT_W = 6.5


def para(runs=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=6, size=BODY, indent=None):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), 1.0
    if indent is not None:
        pf.left_indent, pf.first_line_indent = Inches(indent), Inches(-0.2)
    if runs:
        add_runs(p, runs, size)
    return p


def heading(text, size, before=12):
    p = para(tex_runs(text), align=WD_ALIGN_PARAGRAPH.LEFT, before=before, after=6, size=size)
    for r in p.runs:
        r.bold = True
    p.paragraph_format.keep_with_next = True


def picture(png, width_in, caption_runs, above=False):
    if above:
        para(caption_runs, align=WD_ALIGN_PARAGRAPH.LEFT, size=Pt(9))
    p = para(align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=6)
    p.add_run().add_picture(str(png), width=Inches(min(width_in, TEXT_W)))
    if not above:
        para(caption_runs, align=WD_ALIGN_PARAGRAPH.LEFT, after=10, size=Pt(9))


def border(cell, edge, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn('w:tcBorders'))
    if b is None:
        b = OxmlElement('w:tcBorders'); tcPr.append(b)
    e = OxmlElement(f'w:{edge}')
    e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:color'), '000000')
    b.append(e)


def split_cells(row):
    cells, depth, cur = [], 0, ''
    for ch in row:
        depth += {'{': 1, '}': -1}.get(ch, 0)
        if ch == '&' and depth == 0 and not cur.endswith('\\'):
            cells.append(cur); cur = ''
        else:
            cur += ch
    return cells + [cur]


def table(tabular):
    rules, rows = [], []
    for raw in re.split(r'\\\\', tabular):
        raw = raw.strip()
        while raw.startswith(('\\toprule', '\\midrule', '\\bottomrule')):
            kind = re.match(r'\\(toprule|midrule|bottomrule)', raw).group(1)
            rules.append((len(rows), kind))
            raw = raw[len(kind) + 1:].strip()
        if raw:
            rows.append(split_cells(raw))
    ncol = max(sum(int(re.match(r'\s*\\multicolumn\{(\d+)\}', c).group(1)) if '\\multicolumn' in c else 1
                   for c in r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(rows):
        ci = 0
        for c in row:
            span = 1
            m = re.match(r'\s*\\multicolumn\{(\d+)\}', c)
            if m:
                span = int(m.group(1))
                _, spec_end = group(c, m.end())  # column spec may hold braces, e.g. {@{}l}
                c, _ = group(c, spec_end)
            cell = t.cell(ri, ci)
            if span > 1:
                cell = cell.merge(t.cell(ri, ci + span - 1))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, tex_runs(c.strip()), Pt(9))
            ci += span
    for at, kind in rules:
        edge, r = ('top', at) if at < len(rows) else ('bottom', len(rows) - 1)
        for cell in t.rows[r].cells:
            border(cell, edge, 12 if kind != 'midrule' else 6)
    para(after=4)


# ---------------------------------------------------------------- walk the LaTeX
body = tex[tex.index(r'\maketitle') + len(r'\maketitle'):tex.index(r'\bibliographystyle')]
body = re.sub(r'(?m)^\s*%.*$', '', body)
title = group(tex, tex.index(r'\title{') + 6)[0]
names = [a.strip() for a in group(tex, tex.index(r'\author{') + 7)[0].split(r'\and')]
authors = ', '.join(names[:-1]) + ', and ' + names[-1] if len(names) > 2 else ' and '.join(names)  # as svproc prints it
inst = group(tex, tex.index(r'\institute{') + 10)[0]
emails = [group(inst, m.end() - 1)[0].strip() for m in re.finditer(r'\\email\{', inst)]
inst = inst[:inst.index(r'\email')]

lines = [x for x in title.split(r'\\') if x.strip()]
for k, line in enumerate(lines):  # keep the PDF's title line breaks
    p = para(tex_runs(line), align=WD_ALIGN_PARAGRAPH.CENTER, after=12 if k == len(lines) - 1 else 0, size=Pt(14))
    for r in p.runs:
        r.bold = True
para(tex_runs(authors), align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
for line in [x for x in inst.split(r'\\') if x.strip()]:
    para(tex_runs(line), align=WD_ALIGN_PARAGRAPH.CENTER, after=0, size=Pt(9))
for k, e in enumerate(emails):
    para([(e, {})], align=WD_ALIGN_PARAGRAPH.CENTER, after=14 if k == len(emails) - 1 else 0, size=Pt(9))

counters = [0, 0]
eqno, tikz_no = 0, 0
pos = 0
blocks = re.split(r'(\\begin\{(?:abstract|itemize|enumerate|table|figure|equation|align)\}.*?\\end\{(?:abstract|itemize|enumerate|table|figure|equation|align)\}'
                  r'|\\(?:sub)?section\{[^}]*\}(?:\\label\{[^}]*\})?)', body, flags=re.S)
for blk in blocks:
    if not blk or not blk.strip():
        continue
    if blk.startswith(r'\begin{abstract}'):
        inner = blk[len(r'\begin{abstract}'):blk.index(r'\end{abstract}')]
        kw = group(inner, inner.index(r'\keywords{') + 9)[0]
        p = para([('Abstract. ', {'bold': True})] + tex_runs(inner[:inner.index(r'\keywords')]), size=Pt(9))
        p.paragraph_format.left_indent = p.paragraph_format.right_indent = Inches(0.4)
        p = para([('Keywords: ', {'bold': True})] + tex_runs(kw), size=Pt(9), after=12)
        p.paragraph_format.left_indent = p.paragraph_format.right_indent = Inches(0.4)
    elif blk.startswith(r'\section'):
        counters = [counters[0] + 1, 0]
        heading(f"{counters[0]} " + group(blk, blk.index('{'))[0], Pt(12), before=14)
    elif blk.startswith(r'\subsection'):
        counters[1] += 1
        heading(f"{counters[0]}.{counters[1]} " + group(blk, blk.index('{'))[0], Pt(10))
    elif blk.startswith((r'\begin{itemize}', r'\begin{enumerate}')):
        numbered = blk.startswith(r'\begin{enumerate}')
        inner = re.sub(r'\\(begin|end)\{(itemize|enumerate)\}(\[[^\]]*\])?', '', blk)
        for n, item in enumerate([x for x in inner.split(r'\item') if x.strip()], 1):
            para([((f"{n}. " if numbered else "– "), {})] + tex_runs(item), indent=0.3, after=3)
    elif blk.startswith((r'\begin{equation}', r'\begin{align}')):
        env = 'equation' if blk.startswith(r'\begin{equation}') else 'align'
        inner = re.sub(r'\\label\{[^}]*\}', '', blk[len(env) + 8:blk.index(r'\end{' + env + '}')])
        for eq in [x for x in inner.split(r'\\') if x.strip()]:  # align: one numbered line per row
            eqno += 1
            png, w = render(r'$\displaystyle ' + eq.replace('&', '').strip() + '$', f'eq{eqno}')
            p = para(align=WD_ALIGN_PARAGRAPH.LEFT, before=4, after=4)
            ts = p.paragraph_format.tab_stops
            ts.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
            ts.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run('\t').add_picture(str(png), width=Inches(w))
            add_runs(p, [(f'\t({eqno})', {})])
    elif blk.startswith(r'\begin{table}'):
        cap = group(blk, blk.index(r'\caption{') + 8)[0]
        num = LABELS[re.search(r'\\label\{([^}]+)\}', blk).group(1)]
        para([(f'Table {num}. ', {'bold': True})] + tex_runs(cap), align=WD_ALIGN_PARAGRAPH.LEFT, size=Pt(9), before=6)
        tab = re.search(r'\\begin\{tabular\}\{[^\n]*?\}\n(.*?)\\end\{tabular\}', blk, flags=re.S).group(1)
        table(tab)
    elif blk.startswith(r'\begin{figure}'):
        cap = group(blk, blk.index(r'\caption{') + 8)[0]
        num = LABELS[re.search(r'\\label\{([^}]+)\}', blk).group(1)]
        caprun = [(f'Fig. {num}. ', {'bold': True})] + tex_runs(cap)
        if r'\begin{tikzpicture}' in blk:
            tikz_no += 1
            tz = blk[blk.index(r'\begin{tikzpicture}'):blk.index(r'\end{tikzpicture}') + len(r'\end{tikzpicture}')]
            png, w = render(resolve_refs(tz).replace('~', ' '), f'tikz{tikz_no}')
            picture(png, min(w, 5.8), caprun)
        else:
            f = re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', blk).group(1)
            png, w = pdf_png(HERE / f, Path(f).stem)
            picture(png, 5.2, caprun)
    else:
        for chunk in re.split(r'\n\s*\n', blk):
            chunk = chunk.strip()
            if not chunk:
                continue
            m = re.match(r'\\paragraph\{([^}]*)\}(\\label\{[^}]*\})?', chunk)
            if m:
                runs = [(m.group(1) + ' ', {'bold': True})] + tex_runs(chunk[m.end():])
            else:
                runs = tex_runs(chunk)
            para(runs)

# references from the real BibTeX output
heading("References", Pt(12), before=14)
for n, entry in enumerate(re.split(r'\\bibitem\{[^}]+\}', bbl[bbl.index(r'\bibitem'):])[1:], 1):
    e = entry.replace(r'\end{thebibliography}', '').replace(r'\newblock', '')
    e = re.sub(r'\\(textbf|emph|em|url|doi)\b', '', e).replace('doi: ', 'doi: ')
    para([(f'{n}. ', {})] + [(t, {**s, 'italic': False}) for t, s in tex_runs(e)], align=WD_ALIGN_PARAGRAPH.LEFT,
         size=Pt(9), after=3, indent=0.3)

assert eqno == max(int(v) for k, v in LABELS.items() if k.startswith('eq:')), "equation count differs from LaTeX build"
doc.core_properties.title = re.sub(r'\s+', ' ', title)
doc.save(OUT)
print(f"wrote {OUT.name}: {eqno} equations, {tikz_no} TikZ figures, {len(doc.tables)} tables, {len(BIBKEYS)} references")
