"""Builds book/mini-llm-engine-book.pdf from book/chapters/*.md, notes/*.md and the real source code.

    uv run --no-project --with reportlab --with fonttools python book/build_book.py

Structure:
  Part I    the big picture        book/chapters/00-02
  Part II   phase by phase         notes/01-08 (+ "how this code looks today" boxes), chapters/12-13
  Part III  reference              chapters/14-16
  Appendix  code excerpts          extracted from engine/ and server/ with ast, so they match the code
"""
import ast
import re
from datetime import date
from pathlib import Path

from fontTools.ttLib import TTCollection, TTFont as FTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle, XPreformatted)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.lib.fonts import addMapping

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "book"
OUT = BOOK / "mini-llm-engine-book.pdf"

# ---------------------------------------------------------------------------
# Fonts (with glyph coverage, so no character ever renders as a black box)
# ---------------------------------------------------------------------------
SUP = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Body", SUP + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Body-Bold", SUP + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Body-Italic", SUP + "Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Body-BoldItalic", SUP + "Arial Bold Italic.ttf"))
pdfmetrics.registerFont(TTFont("Uni", SUP + "Arial Unicode.ttf"))
pdfmetrics.registerFont(TTFont("Mono", "/System/Library/Fonts/Menlo.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("Mono-Bold", "/System/Library/Fonts/Menlo.ttc", subfontIndex=1))
for fam, (n, b, i, bi) in {"Body": ("Body", "Body-Bold", "Body-Italic", "Body-BoldItalic"),
                           "Mono": ("Mono", "Mono-Bold", "Mono", "Mono-Bold")}.items():
    addMapping(fam, 0, 0, n); addMapping(fam, 1, 0, b); addMapping(fam, 0, 1, i); addMapping(fam, 1, 1, bi)

CMAP_BODY = set(FTFont(SUP + "Arial.ttf").getBestCmap())
CMAP_MONO = set(TTCollection("/System/Library/Fonts/Menlo.ttc").fonts[0].getBestCmap())
CMAP_UNI = set(FTFont(SUP + "Arial Unicode.ttf").getBestCmap())
EMOJI = {"✅": "✓", "🔥": "(fire)", "💥": "(collision)", "🌪": "(tornado)", "️": ""}


def fallback(text: str, cmap: set) -> str:
    """Characters the font lacks -> Arial Unicode, emoji -> words. Input must already be XML-escaped."""
    out = []
    for c in text:
        if c in EMOJI:
            c = EMOJI[c]
            if not c:
                continue
            if all(ord(x) in cmap for x in c):
                out.append(c)
                continue
        if ord(c) < 128 or ord(c) in cmap:
            out.append(c)
        elif ord(c) in CMAP_UNI:
            out.append(f'<font face="Uni">{c}</font>')
        else:
            out.append("?")
    return "".join(out)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
NAVY = colors.HexColor("#1F3A5F")
ACCENT = colors.HexColor("#2E6DA4")
CODE_BG = colors.HexColor("#F4F5F7")
CODE_FG = colors.HexColor("#8A2D4B")
NOTE_BG = colors.HexColor("#EAF2FB")
TODAY_BG = colors.HexColor("#FFF6E5")
GRID = colors.HexColor("#C9D3DF")

S = {
    "body": ParagraphStyle("body", fontName="Body", fontSize=10, leading=14.2, spaceAfter=6),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.4, leading=10.8),
    "cellh": ParagraphStyle("cellh", fontName="Body-Bold", fontSize=8.4, leading=10.8, textColor=colors.white),
    "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=22, leading=27, textColor=NAVY, spaceAfter=14),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=14.5, leading=19, textColor=NAVY,
                         spaceBefore=14, spaceAfter=6),
    "h3": ParagraphStyle("h3", fontName="Body-Bold", fontSize=11.5, leading=15, textColor=ACCENT,
                         spaceBefore=10, spaceAfter=4),
    "kicker": ParagraphStyle("kicker", fontName="Body-Bold", fontSize=10, leading=13, textColor=ACCENT,
                             spaceAfter=4),
    "part": ParagraphStyle("part", fontName="Body-Bold", fontSize=30, leading=36, textColor=NAVY,
                           alignment=TA_CENTER),
    "partsub": ParagraphStyle("partsub", fontName="Body", fontSize=12, leading=17, textColor=ACCENT,
                              alignment=TA_CENTER),
    "title": ParagraphStyle("title", fontName="Body-Bold", fontSize=30, leading=36, textColor=colors.white),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=14, leading=20,
                               textColor=colors.HexColor("#D6E4F5")),
    "small": ParagraphStyle("small", fontName="Body", fontSize=9, leading=12.5, textColor=colors.HexColor("#555555")),
}
PAGE_W, PAGE_H = A4
MARGIN = 21 * mm
TEXT_W = PAGE_W - 2 * MARGIN


# ---------------------------------------------------------------------------
# Inline markdown -> reportlab markup
# ---------------------------------------------------------------------------
def inline(text: str) -> str:
    codes = []

    def keep_code(m):
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", keep_code, text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)                  # links -> their text
    text = fallback(esc(text), CMAP_BODY)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\*\w])\*(?!\s)(.+?)(?<!\s)\*(?![\*\w])", r"<i>\1</i>", text)
    return re.sub(r"\x00(\d+)\x00",
                  lambda m: f'<font face="Mono" color="{CODE_FG.hexval().replace("0x", "#")}" size="88%">'
                            f'{fallback(esc(codes[int(m.group(1))]), CMAP_MONO)}</font>', text)


# reportlab doesn't understand size="88%": compute real sizes instead
def _sized(markup: str, base: float) -> str:
    return markup.replace('size="88%"', f'size="{base * 0.88:.1f}"')


def P(text: str, style="body") -> Paragraph:
    st = S[style]
    return Paragraph(_sized(inline(text), st.fontSize), st)


# ---------------------------------------------------------------------------
# Block-level flowables
# ---------------------------------------------------------------------------
class Heading(Paragraph):
    """A paragraph that also becomes a TOC entry and a PDF bookmark."""

    def __init__(self, markup, style, toc_level=None, toc_text=None, chapter=None):
        super().__init__(markup, style)
        self.toc_level, self.toc_text, self.chapter = toc_level, toc_text, chapter


def heading(text: str, level: int, toc_level=None, chapter=None, prefix="") -> Heading:
    style = {1: "h1", 2: "h2", 3: "h3"}.get(level, "h3")
    plain = re.sub(r"[`*]", "", re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text))
    markup = _sized(inline(text), S[style].fontSize)
    if prefix:
        markup = f'<font color="{ACCENT.hexval().replace("0x", "#")}">{esc(prefix)}</font>{markup}'
    return Heading(markup, S[style], toc_level, prefix + plain, chapter)


def code_block(code: str, bg=CODE_BG) -> list:
    lines = code.rstrip("\n").split("\n")
    avail = TEXT_W - 14
    maxlen = max((len(l) for l in lines), default=1)
    size = max(5.6, min(8.2, avail / (0.602 * max(maxlen, 1))))
    wrap_at = int(avail / (0.602 * size))
    wrapped = []
    for l in lines:
        while len(l) > wrap_at:
            wrapped.append(l[:wrap_at])
            l = "    " + l[wrap_at:]
        wrapped.append(l)
    style = ParagraphStyle("code", fontName="Mono", fontSize=size, leading=size * 1.28)
    out = []
    for start in range(0, len(wrapped), 70):                        # long excerpts: split across pages
        chunk = "\n".join(wrapped[start: start + 70])
        t = Table([[XPreformatted(fallback(esc(chunk), CMAP_MONO), style)]], colWidths=[TEXT_W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                               ("BOX", (0, 0), (-1, -1), 0.4, GRID),
                               ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        out += [t, Spacer(1, 7)]
    return out


def md_table(rows: list[str]) -> list:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]   # drop |---| rows
    ncol = max(len(r) for r in cells)
    cells = [r + [""] * (ncol - len(r)) for r in cells]
    def longest_word(i):                                      # a column must fit its longest word
        return max((len(w) for r in cells for w in re.sub(r"[`*]", "", r[i]).split()), default=1)
    weights = [max(min(max(len(re.sub(r"[`*]", "", r[i])) for r in cells), 55), min(longest_word(i), 22)) + 6
               for i in range(ncol)]
    widths = [TEXT_W * w / sum(weights) for w in weights]
    # Never narrower than the longest word as actually drawn (else "Phase" breaks into "Pha/se")
    min_w = [max(pdfmetrics.stringWidth(w, "Body-Bold", 8.4)
                 for r in cells for w in (re.sub(r"[`*]", "", r[i]).split() or [""])) + 12 for i in range(ncol)]
    min_w = [min(m, TEXT_W * 0.3) for m in min_w]
    for _ in range(3):
        short = [i for i in range(ncol) if widths[i] < min_w[i]]
        if not short:
            break
        need = sum(min_w[i] - widths[i] for i in short)
        rest = [i for i in range(ncol) if i not in short]
        for i in short:
            widths[i] = min_w[i]
        total_rest = sum(widths[i] for i in rest)
        for i in rest:
            widths[i] -= need * widths[i] / total_rest
    data = [[Paragraph(_sized(inline(c), 8.4), S["cellh" if ri == 0 else "cell"]) for c in r]
            for ri, r in enumerate(cells)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FB")]),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
    return [t, Spacer(1, 9)]


def callout(paragraph_texts: list[str], bg=NOTE_BG, edge=ACCENT) -> list:
    inner = [P(t) for t in paragraph_texts]
    t = Table([[inner]], colWidths=[TEXT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return [t, Spacer(1, 9)]


def md_to_flowables(md: str, chapter: str, toc_sections=True) -> list:
    """Markdown body (without the chapter's '# ' title) -> flowables."""
    out, para = [], []
    lines = md.split("\n")

    def flush():
        if para:
            out.append(P(" ".join(para)))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            flush()
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            out += code_block("\n".join(lines[i + 1: j]))
            i = j + 1
            continue
        if not s:
            flush(); i += 1; continue
        m = re.match(r"^(#{2,4})\s+(.*)", s)
        if m:
            flush()
            level = len(m.group(1))
            h = heading(m.group(2), level, toc_level=2 if (level == 2 and toc_sections) else None, chapter=chapter)
            out += [CondPageBreak(60 * mm if level == 2 else 35 * mm), h]
            i += 1
            continue
        if re.fullmatch(r"-{3,}", s):
            flush(); out.append(Spacer(1, 4)); i += 1; continue
        if s.startswith("|"):
            flush()
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            out += md_table(lines[i:j])
            i = j
            continue
        if s.startswith(">"):
            flush()
            j, buf, texts = i, [], []
            while j < len(lines) and lines[j].strip().startswith(">"):
                t = lines[j].strip()[1:].strip()
                if t:
                    buf.append(t)
                elif buf:
                    texts.append(" ".join(buf)); buf = []
                j += 1
            if buf:
                texts.append(" ".join(buf))
            out += callout(texts)
            i = j
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", line)
        if m:
            flush()
            items = []                                            # (indent, marker, text)
            j = i
            while j < len(lines):
                l = lines[j]
                mm_ = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", l)
                if mm_:
                    items.append([len(mm_.group(1)), mm_.group(2), mm_.group(3).strip()])
                elif l.strip() and items and (len(l) - len(l.lstrip())) > items[-1][0] and not l.strip().startswith(("|", "```")):
                    items[-1][2] += " " + l.strip()               # continuation line
                else:
                    break
                j += 1
            base = min(it[0] for it in items)
            for indent, marker, text in items:
                level = (indent - base) // 2 if indent > base else 0
                level = min(level, 3)
                st = ParagraphStyle("li", parent=S["body"], leftIndent=15 + 14 * level,
                                    bulletIndent=4 + 14 * level, spaceAfter=3)
                bullet = "•" if marker in "-*" else marker
                out.append(Paragraph(_sized(inline(text), 10), st, bulletText=bullet))
            out.append(Spacer(1, 4))
            i = j
            continue
        para.append(s)
        i += 1
    flush()
    return out


# ---------------------------------------------------------------------------
# Document template: TOC, bookmarks, header and footer
# ---------------------------------------------------------------------------
class BookDoc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=MARGIN + 4 * mm, bottomMargin=MARGIN,
                         title="mini-llm-engine: Building an LLM Inference Engine from Scratch",
                         author="mini-llm-engine project", subject="LLM inference engine on Apple Silicon (MLX)")
        frame = Frame(MARGIN, MARGIN, TEXT_W, PAGE_H - 2 * MARGIN - 4 * mm, id="f", leftPadding=0,
                      rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate("cover", [frame], onPage=self._cover),
                               PageTemplate("plain", [frame]),
                               PageTemplate("body", [frame], onPageEnd=self._decorate)])
        self.current_chapter = ""
        self._bm = 0

    def beforeDocument(self):
        # multiBuild lays the book out several times until page numbers settle:
        # bookmark keys must be the same in every pass or the TOC never stabilises.
        self._bm = 0
        self.current_chapter = ""

    def afterFlowable(self, f):
        if isinstance(f, Heading):
            if f.chapter is not None and f.toc_level == 1:
                self.current_chapter = f.chapter
            if f.toc_level is not None:
                key = f"bm{self._bm}"
                self._bm += 1
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(f.toc_text, key, level=f.toc_level, closed=f.toc_level >= 1)
                self.notify("TOCEntry", (f.toc_level, f.toc_text, self.page, key))

    def _decorate(self, canv, doc):
        canv.saveState()
        canv.setStrokeColor(GRID)
        canv.setLineWidth(0.5)
        canv.line(MARGIN, PAGE_H - MARGIN + 1 * mm, PAGE_W - MARGIN, PAGE_H - MARGIN + 1 * mm)
        canv.setFont("Body", 8)
        canv.setFillColor(colors.HexColor("#6B7A8C"))
        canv.drawString(MARGIN, PAGE_H - MARGIN + 2.6 * mm, "mini-llm-engine")
        title = self.current_chapter
        if len(title) > 80:
            title = title[:77] + "..."
        canv.drawRightString(PAGE_W - MARGIN, PAGE_H - MARGIN + 2.6 * mm, title)
        canv.drawCentredString(PAGE_W / 2, MARGIN - 9 * mm, str(doc.page))
        canv.restoreState()

    @staticmethod
    def _cover(canv, doc):
        canv.saveState()
        canv.setFillColor(NAVY)
        canv.rect(0, PAGE_H * 0.42, PAGE_W, PAGE_H * 0.58, stroke=0, fill=1)
        canv.setFillColor(ACCENT)
        canv.rect(0, PAGE_H * 0.42 - 5, PAGE_W, 5, stroke=0, fill=1)
        canv.restoreState()


# ---------------------------------------------------------------------------
# Content assembly
# ---------------------------------------------------------------------------
TODAY = {
    "01-model.md": [
        "**How this code looks today.** `load_model()` builds `Llama(args, fast=True)` by default: RMSNorm, RoPE and "
        "attention run as MLX fused kernels (Phase 4), and the fused path matches mlx-lm's logits exactly (diff 0.0000). "
        "The hand-written ops described in this chapter remain as `fast=False`, the readable reference, and "
        "`bench/check_logits.py` tests both paths.",
        "GQA no longer uses `mx.repeat`. Phase 3 regrouped the queries as 8 groups × 4 and used broadcasting, and the "
        "fused attention and our PagedAttention kernel handle GQA natively. The attention core now lives in `_attend()`.",
        "The model has three forward passes: `__call__` (one sequence with a `KVCache`, Phase 3), `forward_batch` "
        "(many sequences, Phase 5) and `forward_paged` (block pool, Phase 6). The tied output layer uses "
        "`embed_tokens.as_linear(h)` so it also works in 4-bit (Phase 9).",
    ],
    "02-sampling.md": [
        "**How this code looks today.** `sampler.py` is unchanged. `Engine.generate_tokens()` now uses the KV cache "
        "(prefill once, then one token per step; Phase 3) and async decode (Phase 4). The batched `LLMEngine` "
        "(Phase 5) samples each request with its own `SamplingParams` and its own random key, split the same way, so a "
        "seeded request gives the same text batched or alone.",
    ],
    "03-kv-cache.md": [
        "**How this code looks today.** `KVCache` is still used by the single-request `Engine` and by "
        "`LLMEngine(paged=False)`. The batched engine and the server use the paged block pool from Phase 6 instead. "
        "In `Attention`, the score/softmax part moved into `_attend()`, so the fused, batched and paged paths share it.",
    ],
    "04-benchmark.md": [
        "**How this code looks today.** Everything found in this chapter is in the engine: `fast=True` is the default "
        "and `Engine` decodes asynchronously. `bench/benchmark.py` measures single requests. Multi-request "
        "benchmarks live in `benchmark_batch.py`, `benchmark_prefix.py` and `load_test.py` (later chapters).",
    ],
    "05-continuous-batching.md": [
        "**How this code looks today.** Phase 6 rewrote the scheduler around one idea: a request is \"tokens fed so far "
        "(`num_cached`) out of prompt + output so far\". The states became WAITING / RUNNING / FINISHED (no separate "
        "PREFILL / DECODE), which made preemption simple. Admission is decided by free memory blocks, and "
        "`max_num_seqs` now defaults to 32.",
        "The per-request attention loop described here is still how `forward_batch` works (`paged=False`). The "
        "default paged path runs decode attention for all requests in one call of our Metal kernel.",
    ],
    "06-paged-kv-cache.md": [
        "**How this code looks today.** The kernel was generalised from head_dim 64 to any multiple of 32 for "
        "Llama 3.1 8B (Phase 9). Each thread owns head_dim/32 dimensions. `PrefixCachingAllocator` (Phase 7) extends "
        "`BlockAllocator` with reference counts, hashes and LRU eviction, and is the default.",
    ],
    "07-prefix-caching.md": [
        "**How this code looks today.** The server reports reused tokens to clients as "
        "`usage.prompt_tokens_details.cached_tokens`, the same field OpenAI uses, and `/metrics` shows the live hit "
        "rate (Phase 8).",
    ],
}


def chapter_from_md(md: str, number: str, today: list | None = None) -> list:
    md = md.strip("\n")
    m = re.match(r"#\s+(.*)\n", md)
    title, body = m.group(1).strip(), md[m.end():]
    out = [NextPageTemplate("body"), PageBreak()]
    if number:
        out.append(Paragraph(f"CHAPTER {number}", S["kicker"]))
    out.append(heading(title, 1, toc_level=1, chapter=(f"{number}. " if number else "") + re.sub(r"[`*]", "", title),
                       prefix=f"{number}  " if False else ""))
    out[-1].toc_text = (f"{number}. " if number else "") + re.sub(r"[`*]", "", title)
    out += md_to_flowables(body, out[-1].chapter)
    if today:
        out.append(Spacer(1, 4))
        out += callout(today, bg=TODAY_BG, edge=colors.HexColor("#E0A030"))
    return out


def part_page(title: str, subtitle: str) -> list:
    h = Heading(fallback(esc(title), CMAP_BODY), S["part"], toc_level=0, toc_text=title, chapter=title)
    return [NextPageTemplate("plain"), PageBreak(), Spacer(1, 85 * mm), h, Spacer(1, 6 * mm),
            Paragraph(fallback(esc(subtitle), CMAP_BODY), S["partsub"])]


def code_appendix() -> list:
    def src(path, name):
        tree = ast.parse((ROOT / path).read_text())
        text = (ROOT / path).read_text()
        parts = name.split(".")
        nodes = tree.body
        node = None
        for p in parts:
            node = next(n for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == p)
            nodes = getattr(node, "body", [])
        seg = ast.get_source_segment(text, node)
        indent = node.col_offset
        return "\n".join(l[indent:] if l[:indent].strip() == "" else l for l in seg.split("\n"))

    def metal_source():
        tree = ast.parse((ROOT / "engine/paged_attention.py").read_text())
        for n in tree.body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_SOURCE":
                return n.value.value.strip("\n")

    items = [
        ("engine/model.py", "RMSNorm.__call__", "RMSNorm: the fused and the hand-written versions side by side."),
        ("engine/model.py", "apply_rope", "RoPE for one sequence (the offset is the number of cached tokens)."),
        ("engine/model.py", "Attention.__call__", "Single-sequence attention with the KV cache (Phases 1 and 3)."),
        ("engine/model.py", "Attention._attend", "The attention core: fused kernel, or the hand-written GQA math."),
        ("engine/model.py", "Attention.forward_paged", "Paged attention for a flattened batch (Phase 6)."),
        ("engine/model.py", "Llama.forward_paged", "The full model on the block pool."),
        ("engine/sampler.py", "apply_top_p", "Top-p (nucleus) filtering, including the scatter back to vocabulary order."),
        ("engine/sampler.py", "sample", "The sampling pipeline."),
        ("engine/kv_cache.py", "KVCache.update", "The single-request cache: grow in 256-token chunks (Phase 3)."),
        ("engine/kv_cache.py", "build_paged_metadata", "Per-step metadata for paged attention, shared by all layers."),
        ("engine/kv_cache.py", "PrefixCachingAllocator", "Reference counts, hash lookup and LRU eviction (Phase 7)."),
        (None, "metal", "Our PagedAttention decode kernel, in Metal (engine/paged_attention.py)."),
        ("engine/scheduler.py", "Scheduler.schedule", "One scheduling decision: decode, prefill, admit (Phases 5 and 6)."),
        ("engine/scheduler.py", "Scheduler._preempt", "Recompute preemption."),
        ("engine/scheduler.py", "Scheduler.on_admit", "Prefix-cache lookup on admission."),
        ("engine/engine.py", "Engine.generate_tokens", "Single-request generation with async decode (Phase 4)."),
        ("engine/engine.py", "LLMEngine.step", "One continuous-batching step."),
        ("server/api.py", "EngineThread._run", "The server's engine thread."),
        ("server/api.py", "Detokenizer", "Incremental detokenization for streaming."),
    ]
    out = [NextPageTemplate("body"), PageBreak(), Paragraph("APPENDIX A", S["kicker"])]
    h = heading("Code excerpts", 1, toc_level=1, chapter="Appendix A. Code excerpts")
    h.toc_text = "Appendix A. Code excerpts"
    out += [h, P("These excerpts are extracted automatically from the source files every time the book is built, "
                 "so they always match the code. The comments in the code are part of the explanation.")]
    for path, name, why in items:
        code = metal_source() if path is None else src(path, name)
        label = "engine/paged_attention.py  ·  _SOURCE (Metal)" if path is None else f"{path}  ·  {name}"
        hh = heading(label.replace("_", "\\_") if False else label, 3, chapter="Appendix A. Code excerpts")
        out += [CondPageBreak(40 * mm), hh, P(why)]
        out += code_block(code)
    return out


def build():
    story = []
    # cover
    story += [Spacer(1, 52 * mm),
              Paragraph("mini-llm-engine", S["title"]),
              Spacer(1, 4 * mm),
              Paragraph("Building an LLM inference engine from scratch", S["subtitle"]),
              Paragraph("KV cache · continuous batching · paged attention · prefix caching · OpenAI-compatible server",
                        ParagraphStyle("c2", parent=S["subtitle"], fontSize=11, leading=15)),
              Spacer(1, 70 * mm),
              Paragraph("What was built, how it works, and why each piece exists, explained phase by phase, "
                        "with the tests that prove it and the numbers that measure it.",
                        ParagraphStyle("c3", parent=S["body"], fontSize=11.5, leading=16)),
              Spacer(1, 8 * mm),
              Paragraph(f"Llama 3.2 1B on a MacBook Air M4 with Apple MLX  ·  {date.today():%B %Y}", S["small"])]
    # contents
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle("t0", fontName="Body-Bold", fontSize=11.5, leading=15, textColor=NAVY, spaceBefore=9),
        ParagraphStyle("t1", fontName="Body-Bold", fontSize=9.8, leading=13, leftIndent=12, spaceBefore=3),
        ParagraphStyle("t2", fontName="Body", fontSize=8.6, leading=11, leftIndent=26, textColor=colors.HexColor("#444444")),
    ]
    story += [NextPageTemplate("plain"), PageBreak(), Paragraph("Contents", S["h1"]), toc]

    chapters = sorted((BOOK / "chapters").glob("*.md"))
    ch = {p.name[:2]: p.read_text() for p in chapters}
    n = 0

    def nxt():
        nonlocal n
        n += 1
        return str(n)

    story += part_page("Part I  ·  The big picture", "What an inference engine does, where the time goes, and how this one is organised")
    story += chapter_from_md(ch["00"], "")                      # preface, unnumbered
    story += chapter_from_md(ch["01"], nxt())
    story += chapter_from_md(ch["02"], nxt())

    story += part_page("Part II  ·  Building it, phase by phase", "Each chapter: the problem, the idea, the code, the proof, the numbers, the lessons")
    for f in sorted((ROOT / "notes").glob("0[1-8]-*.md")):
        md = f.read_text()
        if f.name == "01-model.md":                              # drop the pasted test log at the end
            md = re.split(r"\n\s+## Notes\s*\n", md)[0]
        story += chapter_from_md(md, nxt(), TODAY.get(f.name))
    story += chapter_from_md(ch["12"], nxt())
    story += chapter_from_md(ch["13"], nxt())

    story += part_page("Part III  ·  Reference", "Lessons, commands, vocabulary, and the code itself")
    story += chapter_from_md(ch["14"], nxt())
    story += chapter_from_md(ch["15"], nxt())
    story += chapter_from_md(ch["16"], nxt())
    story += code_appendix()

    doc = BookDoc(OUT)
    doc.multiBuild(story)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {doc.page} pages)")


if __name__ == "__main__":
    build()
