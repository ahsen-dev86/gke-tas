"""Version 3: the same paper as the IEEE Access version (same text, tables, figures, references and bios), in a
simple single-column layout without the journal's logo, running head or publication placeholders.

    python manuscript/v3/build_v3.py

Built from the IEEE Access builder (manuscript/v2/ieee/build_ieee.py) with one column throughout.

Takes the text, tables and figures of manuscript v2 (build_revision_v2.py) and lays them out with the template's
own styles: title block, ABSTRACT and INDEX TERMS, numbered H1/H2 headings, PARA / PARA_Indent body text,
"FIGURE n." captions, "TABLE n" titles above tables, numbered references, and author biographies with photos.
Wide figures and tables span both columns through continuous section breaks, as in the template.
"""
import copy
import io
import re
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt
from PIL import Image

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "v2"
TEMPLATE = V2 / "IEEE-Access-Template-2024.docx"
TITLE = "What Recaptioning Forgets: Separating Style from Knowledge Loss in Vision-Language Training Data"
OUT = HERE / "What Recaptioning Forgets - Separating Style from Knowledge Loss in Vision-Language Training Data v3.docx"
RUNNING_HEAD = "S. Ahmed et al.: What Recaptioning Forgets"
YEAR = "2026"

# ------------------------------------------------------------------ the v2 content (text blocks, refs, tables)
src = (V2 / "build_revision_v2.py").read_text(encoding="utf-8")
head = src[:src.index("# ------------------------------------------------------------------------------------------------ the doc")]
G = {"__file__": str(V2 / "build_revision_v2.py"), "__name__": "v2content"}
exec(compile(head, "build_revision_v2.py", "exec"), G)
B, REFS, TABLE1, num, order, cite = G["B"], G["REFS"], G["TABLE1"], G["num"], G["order"], G["cite"]
SRC = G["SRC"]
RFIG = G["RFIG"]

# ------------------------------------------------------------------ IEEE version only: more references, a shorter Table I
REFS.update({
    "align": 'C. Jia *et al.*, “Scaling up visual and vision-language representation learning with noisy text supervision,” in *Proc. 38th Int. Conf. Mach. Learn. (ICML)*, 2021, pp. 4904–4916.',
    "laion": 'C. Schuhmann *et al.*, “LAION-5B: An open large-scale dataset for training next generation image-text models,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, Datasets and Benchmarks Track, 2022.',
    "cc3m": 'P. Sharma, N. Ding, S. Goodman, and R. Soricut, “Conceptual captions: A cleaned, hypernymed, image alt-text dataset for automatic image captioning,” in *Proc. 56th Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2018, pp. 2556–2565.',
    "blip": 'J. Li, D. Li, C. Xiong, and S. C. H. Hoi, “BLIP: Bootstrapping language-image pre-training for unified vision-language understanding and generation,” in *Proc. 39th Int. Conf. Mach. Learn. (ICML)*, 2022, pp. 12888–12900.',
    "santurkar": 'S. Santurkar, Y. Dubois, R. Taori, P. Liang, and T. Hashimoto, “Is a caption worth a thousand images? A controlled study for representation learning,” arXiv:2207.07635, 2022.',
    "metaclip": 'H. Xu *et al.*, “Demystifying CLIP data,” in *Proc. 12th Int. Conf. Learn. Represent. (ICLR)*, 2024.',
    "bertrand": 'Q. Bertrand, A. J. Bose, A. Duplessis, M. Jiralerspong, and G. Gidel, “On the stability of iterative retraining of generative models on their own data,” in *Proc. 12th Int. Conf. Learn. Represent. (ICLR)*, 2024.',
})
TEXT_ADD = [
    ("image-text pairs [@clip], [@datacomp].", "image-text pairs [@clip], [@align], [@laion], [@datacomp]."),
    ("p(\"Nguyen et al. replaced", None),  # marker only
    ("Nguyen et al. replaced the raw text of DataComp pairs",
     "Web alt-text has long been the raw material of vision-language data. Conceptual Captions cleaned and "
     "simplified alt-text into a captioning dataset [@cc3m], and ALIGN showed that sheer scale can make up for noisy "
     "alt-text [@align]. BLIP was among the first to replace web text with generated captions, training a captioner "
     "and a filter to clean its own pretraining pairs [@blip]. Nguyen et al. replaced the raw text of DataComp pairs"),
    ("so the rewrite keeps the content of the original text [@laclip].",
     "so the rewrite keeps the content of the original text [@laclip]. Santurkar et al. found that the value of "
     "language supervision depends on how descriptive and consistent the captions are [@santurkar]."),
    ("weakest on the rarest concepts in its pretraining data [@parashar].",
     "weakest on the rarest concepts in its pretraining data [@parashar]. MetaCLIP showed that balancing the "
     "training data over a list of concepts changes what CLIP learns [@metaclip]."),
    ("avoids collapse in several settings [@gerstgrasser].",
     "avoids collapse in several settings [@gerstgrasser], and Bertrand et al. proved that iterative retraining "
     "stays stable when enough real data is kept [@bertrand]."),
    ("Table I lists every work cited in this paper, with the questions each "
     "one addresses and its role in this study.",
     "Table I compares this study with the 15 most closely related works."),
]
for old, new in TEXT_ADD:
    if new is None:
        continue
    hits = 0
    for n, b in enumerate(B):
        if b[0] in ("p", "li", "cap") and old in b[1]:
            B[n] = (b[0], b[1].replace(old, new)) + tuple(b[2:])
            hits += 1
    assert hits == 1, (hits, old[:60])
TOP15 = ["blip", "nguyen", "laclip", "veclip", "capsfusion", "recap", "revisit", "altogether", "kale", "oh",
         "udandarao", "parashar", "shumailov", "alemohammad", "hu"]
_row = {r[0]: r for r in TABLE1}
_row["blip"] = ("blip", 2022, "✓", "✗", "✓", "✗", "✓",
                "A captioner and a filter bootstrap synthetic captions for vision-language pretraining.")
TABLE1 = [_row[k] for k in TOP15] + [_row[None]]

# citation numbers by first appearance in the text (Table I no longer lists every reference)
order = []
for b in B:
    if b[0] in ("p", "li", "cap"):
        for k in re.findall(r"\[@([a-z0-9]+)\]", b[1]):
            if k not in order:
                order.append(k)
    if b[0] == "table1":
        for r in TABLE1:
            if r[0] and r[0] not in order:
                order.append(r[0])
assert not set(REFS) - set(order), set(REFS) - set(order)
num = {k: i + 1 for i, k in enumerate(order)}
cite = lambda t: re.sub(r"\[@([a-z0-9]+)\]", lambda m: f"[{num[m.group(1)]}]", t)

ABSTRACT = (
    "Large vision-language datasets are now often recaptioned: a captioning model replaces the web alt-text of "
    "each image with a fluent synthetic description. Synthetic captions tend to drop specific content such as "
    "place names and brands, but the usual test, which queries trained models with the original alt-text, also "
    "rewards a model for matching the alt-text writing style. We separate the two effects. On 100,000 image-text "
    "pairs from Recap-DataComp-1B, we train text encoders against frozen image encoders under twelve caption "
    "strategies, using LLaMA-3-based recaptions and a fine-tuned Florence-2 captioner, in 170 training runs. With "
    "alt-text queries, models trained on synthetic captions lose 28 to 39 percent of retrieval accuracy, yet each "
    "query style favors the model trained in that style. Style-free queries that contain only a concept name "
    "reveal a smaller but real loss of name knowledge in all three model setups, while Florence-2 captions keep "
    "common nouns. A blind check by two annotators shows that, with Florence-2 captions, this loss lies in names "
    "linked to an image by context rather than names visible in it, whereas LLaMA-3 captions also lose some "
    "visible names. Anchoring, which makes the captioner mention an image's names, recovers about 70 percent of "
    "the name gap with 0.3 original words per image, far more than random retention of alt-text at the same "
    "budget, and it contradicted the image in only 1 of 100 checked captions. The study offers a style-controlled "
    "test for recaptioned data and a simple way to keep names in synthetic captions.")
INDEX_TERMS = ("Contrastive learning, dataset curation, long-tail concepts, model evaluation, recaptioning, "
               "synthetic captions, vision-language models.")

AUTHORS = [("Sagheer Ahmed", 1), ("Muhammad Ahsan", 2), ("Muhammad Annas", 2), ("Muhammad Usman Iqbal", 2)]
AFFIL = {1: "[Affiliation of Sagheer Ahmed to be added]",
         2: "Department of Computer Science, Air University, Islamabad, Pakistan"}
CORRESPONDING = "Corresponding author: [Name of corresponding author] (e-mail: [e-mail address])."
PHOTOS = {"Muhammad Ahsan": V2 / "ahsan.jpg", "Muhammad Annas": V2 / "annas.jpg", "Muhammad Usman Iqbal": V2 / "usman.jpg"}

# IEEE uses American spelling
US = {"organisation": "organization", "organisations": "organizations", "recognise": "recognize",
      "recognises": "recognizes", "recognised": "recognized", "recognising": "recognizing",
      "generalise": "generalize", "generalised": "generalized", "favour": "favor", "favours": "favors",
      "favoured": "favored", "behaviour": "behavior", "colour": "color", "labelled": "labeled",
      "labelling": "labeling", "modelling": "modeling", "tokenisation": "tokenization", "optimise": "optimize",
      "optimises": "optimizes", "analyse": "analyze", "analysed": "analyzed", "summarise": "summarize",
      "normalised": "normalized", "emphasise": "emphasize", "judgement": "judgment", "judgements": "judgments",
      "grey": "gray", "centre": "center", "artefact": "artifact", "artefacts": "artifacts"}
US_RE = re.compile(r"\b(" + "|".join(sorted(US, key=len, reverse=True)) + r")\b", re.I)


def american(t):
    def rep(m):
        w = US[m.group(0).lower()]
        return w[0].upper() + w[1:] if m.group(0)[0].isupper() else w
    t = US_RE.sub(rep, t)
    return re.sub(r"(?<!\*)\bet al\.", "*et al.*", t)


# ------------------------------------------------------------------ open the template, keep the title block
d = docx.Document(str(TEMPLATE))
body = d.element.body
kids = list(body.iterchildren())
paras = [k for k in kids if k.tag == qn("w:p")]
final_sect = kids[-1]
# the running header with the IEEE Access logo, and footers whose page numbers become PAGE fields
header_rid = paras[39].find(".//" + qn("w:sectPr")).find(qn("w:headerReference")).get(qn("r:id"))
first_footer = d.part.related_parts[paras[11].find(".//" + qn("w:sectPr")).find(qn("w:footerReference")).get(qn("r:id"))]
main_footer = d.part.related_parts[final_sect.find(qn("w:footerReference")).get(qn("r:id"))]
header_part = d.part.related_parts[header_rid]
front = paras[:12]                                   # DOP .. IT section break
for k in kids:
    if k is not final_sect and k not in front:
        body.remove(k)
hr = OxmlElement("w:headerReference")
hr.set(qn("w:type"), "default")
hr.set(qn("r:id"), header_rid)
# v3: one column everywhere, no journal header
final_sect.find(qn("w:cols")).set(qn("w:num"), "1")
for sp in (final_sect, paras[11].find(".//" + qn("w:sectPr"))):
    for r in sp.findall(qn("w:headerReference")):
        sp.remove(r)


def set_text(p_el, runs):
    """Replace the runs of a paragraph element with [(text, {rPr flags})]."""
    for r in list(p_el):
        if r.tag in (qn("w:r"), qn("w:hyperlink"), qn("w:proofErr"), qn("w:bookmarkStart"), qn("w:bookmarkEnd")):
            p_el.remove(r)
    for text, fmt in runs:
        r = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        if fmt.get("style"):
            s = OxmlElement("w:rStyle")
            s.set(qn("w:val"), fmt["style"])
            rpr.append(s)
        if fmt.get("sup"):
            v = OxmlElement("w:vertAlign")
            v.set(qn("w:val"), "superscript")
            rpr.append(v)
        if fmt.get("sz"):
            for tag in ("w:sz", "w:szCs"):
                e = OxmlElement(tag)
                e.set(qn("w:val"), str(fmt["sz"]))
                rpr.append(e)
        r.append(rpr)
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = text
        r.append(t)
        p_el.append(r)


DOP, DOI, TTL, AU, AFF1, AFF2, AFF3, CORR, FUND, ABS, IT, BREAK = front
body.remove(DOP)
body.remove(DOI)
set_text(TTL, [(TITLE, {})])
au = []
for i, (name, aff) in enumerate(AUTHORS):
    sep = "" if i == 0 else (", and " if i == len(AUTHORS) - 1 else ", ")
    au += [(sep + name, {}), (str(aff), {"sup": True})]
set_text(AU, au)
set_text(AFF1, [("1", {"sup": True, "sz": 14}), (AFFIL[1], {"sz": 14})])
body.remove(AFF2)
set_text(AFF3, [("2", {"sup": True}), (AFFIL[2], {})])
set_text(CORR, [(CORRESPONDING, {})])
body.remove(FUND)
set_text(ABS, [("ABSTRACT", {"style": "H5CharChar"}), (" " + ABSTRACT, {})])
set_text(IT, [("INDEX TERMS", {"style": "H5CharChar"}), (" " + INDEX_TERMS, {})])

# header and footers
_ht = [t for t in header_part.element.iter(qn("w:t"))]
for n, t in enumerate(_ht):
    t.text = RUNNING_HEAD if n == 0 else ""
for part in (first_footer, main_footer):
    for t in part.element.iter(qn("w:t")):
        if "VOLUME" in (t.text or ""):
            t.text = ""
        elif (t.text or "").strip().isdigit():          # a hard-coded page number: make it a PAGE field
            r = t.getparent()
            rpr = r.find(qn("w:rPr"))
            new = []
            for kind in ("begin", "instr", "separate", "num", "end"):
                nr = OxmlElement("w:r")
                if rpr is not None:
                    nr.append(copy.deepcopy(rpr))
                if kind == "instr":
                    it = OxmlElement("w:instrText")
                    it.set(qn("xml:space"), "preserve")
                    it.text = " PAGE "
                    nr.append(it)
                elif kind == "num":
                    nt = OxmlElement("w:t")
                    nt.text = "1"
                    nr.append(nt)
                else:
                    fc = OxmlElement("w:fldChar")
                    fc.set(qn("w:fldCharType"), kind)
                    nr.append(fc)
                new.append(nr)
            r.remove(t)
            for nr in reversed(new):
                r.addnext(nr)

# ------------------------------------------------------------------ helpers
FULL = COL = 10040               # one column: every table and figure uses the full text width
_last_heading = [True]


def runs_into(p, text, size=None, bold=None):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", cite(american(text))):
        if not part:
            continue
        b, i = part.startswith("**"), part.startswith("*") and not part.startswith("**")
        r = p.add_run(part.strip("*") if (b or i) else part)
        if b or bold:
            r.bold = True
        if i:
            r.italic = True
        if size:
            r.font.size = Pt(size)


def para(text):
    p = d.add_paragraph(style="PARA" if _last_heading[0] else "PARA_Indent")
    runs_into(p, text)
    _last_heading[0] = False
    return p


def section_break(cols):
    """End the current section here; the new section continues on the same page."""
    p = d.add_paragraph(style="PARA")
    sp = copy.deepcopy(final_sect)
    for r in sp.findall(qn("w:footerReference")):
        sp.remove(r)
    sp.find(qn("w:cols")).set(qn("w:num"), str(cols))
    p._p.get_or_add_pPr().append(sp)


def wide(fn):
    fn()


def no_num(p):
    ppr = p._p.get_or_add_pPr()
    n = OxmlElement("w:numPr")
    for tag, val in (("w:ilvl", "0"), ("w:numId", "0")):
        e = OxmlElement(tag)
        e.set(qn("w:val"), val)
        n.append(e)
    ppr.insert(1, n)


H1_COUNT, H2_COUNT = [0], [0]


def h1(text, numbered=True):
    p = d.add_paragraph(style="H1_List (Space)" if numbered else "H1")
    p.add_run(american(re.sub(r"^[IVX]+\.\s+", "", text)).upper())
    p.paragraph_format.keep_with_next = True
    H2_COUNT[0] = 0
    _last_heading[0] = True


def h2(text):
    style = "H2_First" if H2_COUNT[0] == 0 else "H2_Cont"
    p = d.add_paragraph(style=style)
    no_num(p)                    # the template's H2 lists do not restart per section, so the letter is typed
    p.add_run(f"{chr(65 + H2_COUNT[0])}. " + american(re.sub(r"^[A-Z]\.\s+", "", text)).upper())
    H2_COUNT[0] += 1
    p.paragraph_format.keep_with_next = True
    _last_heading[0] = True


def picture(blobs, width_in):
    p = d.add_paragraph(style="Figure Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    for n, blob in enumerate(blobs if isinstance(blobs, list) else [blobs]):
        if n:
            p.add_run("  ")
        p.add_run().add_picture(io.BytesIO(blob), width=Inches(width_in))


def caption(text):
    p = d.add_paragraph(style="Fig Caption")
    runs_into(p, re.sub(r"^Fig\.\s*\d+\.\s*", "", text))


def table_title(label, title):
    for t in (label, title):
        p = d.add_paragraph(style="Table Title")
        p.paragraph_format.keep_with_next = True
        runs_into(p, t)


def table_note(text):
    p = d.add_paragraph(style="footnote text")
    runs_into(p, text)


def table(head, rows, widths, total, size=8):
    scale = total / sum(widths)
    widths = [int(w * scale) for w in widths]
    t = d.add_table(rows=1 + len(rows), cols=len(head))
    tbl = t._tbl
    tp = tbl.tblPr
    tp.append(parse_xml(f'<w:tblBorders {nsdecls("w")}><w:top w:val="single" w:sz="12" w:space="0" w:color="808080"/>'
                        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="808080"/></w:tblBorders>'))
    tp.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tp.append(parse_xml(f'<w:jc {nsdecls("w")} w:val="center"/>'))
    for j, w in enumerate(widths):
        tbl.tblGrid.findall(qn("w:gridCol"))[j].set(qn("w:w"), str(w))
    for i, vals in enumerate([head] + rows):
        row = t.rows[i]
        trp = row._tr.get_or_add_trPr()
        trp.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trp.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(vals):
            c = row.cells[j]
            tcp = c._tc.get_or_add_tcPr()
            tcp.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{widths[j]}" w:type="dxa"/>'))
            if i == 0:
                tcp.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="double" w:sz="6" w:space="0" '
                                     f'w:color="auto"/><w:bottom w:val="single" w:sz="6" w:space="0" '
                                     f'w:color="auto"/></w:tcBorders>'))
            cp = c.paragraphs[0]
            long = len(str(v)) > 28 and i > 0
            cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and i > 0) or long else WD_ALIGN_PARAGRAPH.CENTER
            runs_into(cp, str(v), size)
    return t


# ------------------------------------------------------------------ figures and source tables
src_doc = docx.Document(str(SRC))
skids = list(src_doc.element.body.iterchildren())
s_imgs = [k for k in skids if k.tag == qn("w:p") and k.findall(".//" + qn("w:drawing"))]
IMG = dict(zip(["fig1", "fig2", "figA1", "figA4", "figA5", "figS1", "figS2", "fig7old", "fig8old", "fig9"], s_imgs))


def src_blob(el):
    rid = el.find(".//" + qn("a:blip")).get(qn("r:embed"))
    return src_doc.part.related_parts[rid].blob


s_tbls = [docx.table.Table(k, src_doc) for k in skids if k.tag == qn("w:tbl")]
REUSE = {f"T{i}": [[c.text for c in r.cells] for r in s_tbls[i].rows] for i in (1, 2, 3, 4)}
WIDE_FIG = {"fig1", "fig2", "fig9", "figA4", "figR1_gap_by_setup.png", "figR3_retrieval_by_query_style.png"}
FIG_W = {"fig1": 6.6, "fig2": 5.4, "fig9": 6.0, "figA4": 3.25, "figR1_gap_by_setup.png": 6.2,
         "figR3_retrieval_by_query_style.png": 5.6, "figA1": 4.5, "figR2_name_recovery_vs_budget.png": 4.2}
REUSE_W = {"T1": ([500, 1000, 3320], COL, 8), "T2": ([2600, 900, 1100, 1200, 1100, 1000], FULL, 8),
           "T3": ([1700, 500, 1100, 1100, 1200, 1200, 1100, 1100], FULL, 8),
           "T4": ([500, 1500, 1000, 800, 800, 1000, 900, 900, 900], FULL, 8)}
NARROW_TABLES = {"TABLE VII"}

# ------------------------------------------------------------------ the body
blocks = list(B)
j = 0
while j < len(blocks) - 3:
    if blocks[j][0] in ("h2", "h3") and blocks[j + 1][0] in ("img", "newimg") and blocks[j + 2][0] == "cap" \
            and blocks[j + 3][0] == "p":
        blocks[j + 1:j + 4] = [blocks[j + 3], blocks[j + 1], blocks[j + 2]]
    j += 1
i = 0
pending_title = None
while i < len(blocks):
    b = blocks[i]
    k = b[0]
    if k == "h2" and b[1] == "Abstract":
        i += 3          # abstract and index terms live in the title block
        continue
    if k == "h2":
        h1(b[1], numbered=bool(re.match(r"^[IVX]+\.", b[1])))
    elif k == "h3":
        h2(b[1])
    elif k == "p":
        para(b[1])
    elif k == "li":
        p = d.add_paragraph(style="Text")
        ppr = p._p.get_or_add_pPr()
        ppr.append(parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr>'))
        ppr.append(parse_xml(f'<w:ind {nsdecls("w")} w:left="360" w:hanging="200"/>'))
        runs_into(p, b[1])
    elif k in ("img", "newimg"):
        key = b[1] if k == "img" else Path(b[1]).name
        blob = src_blob(IMG[key]) if k == "img" else Path(b[1]).read_bytes()
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        group = [blob]
        if k == "img" and key == "figA4":                       # Fig. 4 has two panels: keep them together
            group.append(src_blob(IMG[blocks[i + 1][1]]))
            i += 1
            nxt = blocks[i + 1]
        if key in WIDE_FIG:
            def put(group=group, cap_text=nxt[1], w=FIG_W.get(key, 6.4)):
                picture(group, w)
                caption(cap_text)
            wide(put)
        else:
            picture(group, FIG_W.get(key, 3.3))
            caption(nxt[1])
        i += 2
        _last_heading[0] = False
        continue
    elif k == "cap":
        caption(b[1])
    elif k == "ttl":
        # a table: title, the table itself and its note travel together
        label, title = b[1], b[2]
        tb = blocks[i + 1]
        note = blocks[i + 2][1] if i + 2 < len(blocks) and blocks[i + 2][0] == "p" else None

        def put(label=label, title=title, tb=tb, note=note):
            table_title(label, title)
            if tb[0] == "reuse":
                w, tot, sz = REUSE_W[tb[1]]
                rows = REUSE[tb[1]]
                table(rows[0], rows[1:], w, tot, sz)
            else:
                table(tb[1], tb[2], tb[3], COL if label in NARROW_TABLES else FULL, 8)
            if note:
                table_note(note)
        if label in NARROW_TABLES or (tb[0] == "reuse" and REUSE_W[tb[1]][1] == COL):
            put()
        else:
            wide(put)
        i += 3 if note else 2
        _last_heading[0] = False
        continue
    elif k == "table1":
        def put1():
            table_title("TABLE I", "Comparison of the 15 Most Closely Related Works With This Study")
            srt = sorted(TABLE1, key=lambda r: num[r[0]] if r[0] else 10 ** 6)
            rows = [[f"[{num[r[0]]}]" if r[0] else "**Ours**", str(r[1]), *r[2:7], r[7]] for r in srt]
            table(["Ref.", "Year", "S", "T", "M", "G", "R", "Key point for this study"], rows,
                  [600, 600, 450, 450, 450, 450, 450, 6590], FULL, 7.5)
            table_note("S = studies synthetic or rewritten captions; T = long-tail or entity concepts; M = trains or "
                       "evaluates vision-language models; G = training on generated data; R = provides a dataset, "
                       "benchmark, model or tool. ✓ = yes; ◐ = in part; ✗ = no.")
        wide(put1)
        _last_heading[0] = False
    elif k == "refs":
        h1("References", numbered=False)
        for key in order:
            p = d.add_paragraph(style="References")
            runs_into(p, REFS[key])
    i += 1

# ------------------------------------------------------------------ biographies with photographs
bios = {}
for block in (V2 / "biographies.txt").read_text(encoding="utf-8").split("\n\n"):
    block = block.strip()
    for name in PHOTOS:
        if block.startswith(name):
            bios[name] = block[len(name):].strip()


def photo_blob(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    tw = min(w, int(h * 0.8))                       # 1 in wide by 1.25 in tall
    th = int(tw / 0.8)
    left = (w - tw) // 2
    im = im.crop((left, 0, left + tw, th)).resize((300, 375), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=92, dpi=(300, 300))
    return b.getvalue()


ANCHOR = ('<w:drawing {ns}><wp:anchor distT="0" distB="0" distL="114300" distR="114300" simplePos="0" '
          'relativeHeight="{z}" behindDoc="0" locked="0" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/>'
          '<wp:positionH relativeFrom="column"><wp:posOffset>0</wp:posOffset></wp:positionH>'
          '<wp:positionV relativeFrom="paragraph"><wp:posOffset>8890</wp:posOffset></wp:positionV>'
          '<wp:extent cx="914400" cy="1143000"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapSquare wrapText="bothSides"/>'
          '<wp:docPr id="{id}" name="Author photo {id}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/>'
          '</wp:cNvGraphicFramePr><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
          '<pic:pic><pic:nvPicPr><pic:cNvPr id="0" name="photo{id}.jpg"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill>'
          '<a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
          '<a:ext cx="914400" cy="1143000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
          '</a:graphicData></a:graphic></wp:anchor></w:drawing>')
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')

for n, (name, _) in enumerate(AUTHORS):
    p = d.add_paragraph(style="AU_Bios")
    if n == 0:
        p.paragraph_format.space_before = Pt(0)
    if name in PHOTOS:
        rid, _ = d.part.get_or_add_image(io.BytesIO(photo_blob(PHOTOS[name])))
        r = p.add_run()
        r._r.append(parse_xml(ANCHOR.format(ns=NS, z=251660288 + n, id=9000 + n, rid=rid)))
        text = american(bios[name])
    else:
        text = "[Biography and photograph to be added.]"
    nr = p.add_run(name.upper())
    nr.bold = True
    p.add_run(" " + text)

d.save(str(OUT))
print("wrote", OUT.name)
