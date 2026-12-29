# =============================================================
# STEP B1 - Find swap spots, insert hidden marks, check readability
# PRISM paper. Runs in Google Colab (CPU is enough; GPU makes the
# readability check faster).
#
# BEFORE RUNNING
#   1. Download 50 open-access PDFs from arXiv (category cs.CR),
#      e.g. https://arxiv.org/list/cs.CR/recent  -> click "pdf".
#      Keep a list of their arXiv IDs for your paper's data section.
#   2. In Colab, make a folder "papers" and upload the PDFs into it.
#   3. Run in a cell:
#        !pip install pymupdf rapidfuzz transformers torch
#        !python stepB1_find_and_insert_marks.py
#
# OUTPUT
#   stepB1_capacity.csv   - swap spots per paper (Table: Tier A capacity)
#   stepB1_fidelity.csv   - readability check per paper
#   marked_copies.json    - marked paragraphs + mark positions (input to Step B2)
# =============================================================

import os, re, json, hmac, hashlib, glob
import numpy as np
import pandas as pd

PAPER_DIR   = "papers"
SECRET_KEY  = b"change-this-secret-key"      # the editor's secret key K
N_REVIEWERS = 3                               # marked copies made per paper
MIN_WORDS_PARAGRAPH = 40                      # skip captions, equations, headers
RUN_READABILITY_CHECK = True                  # needs transformers + torch

# -------------------------------------------------------------
# 1. SWAP RULES: two ways of writing the same thing.
#    Each spot where either form appears can carry one hidden bit.
#    Only meaning-preserving pairs; no technical words are touched.
# -------------------------------------------------------------
PHRASE_PAIRS = [
    ("in order to", "to"),            # only matched as the full phrase "in order to"
    ("for example,", "e.g.,"),
    ("that is,", "i.e.,"),
    ("Furthermore,", "Moreover,"),
    ("In addition,", "Additionally,"),
    ("Therefore,", "Thus,"),
    ("However,", "Nevertheless,"),
    ("a large number of", "many"),
    ("utilize", "use"),
    ("utilizes", "uses"),
    ("utilized", "used"),
    ("approximately", "roughly"),
    ("in this paper", "in this work"),
    ("In this paper", "In this work"),
    ("we propose", "we present"),
    ("We propose", "We present"),
    ("as well as", "and also"),
    ("prior to", "before"),
    ("is able to", "can"),
    ("are able to", "can"),
    ("due to the fact that", "because"),
    ("in terms of", "regarding"),
    ("a number of", "several"),
    ("With respect to", "Regarding"),
]
# Pattern rules (regex, way A -> way B). Group 1 is kept.
PATTERN_PAIRS = [
    (r"\bFig\.\s?(\d+)",       "Fig. {}",     "Figure {}"),
    (r"\bFigure\s(\d+)",       "Figure {}",   "Fig. {}"),
    (r"\bSec\.\s?(\d+)",       "Sec. {}",     "Section {}"),
    (r"\bSection\s(\d+)",      "Section {}",  "Sec. {}"),
    (r"(\d+(?:\.\d+)?)\s?%",   "{}%",         "{} percent"),
    (r"(\d+(?:\.\d+)?) percent", "{} percent", "{}%"),
]

# -------------------------------------------------------------
# 2. READ PDF -> clean paragraphs (stop at the reference list)
# -------------------------------------------------------------
def pdf_paragraphs(path):
    import pymupdf as fitz
    doc = fitz.open(path)
    paras = []
    for page in doc:
        for block in page.get_text("blocks"):
            text = block[4]
            if re.match(r"^\s*(references|bibliography)\s*$", text.strip(), re.I):
                return paras
            text = re.sub(r"-\n(\w)", r"\1", text)      # join hyphenated words
            text = re.sub(r"\s*\n\s*", " ", text).strip()
            if len(text.split()) < MIN_WORDS_PARAGRAPH:
                continue
            symbols = sum(ch in "=+∑∫{}^_\\" for ch in text)
            if symbols > 10:                             # skip equation-heavy blocks
                continue
            paras.append(text)
    return paras

# -------------------------------------------------------------
# 3. FIND SWAP SPOTS
#    A spot = (paragraph, start, end, rule_id, form_found)
# -------------------------------------------------------------
def find_spots(paragraph):
    spots = []
    for rid, (a, b) in enumerate(PHRASE_PAIRS):
        for form_idx, phrase in enumerate((a, b)):
            if phrase in ("to", "many", "use", "uses", "used", "can", "before",
                          "and also", "several", "because", "regarding", "roughly"):
                continue     # too common on their own: only the long form starts a spot
            for m in re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", paragraph):
                spots.append(dict(start=m.start(), end=m.end(), kind="phrase",
                                  rule=rid, form=form_idx, value=None))
    for pid, (rx, fa, fb) in enumerate(PATTERN_PAIRS):
        for m in re.finditer(rx, paragraph):
            spots.append(dict(start=m.start(), end=m.end(), kind="pattern",
                              rule=pid, form=0, value=m.group(1)))
    # remove overlaps, keep the earliest
    spots.sort(key=lambda s: (s["start"], -s["end"]))
    clean, last_end = [], -1
    for s in spots:
        if s["start"] >= last_end:
            clean.append(s); last_end = s["end"]
    return clean

def form_text(spot, form_idx):
    """Text of a spot written in form 0 (A) or 1 (B)."""
    if spot["kind"] == "phrase":
        return PHRASE_PAIRS[spot["rule"]][form_idx]
    rx, fa, fb = PATTERN_PAIRS[spot["rule"]]
    return (fa if form_idx == 0 else fb).format(spot["value"])

# -------------------------------------------------------------
# 4. INSERT MARKS
#    For spot j the keyed coin flip_j decides which form means "1",
#    so the original wording is not always bit 0 (stops simple diffing).
# -------------------------------------------------------------
def keyed_bit(*parts):
    msg = "|".join(map(str, parts)).encode()
    return hmac.new(SECRET_KEY, msg, hashlib.sha256).digest()[0] & 1

def mark_paragraph(paragraph, spots, bits, paper_id, para_idx):
    out, pos, recorded = [], 0, []
    for j, (s, bit) in enumerate(zip(spots, bits)):
        flip = keyed_bit(paper_id, para_idx, j)
        target_form = bit ^ flip
        new = form_text(s, target_form)
        original = paragraph[s["start"]:s["end"]]
        if original[:1].isupper() and new[:1].islower():
            new = new[0].upper() + new[1:]
        out.append(paragraph[pos:s["start"]])
        start_in_marked = len("".join(out))
        out.append(new)
        pos = s["end"]
        recorded.append(dict(j=j, bit=int(bit), flip=int(flip), pos=start_in_marked,
                             form_a=form_text(s, 0), form_b=form_text(s, 1)))
    out.append(paragraph[pos:])
    return "".join(out), recorded

# -------------------------------------------------------------
# 5. READABILITY CHECK: GPT-2 perplexity, original vs marked
#    (lower = more natural; we want almost no change)
# -------------------------------------------------------------
_lm = None
def perplexity(texts):
    global _lm
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if _lm is None:
        tok = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        _lm = (tok, model)
    tok, model = _lm
    vals = []
    for t in texts:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            loss = model(**enc, labels=enc["input_ids"]).loss
        vals.append(float(torch.exp(loss)))
    return vals

# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------
rng = np.random.default_rng(42)
cap_rows, fid_rows, marked = [], [], []
def find_pdfs():
    """Look in 'papers' first, then anywhere under the current folder
    (and Google Drive if mounted). Accepts .pdf and .PDF."""
    places = [PAPER_DIR, ".", "/content", "/content/drive/MyDrive"]
    for place in places:
        if not os.path.isdir(place):
            continue
        found = [p for p in glob.glob(os.path.join(place, "**", "*"), recursive=True)
                 if p.lower().endswith(".pdf") and "/.trash" not in p.lower()]
        if found:
            print(f"Looking in: {os.path.abspath(place)}")
            return sorted(set(found))
    return []

pdfs = find_pdfs()
print(f"Found {len(pdfs)} PDFs")
if not pdfs:
    print("\nNo PDF files found. Current folder is:", os.getcwd())
    print("Contents:", os.listdir("."))
    print("Fix: create a folder named 'papers' here and upload the PDFs into it,")
    print("or run stepB0_download_arxiv.py to download them automatically.")
    raise SystemExit

for path in pdfs:
    pid = os.path.splitext(os.path.basename(path))[0]
    paras = pdf_paragraphs(path)
    words = sum(len(p.split()) for p in paras)
    para_spots = [find_spots(p) for p in paras]
    n_spots = sum(len(s) for s in para_spots)
    n_phrase = sum(s["kind"] == "phrase" for ps in para_spots for s in ps)
    cap_rows.append(dict(paper=pid, paragraphs=len(paras), words=words,
                         swap_spots=n_spots, phrase_spots=n_phrase,
                         pattern_spots=n_spots - n_phrase,
                         spots_per_1000_words=round(1000 * n_spots / max(words, 1), 2)))

    # one random codeword per reviewer copy (Step A codes can be plugged in here)
    for r in range(N_REVIEWERS):
        bits_all = rng.integers(0, 2, size=n_spots)
        k = 0
        copy_paras = []
        for i, (p, sp) in enumerate(zip(paras, para_spots)):
            bits = bits_all[k:k + len(sp)]; k += len(sp)
            new_p, rec = mark_paragraph(p, sp, bits, pid, i)
            copy_paras.append(dict(idx=i, original=p, marked=new_p, marks=rec))
        marked.append(dict(paper=pid, reviewer=r, paragraphs=copy_paras))

    if RUN_READABILITY_CHECK and n_spots:
        changed = [(c["original"], c["marked"]) for c in marked[-1]["paragraphs"]
                   if c["original"] != c["marked"]][:20]
        if changed:
            po = perplexity([o for o, _ in changed])
            pm = perplexity([m for _, m in changed])
            fid_rows.append(dict(paper=pid, paragraphs_checked=len(changed),
                                 ppl_original=np.mean(po), ppl_marked=np.mean(pm),
                                 ppl_change_pct=100 * (np.mean(pm) - np.mean(po)) / np.mean(po)))
    print(f"{pid}: {len(paras)} paragraphs, {n_spots} swap spots")

cap = pd.DataFrame(cap_rows); cap.to_csv("stepB1_capacity.csv", index=False)
with open("marked_copies.json", "w") as f:
    json.dump(marked, f)
print("\nCAPACITY SUMMARY")
print(cap[["swap_spots", "spots_per_1000_words"]].describe().round(1).to_string())
for need in (64, 128, 256, 512):
    print(f"Papers with at least {need} spots: {(cap.swap_spots >= need).mean():.0%}")
if fid_rows:
    fid = pd.DataFrame(fid_rows); fid.to_csv("stepB1_fidelity.csv", index=False)
    print(f"\nMean perplexity change after marking: {fid.ppl_change_pct.mean():+.2f}%")
print("\nSaved stepB1_capacity.csv, stepB1_fidelity.csv, marked_copies.json")
