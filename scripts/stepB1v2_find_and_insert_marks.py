# =============================================================
# STEP B1 (version 2) - Two marking layers, capacity, readability
# PRISM paper. Runs in Google Colab.
# Choose Runtime -> Change runtime type -> T4 GPU (much faster readability check).
#
# LAYER 1 "word":  meaning-preserving phrase swaps (about 80 rules)
#                  e.g. "Furthermore," <-> "Moreover,"
# LAYER 2 "space": invisible marks - a normal space or a non-breaking
#                  space (U+00A0) between selected words. Looks identical.
#
# RUN (papers already in ./papers from Step B0):
#     !pip install -q pymupdf rapidfuzz transformers torch
#     !python stepB1v2_find_and_insert_marks.py
#
# OUTPUT
#   stepB1v2_capacity.csv  - marks per paper, per layer
#   stepB1v2_fidelity.csv  - readability change (word layer)
#   marked_copies_v2.json  - marked paragraphs + marks (input to Step B2 v2)
# =============================================================

import os, re, json, hmac, hashlib, glob
import numpy as np
import pandas as pd

PAPER_DIR   = "papers"
SECRET_KEY  = b"change-this-secret-key"   # the editor's secret key K
N_REVIEWERS = 3
MIN_WORDS_PARAGRAPH = 40
SPACE_LAYER_EVERY   = 4     # use about 1 in 4 eligible spaces for the space layer
RUN_READABILITY_CHECK = True
NBSP = "\u00a0"

# -------------------------------------------------------------
# LAYER 1 RULES: (form A, form B). Both must mean the same thing.
# -------------------------------------------------------------
PHRASE_PAIRS = [
    # sentence connectors
    ("Furthermore,", "Moreover,"), ("furthermore", "moreover"),
    ("In addition,", "Additionally,"),
    ("Therefore,", "Thus,"), ("therefore", "thus"),
    ("Hence,", "Consequently,"),
    ("As a result,", "As a consequence,"),
    ("However,", "Nevertheless,"),
    ("For example,", "For instance,"), ("for example,", "for instance,"),
    ("e.g.,", "e.g."), ("i.e.,", "i.e."),
    ("that is,", "namely,"),
    ("In particular,", "Specifically,"),
    ("In contrast,", "By contrast,"),
    ("Finally,", "Lastly,"),
    ("First,", "Firstly,"), ("Second,", "Secondly,"), ("Third,", "Thirdly,"),
    ("In summary,", "To summarize,"),
    ("Similarly,", "Likewise,"),
    ("In other words,", "Put differently,"),
    ("To this end,", "For this purpose,"),
    ("To the best of our knowledge,", "As far as we know,"),
    ("It is worth noting that", "Notably,"),
    ("It is important to note that", "Importantly,"),
    ("Note that", "Notice that"), ("note that", "notice that"),
    # paper self-reference
    ("In this paper", "In this work"), ("in this paper", "in this work"),
    ("This paper", "This work"), ("of this paper", "of this work"),
    ("We propose", "We present"), ("we propose", "we present"),
    ("We show that", "We demonstrate that"), ("we show that", "we demonstrate that"),
    ("We can see that", "We observe that"), ("we can see that", "we observe that"),
    ("the proposed method", "our method"), ("the proposed approach", "our approach"),
    ("the proposed scheme", "our scheme"), ("the proposed framework", "our framework"),
    ("the proposed system", "our system"), ("the proposed model", "our model"),
    # wordy <-> short
    ("in order to", "to"), ("a large number of", "many"), ("a number of", "several"),
    ("a variety of", "various"), ("a wide range of", "a broad range of"),
    ("the majority of", "most of"), ("a small number of", "a few"),
    ("is able to", "can"), ("are able to", "can"),
    ("prior to", "before"), ("due to the fact that", "because"),
    ("with respect to", "with regard to"), ("With respect to", "With regard to"),
    ("allows us to", "enables us to"),
    ("compared to", "compared with"), ("Compared to", "Compared with"),
    ("whether or not", "whether"),
    # single words
    ("utilize", "use"), ("utilizes", "uses"), ("utilized", "used"), ("utilizing", "using"),
    ("approximately", "roughly"), ("significantly", "substantially"),
]
# Short forms that are too common to start a spot on their own
# (they are only used when the spot started from the long form).
NON_STARTING = {"to", "many", "several", "various", "most of", "a few", "can",
                "before", "because", "whether", "use", "uses", "used", "using"}

# Pattern rules: (regex, form A, form B). {} = the captured number.
PATTERN_PAIRS = [
    # (?!\w|\.\d) stops "Fig. 1b" and "Section 2.1" from matching
    (r"\bFig\.\s?(\d+)(?!\w|\.\d)",       "Fig. {}",       "Figure {}"),
    (r"\bFigure\s(\d+)(?!\w|\.\d)",        "Figure {}",     "Fig. {}"),
    (r"\bSec\.\s?(\d+)(?!\w|\.\d)",       "Sec. {}",       "Section {}"),
    (r"\bSection\s(\d+)(?!\w|\.\d)",       "Section {}",    "Sec. {}"),
    (r"\bEq\.\s?\((\d+)\)",              "Eq. ({})",      "Equation ({})"),
    (r"\bEquation\s\((\d+)\)",           "Equation ({})", "Eq. ({})"),
    (r"\bAlg\.\s?(\d+)(?!\w|\.\d)",       "Alg. {}",       "Algorithm {}"),
    (r"\bAlgorithm\s(\d+)(?!\w|\.\d)",     "Algorithm {}",  "Alg. {}"),
    (r"(\d+(?:\.\d+)?)\s?%",                "{}%",           "{} percent"),     # prose only
    (r"(\d+(?:\.\d+)?) percent\b",          "{} percent",    "{}%"),            # prose only
]
PERCENT_RULES = {8, 9}

def is_prose(paragraph):
    """Percent swaps only in normal prose, not in number-heavy blocks."""
    words = paragraph.split()
    numbers = len(re.findall(r"\d+(?:\.\d+)?", paragraph))
    sentences = len(re.findall(r"[a-z]{2}\.\s", paragraph))
    return numbers / max(len(words), 1) < 0.05 and sentences >= 2

# -------------------------------------------------------------
# READ PDF -> clean paragraphs (stop at references)
# -------------------------------------------------------------
def pdf_paragraphs(path):
    import pymupdf as fitz
    paras = []
    for page in fitz.open(path):
        for block in page.get_text("blocks"):
            text = block[4]
            if re.match(r"^\s*(references|bibliography)\s*$", text.strip(), re.I):
                return paras
            text = text.replace(NBSP, " ")
            text = re.sub(r"-\n(\w)", r"\1", text)
            text = re.sub(r"\s*\n\s*", " ", text).strip()
            if len(text.split()) < MIN_WORDS_PARAGRAPH:
                continue
            if sum(ch in "=+∑∫{}^_\\" for ch in text) > 10:
                continue
            paras.append(text)
    return paras

# -------------------------------------------------------------
# LAYER 1: find word spots
# -------------------------------------------------------------
def find_word_spots(paragraph):
    spots, prose = [], is_prose(paragraph)
    for rid, (a, b) in enumerate(PHRASE_PAIRS):
        for form_idx, phrase in enumerate((a, b)):
            if phrase in NON_STARTING:
                continue
            for m in re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", paragraph):
                spots.append(dict(start=m.start(), end=m.end(), kind="phrase",
                                  rule=rid, form=form_idx, value=None))
    for pid, (rx, fa, fb) in enumerate(PATTERN_PAIRS):
        if pid in PERCENT_RULES and not prose:
            continue
        for m in re.finditer(rx, paragraph):
            spots.append(dict(start=m.start(), end=m.end(), kind="pattern",
                              rule=pid, form=0, value=m.group(1)))
    spots.sort(key=lambda s: (s["start"], -s["end"]))
    clean, last_end = [], -1
    for s in spots:
        if s["start"] >= last_end:
            clean.append(s); last_end = s["end"]
    return clean

def form_text(spot, idx):
    if spot["kind"] == "phrase":
        return PHRASE_PAIRS[spot["rule"]][idx]
    rx, fa, fb = PATTERN_PAIRS[spot["rule"]]
    return (fa if idx == 0 else fb).format(spot["value"])

def keyed_bit(*parts):
    msg = "|".join(map(str, parts)).encode()
    return hmac.new(SECRET_KEY, msg, hashlib.sha256).digest()[0] & 1

def keyed_int(*parts):
    msg = "|".join(map(str, parts)).encode()
    return int.from_bytes(hmac.new(SECRET_KEY, msg, hashlib.sha256).digest()[:4], "big")

def apply_word_marks(paragraph, spots, bits, pid, pidx):
    out, pos, rec = [], 0, []
    for j, (s, bit) in enumerate(zip(spots, bits)):
        flip = keyed_bit(pid, pidx, "w", j)
        new = form_text(s, int(bit) ^ flip)
        orig = paragraph[s["start"]:s["end"]]
        if orig[:1].isupper() and new[:1].islower():
            new = new[0].upper() + new[1:]
        out.append(paragraph[pos:s["start"]])
        start = len("".join(out))
        out.append(new); pos = s["end"]
        rec.append(dict(layer="word", j=j, bit=int(bit), flip=int(flip), pos=start,
                        form_a=form_text(s, 0), form_b=form_text(s, 1)))
    out.append(paragraph[pos:])
    return "".join(out), rec

# -------------------------------------------------------------
# LAYER 2: invisible space marks
#   Eligible = a single space between two plain words (letters only).
#   The key picks about 1 in SPACE_LAYER_EVERY of them.
# -------------------------------------------------------------
SPACE_RX = re.compile(r"(?<=[A-Za-z]{2}) (?=[A-Za-z]{2})")

def find_space_spots(text, pid, pidx):
    spots = []
    for k, m in enumerate(SPACE_RX.finditer(text)):
        if keyed_int(pid, pidx, "s", k) % SPACE_LAYER_EVERY == 0:
            left = re.search(r"([A-Za-z]+)$", text[:m.start()]).group(1)
            right = re.match(r"([A-Za-z]+)", text[m.end():]).group(1)
            spots.append(dict(pos=m.start(), left=left, right=right))
    return spots

def apply_space_marks(text, spots, bits, pid, pidx):
    chars, rec = list(text), []
    for j, (s, bit) in enumerate(zip(spots, bits)):
        flip = keyed_bit(pid, pidx, "s", j)
        form = int(bit) ^ flip                    # 0 = normal space, 1 = NBSP
        chars[s["pos"]] = NBSP if form == 1 else " "
        rec.append(dict(layer="space", j=j, bit=int(bit), flip=int(flip), pos=s["pos"],
                        left=s["left"], right=s["right"], form_a=" ", form_b=NBSP))
    return "".join(chars), rec

# -------------------------------------------------------------
# READABILITY (word layer; the space layer is invisible)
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
            vals.append(float(torch.exp(model(**enc, labels=enc["input_ids"]).loss)))
    return vals

# -------------------------------------------------------------
# FIND PDFs
# -------------------------------------------------------------
def find_pdfs():
    for place in [PAPER_DIR, ".", "/content", "/content/drive/MyDrive"]:
        if os.path.isdir(place):
            found = [p for p in glob.glob(os.path.join(place, "**", "*"), recursive=True)
                     if p.lower().endswith(".pdf") and "/.trash" not in p.lower()]
            if found:
                print("Looking in:", os.path.abspath(place))
                return sorted(set(found))
    return []

pdfs = find_pdfs()
print(f"Found {len(pdfs)} PDFs")
if not pdfs:
    print("No PDFs found. Current folder:", os.getcwd(), os.listdir("."))
    raise SystemExit

# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------
rng = np.random.default_rng(42)
cap_rows, fid_rows, marked = [], [], []
for path in pdfs:
    pid = os.path.splitext(os.path.basename(path))[0]
    paras = pdf_paragraphs(path)
    words = sum(len(p.split()) for p in paras)
    wspots = [find_word_spots(p) for p in paras]
    n_word = sum(map(len, wspots))
    n_pct = sum(s["kind"] == "pattern" and s["rule"] in PERCENT_RULES for ws in wspots for s in ws)

    n_space = None
    for r in range(N_REVIEWERS):
        copy_paras, n_space_copy = [], 0
        for i, (p, ws) in enumerate(zip(paras, wspots)):
            wbits = rng.integers(0, 2, size=len(ws))
            text1, rec1 = apply_word_marks(p, ws, wbits, pid, i)
            ss = find_space_spots(text1, pid, i)
            sbits = rng.integers(0, 2, size=len(ss))
            text2, rec2 = apply_space_marks(text1, ss, sbits, pid, i)
            n_space_copy += len(ss)
            copy_paras.append(dict(idx=i, original=p, marked=text2, marks=rec1 + rec2))
        marked.append(dict(paper=pid, reviewer=r, paragraphs=copy_paras))
        if n_space is None:
            n_space = n_space_copy

    cap_rows.append(dict(paper=pid, paragraphs=len(paras), words=words,
                         word_marks=n_word, word_marks_percent_rule=n_pct,
                         space_marks=n_space, total_marks=n_word + n_space,
                         word_per_1000=round(1000 * n_word / max(words, 1), 2),
                         space_per_1000=round(1000 * n_space / max(words, 1), 2)))

    if RUN_READABILITY_CHECK and n_word:
        changed = [(c["original"], c["marked"].replace(NBSP, " "))
                   for c in marked[-N_REVIEWERS]["paragraphs"]
                   if c["original"] != c["marked"].replace(NBSP, " ")][:20]
        if changed:
            po = perplexity([o for o, _ in changed]); pm = perplexity([m for _, m in changed])
            fid_rows.append(dict(paper=pid, paragraphs_checked=len(changed),
                                 ppl_original=np.mean(po), ppl_marked=np.mean(pm),
                                 ppl_change_pct=100 * (np.mean(pm) - np.mean(po)) / np.mean(po)))
    print(f"{pid}: word marks {n_word}, space marks {n_space}")

cap = pd.DataFrame(cap_rows); cap.to_csv("stepB1v2_capacity.csv", index=False)
with open("marked_copies_v2.json", "w") as f:
    json.dump(marked, f)

print("\nCAPACITY (marks per paper)")
print(cap[["word_marks", "space_marks", "total_marks", "word_per_1000"]].describe().round(1).to_string())
print("\nShare of papers with at least ... marks")
for need in (64, 128, 256, 512, 1024):
    print(f"  {need:5d}:  word layer {(cap.word_marks >= need).mean():4.0%}   "
          f"both layers {(cap.total_marks >= need).mean():4.0%}")
if fid_rows:
    fid = pd.DataFrame(fid_rows); fid.to_csv("stepB1v2_fidelity.csv", index=False)
    print(f"\nReadability (GPT-2 perplexity change, word layer): mean {fid.ppl_change_pct.mean():+.2f}%, "
          f"median {fid.ppl_change_pct.median():+.2f}%, max {fid.ppl_change_pct.max():+.2f}%")
print("\nSaved stepB1v2_capacity.csv, stepB1v2_fidelity.csv, marked_copies_v2.json")
