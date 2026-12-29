# =============================================================
# STEP D - Platform channel (L2): find leaked copies in platform logs
#          using keyed hashes only (the platform never sees the manuscript)
# PRISM paper. Runs on CPU (Colab or Kaggle). About 2-5 minutes.
#
# IDEA
#   The editor turns each manuscript into short overlapping word windows
#   ("shingles", 8 words), and hashes each one with a secret key (HMAC).
#   A cooperating platform hashes the documents in its logs the same way.
#   (In a real deployment this is done with an oblivious PRF, so the
#   platform never learns the key; here we simulate its output.)
#   Only hashes are compared:
#     - many matches with the manuscript's hashes -> the manuscript leaked
#     - matches with hashes that contain one copy's hidden marks -> which copy
#
# LEAK TYPES TESTED (one leaked document per paper and type)
#   full          whole marked copy uploaded as it is
#   section       a continuous 20% of the copy
#   three_paras   three paragraphs
#   one_para      a single paragraph
#   full_nfkc     whole copy after Unicode normalization (space marks removed)
#   original      the public, unmarked version (e.g. the arXiv preprint):
#                 should be DETECTED as the manuscript but NOT blamed on any copy
#   unrelated     a different paper: should match nothing
#
# RUN
#   !python stepD_platform_log_matching.py
#   (marked_copies_v2.json must be in the same folder, e.g. copied from Drive)
#
# OUTPUT
#   stepD_results.csv  - one row per leaked document
#   printed summary    - detection, attribution, false alarms, hash sizes
# =============================================================

import json, re, os, glob, hmac, hashlib, time, unicodedata
import numpy as np
import pandas as pd

SECRET_KEY  = b"change-this-secret-key"
K           = 8          # words per shingle
DETECT_MIN  = 25         # matching manuscript hashes needed to say "this manuscript leaked"
ATTR_MIN    = 3          # copy-specific matches needed to blame a copy
ATTR_RATIO  = 3          # best copy must beat the runner-up by this factor
SEED        = 7
NBSP        = "\u00a0"

def H(s):
    """Keyed hash, truncated to 8 bytes."""
    return int.from_bytes(hmac.new(SECRET_KEY, s.encode(), hashlib.sha256).digest()[:8], "big")

TOKEN = re.compile(r"[^\s\u00a0]+")

def tokens(text):
    """Words with character offsets; separators are whatever lies between."""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(text)]

def shingles(text, mark_pos=None):
    """Return (exact_hashes, normalized_hashes, exact_marked, norm_marked).
    exact keeps the real separators (so a no-break space changes the hash);
    normalized uses NFKC text joined by single spaces (word marks only)."""
    toks = tokens(text)
    marks = sorted(mark_pos or [])
    ex, no, exm, nom = set(), set(), set(), set()
    for i in range(len(toks) - K + 1):
        a, b = toks[i][1], toks[i + K - 1][2]
        exact = text[a:b]
        norm = " ".join(unicodedata.normalize("NFKC", t[0]) for t in toks[i:i + K])
        he, hn = H("e|" + exact), H("n|" + norm)
        ex.add(he); no.add(hn)
        if marks:
            j = np.searchsorted(marks, a)
            if j < len(marks) and marks[j] < b:
                exm.add(he)
                nom.add(hn)
    return ex, no, exm, nom

# -------------------------------------------------------------
# Load copies
# -------------------------------------------------------------
path = "marked_copies_v2.json"
if not os.path.exists(path):
    hits = glob.glob("/kaggle/input/**/marked_copies_v2.json", recursive=True) + \
           glob.glob("/content/drive/MyDrive/**/marked_copies_v2.json", recursive=True)
    path = hits[0]
data = json.load(open(path))
papers = sorted({c["paper"] for c in data})
copies = {(c["paper"], c["reviewer"]): c["paragraphs"] for c in data}
n_copies = max(c["reviewer"] for c in data) + 1
print(f"{len(papers)} papers x {n_copies} copies")

# -------------------------------------------------------------
# Editor side: hash sets
# -------------------------------------------------------------
t0 = time.time()
M = {}           # manuscript content hashes (normalized, from the original text)
EX_ORIG = {}     # exact hashes of the original (to exclude non-specific ones)
X, Y = {}, {}    # copy-specific exact (space+word marks) and normalized (word marks) hashes
for p in papers:
    orig = "\n\n".join(par["original"] for par in copies[(p, 0)])
    ex_o, no_o, _, _ = shingles(orig)
    M[p], EX_ORIG[p] = no_o, ex_o
    per = {}
    for r in range(n_copies):
        text, pos, wpos, off = [], [], [], 0
        for par in copies[(p, r)]:
            for mk in par["marks"]:
                pos.append(off + mk["pos"])
                if mk.get("layer", "word") == "word":
                    wpos.append(off + mk["pos"])
            text.append(par["marked"]); off += len(par["marked"]) + 2
        full = "\n\n".join(text)
        ex, no, exm, _ = shingles(full, pos)
        _, _, _, nom = shingles(full, wpos)
        per[r] = (ex, no, exm, nom)
    for r in range(n_copies):
        others_ex = set().union(*[per[o][0] for o in per if o != r]) | EX_ORIG[p]
        others_no = set().union(*[per[o][1] for o in per if o != r]) | no_o
        X[(p, r)] = per[r][2] - others_ex
        Y[(p, r)] = per[r][3] - others_no
t_editor = time.time() - t0

# -------------------------------------------------------------
# Build leaked documents
# -------------------------------------------------------------
rng = np.random.default_rng(SEED)
def block(paras, n):
    n = max(1, min(n, len(paras)))
    s = int(rng.integers(0, len(paras) - n + 1))
    return paras[s:s + n]

docs = []
for p in papers:
    r = int(rng.integers(0, n_copies))
    marked = [par["marked"] for par in copies[(p, r)]]
    # paragraphs that carry at least one mark, for the short leaks
    with_marks = [par["marked"] for par in copies[(p, r)] if par["marks"]] or marked
    orig = [par["original"] for par in copies[(p, 0)]]
    other = papers[(papers.index(p) + 1) % len(papers)]
    docs += [
        dict(paper=p, copy=r, leak="full",        text="\n\n".join(marked)),
        dict(paper=p, copy=r, leak="section",     text="\n\n".join(block(marked, len(marked) // 5))),
        dict(paper=p, copy=r, leak="three_paras", text="\n\n".join(block(with_marks, 3))),
        dict(paper=p, copy=r, leak="one_para",    text="\n\n".join(block(with_marks, 1))),
        dict(paper=p, copy=r, leak="full_nfkc",   text=unicodedata.normalize("NFKC", "\n\n".join(marked))),
        dict(paper=p, copy=None, leak="original", text="\n\n".join(orig)),
        dict(paper=other, copy=None, leak="unrelated_check_for:" + p,
             text="\n\n".join(par["original"] for par in copies[(other, 0)])),
    ]

# -------------------------------------------------------------
# Platform side + matching
# -------------------------------------------------------------
t0 = time.time()
rows = []
for d in docs:
    ex, no, _, _ = shingles(d["text"])
    scores = {q: len(M[q] & no) for q in papers}
    flagged = [q for q, s in scores.items() if s >= DETECT_MIN]
    leak = d["leak"].split(":")[0]
    target = d["paper"] if leak != "unrelated_check_for" else d["leak"].split(":")[1]
    true_paper = d["paper"]
    # attribution for every flagged manuscript
    attributed = None
    if true_paper in flagged:
        # If the document has no no-break spaces at all, the space layer is gone
        # (e.g. Unicode normalization): score on word-mark hashes only.
        space_layer_present = NBSP in d["text"]
        s = sorted((((len(X[(true_paper, r)] & ex) if space_layer_present else 0)
                     + len(Y[(true_paper, r)] & no), r)
                    for r in range(n_copies)), reverse=True)
        best, second = s[0], s[1]
        if best[0] >= ATTR_MIN and best[0] >= ATTR_RATIO * max(second[0], 0.5):
            attributed = best[1]
        copy_scores = {r: sc for sc, r in s}
    else:
        copy_scores = {}
    if leak == "unrelated_check_for":
        # was the OTHER paper (target) wrongly flagged by this unrelated document?
        rows.append(dict(paper=target, leak="unrelated", true_copy=None,
                         words=len(d["text"].split()), manuscript_detected=target in flagged,
                         other_manuscripts_flagged=len([q for q in flagged if q != true_paper and q != target]),
                         attributed_copy=None, copy_scores=""))
        continue
    rows.append(dict(paper=true_paper, leak=leak, true_copy=d["copy"],
                     words=len(d["text"].split()),
                     manuscript_detected=true_paper in flagged,
                     other_manuscripts_flagged=len([q for q in flagged if q != true_paper]),
                     attributed_copy=attributed,
                     copy_scores=";".join(f"{r}:{copy_scores.get(r, 0)}" for r in range(n_copies))))
t_platform = time.time() - t0

df = pd.DataFrame(rows)
df.to_csv("stepD_results.csv", index=False)

# -------------------------------------------------------------
# Summary
# -------------------------------------------------------------
order = ["full", "section", "three_paras", "one_para", "full_nfkc", "original", "unrelated"]
print("\nPLATFORM-LOG MATCHING (keyed hashes only)")
print(f"{'leak type':12s} {'n':>3s} {'words':>7s} {'detected':>9s} {'right copy':>11s} {'wrong copy':>11s} {'no copy named':>14s} {'other papers flagged':>21s}")
for lk in order:
    s = df[df.leak == lk]
    if s.empty: continue
    det = s.manuscript_detected.mean()
    if lk in ("original", "unrelated"):
        right = float("nan")
        wrong = (s.attributed_copy.notna()).mean()
    else:
        right = (s.attributed_copy == s.true_copy).mean()
        wrong = (s.attributed_copy.notna() & (s.attributed_copy != s.true_copy)).mean()
    none = s.attributed_copy.isna().mean()
    print(f"{lk:12s} {len(s):3d} {int(s.words.median()):7d} {100*det:8.0f}% "
          f"{'' if np.isnan(right) else f'{100*right:10.0f}%':>11s} {100*wrong:10.0f}% {100*none:13.0f}% "
          f"{int(s.other_manuscripts_flagged.sum()):21d}")

msize = np.median([len(M[p]) for p in papers])
csize = np.median([len(X[c]) + len(Y[c]) for c in X])
print(f"\nHashes per manuscript (median): {int(msize)}  (~{msize*8/1024:.0f} KB at 8 bytes each)")
print(f"Copy-specific hashes per copy (median): {int(csize)}")
print(f"Editor hashing time: {t_editor:.1f} s for {len(papers)*n_copies} copies; "
      f"platform matching time: {t_platform:.1f} s for {len(docs)} documents")
print("\nSaved stepD_results.csv")
