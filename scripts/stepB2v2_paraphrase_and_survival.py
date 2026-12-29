# =============================================================
# STEP B2 (version 2) - Paraphrase marked paragraphs with a small free model,
#           then count how many hidden marks survive, per layer.
# PRISM paper. Runs on Kaggle with a GPU (T4 x2 or P100).
#
# KAGGLE SETUP
#   1. New Notebook -> Settings: Accelerator = GPU T4 x2, Internet = On.
#   2. Upload marked_copies_v2.json (from Step B1 v2) and this file
#      ("Add Input" -> "Upload", or drag into /kaggle/working).
#   3. Run in a cell:
#        !pip install -q rapidfuzz
#        !python stepB2v2_paraphrase_and_survival.py
#
# OUTPUT
#   stepB2v2_survival.csv - per paragraph and paraphrase strength
#   printed summary       - mark survival / flipped / erased per strength
# =============================================================

import json, re, glob, os, unicodedata
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

MODEL_NAME       = "Qwen/Qwen2.5-1.5B-Instruct"   # free, fits a T4
N_PAPERS = 50
PARAS_PER_PAPER = 10
BATCH_SIZE       = 8
TEST_MODE        = False    # True = skip the model (checks the decoder only)

PROMPTS = {
    "light":  "Lightly edit the following paragraph for clarity and grammar. "
              "Keep most of the original wording. Output only the edited paragraph.",
    "medium": "Paraphrase the following paragraph in your own words, keeping all "
              "technical content. Output only the paraphrase.",
    "heavy":  "Rewrite the following paragraph completely, changing sentence structure "
              "and word choice while keeping the meaning. Output only the rewritten paragraph.",
}

# -------------------------------------------------------------
# DECODER: find each mark again in a (possibly paraphrased) text
# -------------------------------------------------------------
ABBREV = re.compile(r"\b(Fig|Figs|Sec|Secs|Eq|Eqs|Alg|Algs|Ref|Refs|Tab|Prop|Def|Thm|Lem|Cor|App|No|al|vs|e\.g|i\.e|etc|resp|approx|cf)\.$", re.I)

def sentences(text):
    """Split into sentences without breaking at 'Fig.', 'Sec.', 'e.g.' etc."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for p in parts:
        if out and ABBREV.search(out[-1]):
            out[-1] += " " + p
        elif p.strip():
            out.append(p)
    return out

def sentence_at(text, pos):
    start = 0
    for s in sentences(text):
        i = text.find(s, start)
        if i <= pos < i + len(s):
            return s
        start = i + len(s)
    return text

NBSP = "\u00a0"

def plain(text):
    return text.replace(NBSP, " ")

def contains(phrase, text):
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", plain(text), re.I) is not None

def decode_space(mk, marked_para, suspect_text):
    """Find 'left<sep>right' in the suspect text and read the separator."""
    if NBSP in marked_para and NBSP not in suspect_text:
        return "erased"          # all non-breaking spaces gone: layer destroyed
    hits = [m for m in re.finditer(r"(?<![A-Za-z])" + re.escape(mk["left"]) + r"([ \u00a0])"
                                   + re.escape(mk["right"]) + r"(?![A-Za-z])", suspect_text)]
    if not hits:
        return "erased"
    rel = mk["pos"] / max(len(marked_para), 1)
    best = min(hits, key=lambda m: abs(m.start() / max(len(suspect_text), 1) - rel))
    form = 1 if best.group(1) == NBSP else 0
    return "kept" if (form ^ mk["flip"]) == mk["bit"] else "flipped"

def occurrences(a, b, text):
    """All places where either form appears, longer form tried first."""
    forms = sorted({a, b}, key=len, reverse=True)
    rx = "|".join(r"(?<!\w)" + re.escape(f) + r"(?!\w)" for f in forms)
    return [m.group(0) for m in re.finditer(rx, plain(text), re.I)]

def decode(marked_para, marks, suspect_text, match_threshold=60):
    """For each mark: 'kept' (right bit), 'flipped' (wrong bit) or 'erased'."""
    sus_sents = sentences(plain(suspect_text))
    marked_plain = plain(marked_para)
    results = []
    for n, mk in enumerate(marks):
        if mk.get("layer") == "space":
            results.append(decode_space(mk, marked_para, suspect_text)); continue
        src = sentence_at(marked_plain, mk["pos"])
        if not sus_sents:
            results.append("erased"); continue
        # which occurrence of this rule inside its sentence is this mark?
        src_start = marked_plain.find(src)
        k = sum(1 for o in marks[:n] if o.get("layer", "word") == "word"
                and (o["form_a"], o["form_b"]) == (mk["form_a"], mk["form_b"])
                and src_start <= o["pos"] < src_start + len(src))
        cands = [s for s in sus_sents if len(s) >= 0.4 * len(src)] or sus_sents
        scores = np.array([fuzz.token_sort_ratio(src, s) for s in cands])
        if scores.max() < match_threshold:
            results.append("erased"); continue
        rel = mk["pos"] / max(len(marked_para), 1)
        idx = np.where(scores >= scores.max() - 5)[0]
        best = cands[min(idx, key=lambda i: abs(i / len(cands) - rel))]
        occ = occurrences(mk["form_a"], mk["form_b"], best)
        if len(occ) <= k:
            results.append("erased"); continue
        form = 0 if occ[k].lower() == mk["form_a"].lower() else 1
        results.append("kept" if (form ^ mk["flip"]) == mk["bit"] else "flipped")
    return results

# -------------------------------------------------------------
# LOAD MARKED PARAGRAPHS (reviewer copy 0 of each paper)
# -------------------------------------------------------------
path = "marked_copies_v2.json"
if not os.path.exists(path):
    path = glob.glob("/kaggle/input/**/marked_copies_v2.json", recursive=True)[0]
data = json.load(open(path))
items = []
for copy in data:
    if copy["reviewer"] != 0:
        continue
    with_marks = [p for p in copy["paragraphs"] if p["marks"]][:PARAS_PER_PAPER]
    for p in with_marks:
        items.append(dict(paper=copy["paper"], idx=p["idx"], marked=p["marked"], marks=p["marks"]))
    if len({i["paper"] for i in items}) >= N_PAPERS:
        break
print(f"{len(items)} paragraphs from {len({i['paper'] for i in items})} papers")

# -------------------------------------------------------------
# PARAPHRASE
# -------------------------------------------------------------
def paraphrase_all(texts, instruction):
    if TEST_MODE:
        return texts
    outs = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": f"{instruction}\n\n{t}"}],
            tokenize=False, add_generation_prompt=True) for t in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=400, do_sample=False)
        for g in gen:
            outs.append(tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        print(f"  {min(i + BATCH_SIZE, len(texts))}/{len(texts)}")
    return outs

if not TEST_MODE:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16,
                                                 device_map="auto").eval()

rows = []
texts = [it["marked"] for it in items]
# baseline: the copy is uploaded word for word (no paraphrasing)
conditions = {"verbatim": texts,
              # a platform that normalizes Unicode (NFKC turns U+00A0 into a normal space)
              "unicode_normalized": [unicodedata.normalize("NFKC", t) for t in texts]}
for name, instr in PROMPTS.items():
    print(f"Paraphrasing: {name}")
    conditions[name] = paraphrase_all(texts, instr)

for name, outs in conditions.items():
    for it, out in zip(items, outs):
        res = decode(it["marked"], it["marks"], out)
        for layer in ("word", "space"):
            r = [x for x, mk in zip(res, it["marks"]) if mk.get("layer", "word") == layer]
            rows.append(dict(strength=name, layer=layer, paper=it["paper"], para=it["idx"],
                             marks=len(r), kept=r.count("kept"),
                             flipped=r.count("flipped"), erased=r.count("erased")))

df = pd.DataFrame(rows)
df.to_csv("stepB2v2_survival.csv", index=False)
s = df.groupby(["layer", "strength"])[["marks", "kept", "flipped", "erased"]].sum()
s["kept_%"] = (100 * s.kept / s.marks).round(1)
s["flipped_%"] = (100 * s.flipped / s.marks).round(1)
s["erased_%"] = (100 * s.erased / s.marks).round(1)
order = ["verbatim", "unicode_normalized", "light", "medium", "heavy"]
print("\nMARK SURVIVAL BY LAYER AND CONDITION")
for layer in ("word", "space"):
    print(f"\n{layer.upper()} LAYER")
    print(s.loc[layer].reindex(order).to_string())
print("\nSaved stepB2v2_survival.csv")
