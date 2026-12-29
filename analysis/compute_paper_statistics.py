"""
Reproduce every statistic reported in the paper from the result files.

Usage (from the repository root):
    python analysis/compute_paper_statistics.py

Reads the CSV files in results/ and prints the numbers used in
Tables 2-5 and Supplementary Tables S1-S2. Table 2 (capacity) is
recomputed only if results/marked_copies_v2.json is present, because that
file contains the text of the arXiv papers and is not distributed (run
scripts/stepB1v2_find_and_insert_marks.py to regenerate it).
"""
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

R = "results"
BOOT_SEED = 42          # seed for the paper-level bootstrap (Table 3)
BOOT_N = 2000


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (centre - half), 100 * (centre + half))


def clopper_pearson(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def header(t):
    print("\n" + "=" * 70 + "\n" + t + "\n" + "=" * 70)


# ---------------------------------------------------------------- E1
def e1():
    header("E1  Collusion-resistant codes (Figure 2, Table S1)")
    d = pd.read_csv(os.path.join(R, "stepA_results.csv"))
    print(f"settings run: {len(d)}  (c=1: {sum(d.coalition_c == 1)}, c>=2: {sum(d.coalition_c > 1)})")
    trials, extra, reviewers = 300, 2000, 5
    d["innocent"] = trials * (reviewers + extra - d.coalition_c)
    d["false_acc"] = (d.false_accusation_rate * d.innocent).round().astype(int)
    k, n = int(d.false_acc.sum()), int(d.innocent.sum())
    lo, hi = clopper_pearson(k, n)
    print(f"pooled false accusations: {k:,} of {n:,} = {k / n:.3e}  "
          f"95% CI [{lo:.3e}, {hi:.3e}]")
    worst = d.groupby(["coalition_c", "erase_rate", "code_length_m"]).agg(
        catch=("catch_rate", "min"), fa=("false_accusation_rate", "max")).reset_index()
    for (c, e), g in worst.groupby(["coalition_c", "erase_rate"]):
        ok = g[g.catch >= 0.95]
        best = (f"{int(ok.code_length_m.min())} ({100 * ok.catch.iloc[0]:.1f}%)"
                if len(ok) else f"not reached ({100 * g.catch.max():.1f}% at {int(g.code_length_m.max())})")
        print(f"c={c} erase={e:.1f}: shortest length >=95% catch = {best}; "
              f"max FA rate = {g.fa.max():.1e}")


# ---------------------------------------------------------------- E2
def e2():
    header("E2  Capacity (Table 2)")
    f = os.path.join(R, "marked_copies_v2.json")
    if not os.path.exists(f):
        print("marked_copies_v2.json not found; skipped (regenerate with step B1v2).")
        fid = os.path.join(R, "stepB1v2_fidelity.csv")
        if os.path.exists(fid):
            p = pd.read_csv(fid)
            col = [c for c in p.columns if "change" in c][0]
            print(f"perplexity change: mean {p[col].mean():.2f}%  median {p[col].median():.2f}%  max {p[col].max():.2f}%")
        return
    copies = json.load(open(f))
    rows = []
    for c in copies:
        if c["reviewer"] != 0:
            continue
        words = sum(len(p["original"].split()) for p in c["paragraphs"])
        w = sum(m["layer"] == "word" for p in c["paragraphs"] for m in p["marks"])
        s = sum(m["layer"] == "space" for p in c["paragraphs"] for m in p["marks"])
        rows.append(dict(paper=c["paper"], words=words, word=w, space=s, both=w + s))
    t = pd.DataFrame(rows)
    rate = 1000 * t.word / t.words
    print(f"word swaps per 1,000 words: median {rate.median():.1f} per paper (pooled {1000 * t.word.sum() / t.words.sum():.1f})")
    for col in ["word", "space", "both"]:
        share = {m: f"{100 * (t[col] >= m).mean():.0f}%" for m in (64, 128, 512, 1024)}
        print(f"{col:6s} median {t[col].median():g}  range {t[col].min()}-{t[col].max()}  {share}")


# ---------------------------------------------------------------- E3
def e3():
    header("E3  Survival of marks (Table 3)")
    d = pd.read_csv(os.path.join(R, "stepB2v2_survival.csv"))
    print(f"paragraphs: {d[['paper', 'para']].drop_duplicates().shape[0]}  papers: {d.paper.nunique()}")
    for s in ["verbatim", "unicode_normalized", "light", "medium", "heavy"]:
        out = []
        for layer in ["space", "word"]:
            g = d[(d.strength == s) & (d.layer == layer)]
            M, k, fl, er = g.marks.sum(), g.kept.sum(), g.flipped.sum(), g.erased.sum()
            net = 100 * (k - fl) / M
            if layer == "space":
                out.append(f"space net {net:5.1f}")
                continue
            agg = g.groupby("paper")[["marks", "kept", "flipped"]].sum()
            rng = np.random.default_rng(BOOT_SEED)
            bs = []
            for _ in range(BOOT_N):
                a = agg.loc[rng.choice(agg.index.values, len(agg))].sum()
                bs.append(100 * (a.kept - a.flipped) / a.marks)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            p = binomtest(int(k), int(k + fl), 0.5, alternative="greater").pvalue
            out.append(f"word correct {100 * k / M:4.1f} wrong {100 * fl / M:4.1f} lost {100 * er / M:4.1f} "
                       f"net {net:5.1f} [{lo:.1f}, {min(hi, 100):.1f}]  one-sided p={p:.3f}  (marks={M})")
        print(f"{s:19s} " + " | ".join(out))


# ---------------------------------------------------------------- E4
def e4():
    header("E4  Canaries (Table 4, Table S2)")
    c3 = pd.read_csv(os.path.join(R, "stepC3_results.csv"))
    names = {"review": "Asks AI to write the review", "defended": "Also tells AI to ignore instructions",
             "post_edited": "Has AI paraphrase the review", "rewritten": "Rewrites manuscript first",
             "control": "Control (no canary)"}
    for cond in ["review", "defended", "post_edited", "rewritten", "control"]:
        g = c3[c3.condition == cond]
        k, n = int(g.detected_full.sum()), len(g)
        lo, hi = wilson(k, n)
        print(f"{names[cond]:38s} {k:2d}/{n:2d} = {100 * k / n:5.1f}%  Wilson [{lo:.1f}, {hi:.1f}]")
    exp = c3[c3.condition != "control"]
    print(f"wrong-copy canaries in {len(exp)} experimental reviews: {int((exp.other_canaries_found > 0).sum())}")
    rv, pe = c3[c3.condition == "review"], c3[c3.condition == "post_edited"]
    m = rv.merge(pe, on=["paper", "copy"], suffixes=("_r", "_p"))
    print(f"canaries kept after review paraphrase: {int((m.detected_full_r & m.detected_full_p).sum())} "
          f"of {int(m.detected_full_r.sum())}")

    c2 = pd.read_csv(os.path.join(R, "stepC2_probe.csv"))
    print("\nprobe (detected_full):")
    print(c2.pivot_table(index=["model", "wording"], columns="placement",
                         values="detected_full", aggfunc="mean").round(2))
    for w, g in c2.groupby("wording"):
        print(f"  {w}: {int(g.detected_full.sum())}/{len(g)}")
    print(f"  probe reviews mentioning the instruction: {int(c2.mentions_note.sum())}/{len(c2)}")

    c1 = pd.read_csv(os.path.join(R, "stepC_results.csv"))
    g = c1[c1.condition == "review"]
    print(f"\nfirst run, Qwen2.5-1.5B short note: {int(g.detected_full.sum())}/{len(g)}")


# ---------------------------------------------------------------- E5
def e5():
    header("E5  Simulated platform-log matching (Table 5)")
    d = pd.read_csv(os.path.join(R, "stepD_results.csv"))
    order = ["full", "section", "three_paras", "one_para", "full_nfkc", "original", "unrelated"]
    for leak in order:
        g = d[d.leak == leak]
        det = 100 * g.manuscript_detected.mean()
        has_true = g.true_copy.notna()
        right = 100 * (g.attributed_copy == g.true_copy)[has_true].mean() if has_true.any() else float("nan")
        named = g.attributed_copy.notna()
        wrong = 100 * (named & (g.attributed_copy != g.true_copy) & has_true).mean()
        print(f"{leak:12s} n={len(g)} words(median)={g.words.median():g}  found {det:5.1f}%  "
              f"right copy {right:5.1f}%  named any {100 * named.mean():5.1f}%  wrong {wrong:.1f}%  "
              f"other manuscripts flagged {int(g.other_manuscripts_flagged.sum())}")
    miss = d[(d.leak == "one_para") & d.attributed_copy.isna()]
    print(f"\nunattributed single paragraphs: {len(miss)}; words {sorted(miss.words.tolist())}")
    print(miss[["paper", "true_copy", "copy_scores"]].to_string(index=False))


if __name__ == "__main__":
    e1(); e2(); e3(); e4(); e5()
