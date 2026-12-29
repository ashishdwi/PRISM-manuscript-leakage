# =============================================================
# STEP A - Collusion-resistant fingerprint codes (Table 5)
# PRISM paper. Runs on CPU in Colab or Kaggle (no GPU needed).
#
# What it does:
#   1. Gives each reviewer copy a secret binary codeword (Tardos code).
#   2. Simulates c reviewers who combine their copies to hide (collusion).
#   3. Simulates paraphrasing that destroys some fingerprint bits.
#   4. Runs the accusation test and measures:
#        - catch rate: at least one colluder is correctly identified
#        - false-accusation rate: an innocent reviewer is wrongly accused
#
# How to run in Colab:  upload this file, then in a cell run
#     !python stepA_tardos_simulation.py
# Results are saved to stepA_results.csv
# =============================================================

import numpy as np
import pandas as pd
import time

rng = np.random.default_rng(seed=42)          # fixed seed -> reproducible

# ---------------- settings you can change ----------------
COALITION_SIZES = [1, 2, 3, 5]                # c = number of colluding reviewers
CODE_LENGTHS    = [64, 128, 256, 512, 1024]   # m = fingerprint bits per copy
EPSILON         = 1e-3                        # target false-accusation probability
ERASE_RATES     = [0.0, 0.3]                  # share of bits destroyed by paraphrasing
STRATEGIES      = ["majority", "random", "interleave"]
N_REVIEWERS     = 5                           # copies sent for one manuscript
N_INNOCENT_EXTRA = 2000                       # extra innocent copies, to measure false accusations precisely
TRIALS          = 300                         # repetitions per setting (value used in the paper)
# -----------------------------------------------------------


def tardos_biases(m, c):
    """Secret bias p_j for each bit, drawn from the arcsine distribution
    cut to [t, 1-t] with t = 1/(300c) (Tardos 2008)."""
    t = 1.0 / (300 * c)
    r_low, r_high = np.arcsin(np.sqrt(t)), np.arcsin(np.sqrt(1 - t))
    r = rng.uniform(r_low, r_high, size=m)
    return np.sin(r) ** 2


def make_codewords(n, p):
    """Each copy gets bit j = 1 with probability p_j."""
    return (rng.random((n, len(p))) < p).astype(np.int8)


def collude(X_coal, strategy):
    """The colluders build one leaked copy from their own copies.
    Where all their copies agree, they cannot change the bit (marking assumption)."""
    c, m = X_coal.shape
    if strategy == "majority":
        y = (X_coal.mean(axis=0) >= 0.5).astype(np.int8)
    elif strategy == "random":
        pick = rng.integers(0, c, size=m)
        y = X_coal[pick, np.arange(m)]
    elif strategy == "interleave":
        y = X_coal[np.arange(m) % c, np.arange(m)]
    else:
        raise ValueError(strategy)
    return y


def symmetric_scores(X, y, p, observed):
    """Symmetric Tardos accusation score (Skoric et al. 2008).
    Positions erased by paraphrasing (observed == False) are skipped."""
    a = np.sqrt((1 - p) / p)       # reward when copy has 1 and leak has 1
    b = np.sqrt(p / (1 - p))       # reward when copy has 0 and leak has 0
    y1 = (y == 1) & observed
    y0 = (y == 0) & observed
    S = (X * y1 * a).sum(1) - ((1 - X) * y1 * b).sum(1) \
        + ((1 - X) * y0 * b).sum(1) - (X * y0 * a).sum(1)
    return S


def threshold(m_observed, eps):
    """Accusation threshold. Each innocent score term has mean 0 and variance 1,
    so we use a Gaussian-tail threshold Z = sqrt(2 * m * ln(1/eps)).
    The simulation checks empirically that innocent copies stay below it."""
    return np.sqrt(2 * m_observed * np.log(1 / eps))


rows = []
start = time.time()
for c in COALITION_SIZES:
    for m in CODE_LENGTHS:
        for erase in ERASE_RATES:
            for strategy in STRATEGIES:
                if c == 1 and strategy != "majority":
                    continue                     # strategies only matter for c >= 2
                caught = false_acc = innocent_tested = 0
                for _ in range(TRIALS):
                    p = tardos_biases(m, c)
                    n_total = N_REVIEWERS + N_INNOCENT_EXTRA
                    X = make_codewords(n_total, p)
                    coal = rng.choice(N_REVIEWERS, size=c, replace=False)
                    y = collude(X[coal], strategy)
                    observed = rng.random(m) >= erase
                    S = symmetric_scores(X, y, p, observed)
                    Z = threshold(observed.sum(), EPSILON)
                    accused = S > Z
                    is_coal = np.zeros(n_total, bool); is_coal[coal] = True
                    caught += accused[is_coal].any()
                    false_acc += accused[~is_coal].sum()
                    innocent_tested += (~is_coal).sum()
                rows.append(dict(
                    coalition_c=c, code_length_m=m, erase_rate=erase,
                    strategy=strategy,
                    catch_rate=caught / TRIALS,
                    false_accusation_rate=false_acc / innocent_tested,
                    epsilon_target=EPSILON))
    print(f"done c={c}  ({time.time()-start:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv("stepA_results.csv", index=False)

# Compact view for Table 5: worst case over strategies, no erasure
t5 = (df[df.erase_rate == 0.0]
      .groupby(["coalition_c", "code_length_m"])
      .agg(catch_rate_worst=("catch_rate", "min"),
           false_accusation_max=("false_accusation_rate", "max"))
      .reset_index())
pd.set_option("display.width", 120)
print("\nTable 5 draft (worst case over collusion strategies, no paraphrasing):")
print(t5.to_string(index=False))
print("\nFull results saved to stepA_results.csv")
