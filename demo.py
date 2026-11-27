# Self-contained demo: simulate a Dirichlet-multinomial count table and run ALDEx-style testing.
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aldex_clr import aldex_test


def simulate(n_per_group=15, n_taxa=40, depth=5000, n_truly_diff=8, seed=1):
    rng = np.random.default_rng(seed)
    base = rng.gamma(shape=0.6, scale=2.0, size=n_taxa) + 0.1
    base0 = base.copy()
    base1 = base.copy()
    diff_idx = rng.choice(n_taxa, size=n_truly_diff, replace=False)
    log_fc = rng.normal(0, 1.4, size=n_truly_diff)
    base1[diff_idx] = base1[diff_idx] * np.exp(log_fc)

    rows = []
    labels = []
    for grp, b in [("control", base0), ("case", base1)]:
        for _ in range(n_per_group):
            props = rng.dirichlet(b)
            counts = rng.multinomial(depth, props)
            rows.append(counts)
            labels.append(grp)
    cols = ["taxon_%02d" % i for i in range(n_taxa)]
    idx = ["sample_%03d" % i for i in range(len(rows))]
    df = pd.DataFrame(rows, index=idx, columns=cols)
    truth = np.zeros(n_taxa, dtype=bool)
    truth[diff_idx] = True
    return df, np.array(labels), truth


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    counts, groups, truth = simulate()
    res = aldex_test(counts, groups, mc_samples=64, seed=7)
    res["truly_diff"] = truth
    res = res.sort_values("qval").reset_index(drop=True)
    res.to_csv("results/summary.csv", index=False)

    sig = res["qval"] < 0.1
    neglogp = -np.log10(res["pval"].clip(lower=1e-12))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.scatter(res.loc[~sig, "effect"], neglogp[~sig], c="grey", alpha=0.6, label="q >= 0.1")
    ax.scatter(res.loc[sig, "effect"], neglogp[sig], c="crimson", label="q < 0.1")
    ax.axhline(-np.log10(0.05), ls="--", c="black", lw=0.8)
    ax.set_xlabel("CLR effect size (case vs control)")
    ax.set_ylabel("-log10 p-value")
    ax.set_title("Volcano plot")
    ax.legend()

    ax = axes[1]
    order = np.argsort(res["effect"].values)
    colours = np.where(res["truly_diff"].values[order], "seagrey", "lightsteelblue")
    colours = np.where(res["truly_diff"].values[order], "seagreen", "lightsteelblue")
    ax.barh(range(len(res)), res["effect"].values[order], color=colours)
    ax.set_yticks([])
    ax.set_xlabel("CLR effect size")
    ax.set_title("Effect sizes (green = truly differential)")

    fig.tight_layout()
    fig.savefig("figures/demo.png", dpi=120)

    detected = res.loc[sig, "truly_diff"]
    tp = int(detected.sum())
    fp = int((~detected).sum())
    print("detected %d taxa at q<0.1: %d true, %d false" % (sig.sum(), tp, fp))
    print("wrote figures/demo.png and results/summary.csv")


if __name__ == "__main__":
    main()
