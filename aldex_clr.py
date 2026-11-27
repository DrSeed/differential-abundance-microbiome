# ALDEx2-style compositional differential abundance test on a count table.
import argparse
import numpy as np
import pandas as pd


def clr(proportions):
    # Centred log-ratio: log of each part over the geometric mean of the row.
    logp = np.log(proportions)
    return logp - logp.mean(axis=1, keepdims=True)


def aldex_test(counts, groups, mc_samples=128, prior=0.5, seed=0):
    # counts: samples x taxa DataFrame; groups: array of two labels.
    rng = np.random.default_rng(seed)
    taxa = counts.columns
    X = counts.values.astype(float)
    labels = np.asarray(groups)
    uniq = np.unique(labels)
    if len(uniq) != 2:
        raise ValueError("exactly two groups required")
    g0 = labels == uniq[0]
    g1 = labels == uniq[1]

    effects = np.zeros((mc_samples, X.shape[1]))
    pvals = np.zeros((mc_samples, X.shape[1]))
    for m in range(mc_samples):
        props = np.array([rng.dirichlet(row + prior) for row in X])
        clr_vals = clr(props)
        for j in range(X.shape[1]):
            a = clr_vals[g0, j]
            b = clr_vals[g1, j]
            diff = b.mean() - a.mean()
            pooled = np.sqrt(a.var(ddof=1) + b.var(ddof=1)) + 1e-9
            effects[m, j] = diff / pooled
            pvals[m, j] = welch_p(a, b)

    eff = effects.mean(axis=0)
    pval = pvals.mean(axis=0)
    qval = benjamini_hochberg(pval)
    return pd.DataFrame({"taxon": taxa, "effect": eff, "pval": pval, "qval": qval})


def welch_p(a, b):
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(va / na + vb / nb) + 1e-12
    t = (a.mean() - b.mean()) / se
    df_num = (va / na + vb / nb) ** 2
    df_den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1) + 1e-12
    df = df_num / df_den
    return 2.0 * student_t_sf(abs(t), df)


def student_t_sf(t, df):
    # Survival function of Student t via the regularised incomplete beta.
    x = df / (df + t * t)
    return 0.5 * betainc(df / 2.0, 0.5, x)


def betainc(a, b, x):
    # Continued-fraction regularised incomplete beta, good enough for p-values.
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = lgamma(a) + lgamma(b) - lgamma(a + b)
    front = np.exp(a * np.log(x) + b * np.log(1 - x) - lbeta) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(0, 200):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d
        c = 1.0 + num / c
        if abs(c) < 1e-30:
            c = 1e-30
        f *= c * d
        if abs(1.0 - c * d) < 1e-10:
            break
    return front * (f - 1.0)


def lgamma(x):
    import math
    return math.lgamma(x)


def benjamini_hochberg(pvals):
    p = np.asarray(pvals)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0, 1)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True, help="CSV samples x taxa")
    ap.add_argument("--groups", required=True, help="CSV with columns sample,group")
    ap.add_argument("--mc", type=int, default=128)
    ap.add_argument("--out", default="aldex_results.csv")
    args = ap.parse_args()
    counts = pd.read_csv(args.counts, index_col=0)
    gdf = pd.read_csv(args.groups)
    groups = gdf.set_index(gdf.columns[0]).loc[counts.index, gdf.columns[1]].values
    res = aldex_test(counts, groups, mc_samples=args.mc)
    res.sort_values("qval").to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
