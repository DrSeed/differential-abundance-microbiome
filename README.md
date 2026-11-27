# differential-abundance-microbiome

Your microbiome counts are not abundances. They are a fixed-size slice of a sequencer's attention, and if one taxon blooms, everything else *looks* like it dropped. Test for differential abundance with ordinary stats and you will manufacture false positives by the dozen. This repo shows the compositionally-honest way: CLR transforms plus ALDEx2-style resampling.

## Demo Output

![Demo](figures/demo.png)

The volcano and effect-size panels above were produced from simulated Dirichlet-multinomial data by `demo.py` — no real samples required.

## Why This Exists

Sequencing data is **compositional**: counts only carry information about *ratios*, not absolute quantities. The total read depth is an arbitrary constant imposed by the machine. That means a raw count of 500 vs 300 tells you nothing until you know what the other taxa did.

The fix is to move to log-ratio space. The centred log-ratio (CLR) divides each count by the per-sample geometric mean, then takes a log. Differences in CLR space are differences in *relative* abundance that respect the constraint. ALDEx2 wraps this in Monte Carlo sampling from a Dirichlet posterior to propagate the uncertainty of low counts.

## How It Works

1. Add a prior, draw Monte Carlo instances of the proportions from a Dirichlet posterior per sample.
2. CLR-transform each instance.
3. For every taxon, run a two-group test (Welch t) on each instance and average the effect sizes and p-values across instances.
4. Apply Benjamini-Hochberg FDR control.

## When NOT to Use This

| Situation | Use this? | Better option |
|-----------|-----------|---------------|
| 16S/shotgun count table, 2 groups | Yes | - |
| You have absolute quantification (spike-ins, flow) | No | Model absolute abundances directly |
| Continuous covariate, not 2 groups | Partly | ALDEx2 GLM mode / regression on CLR |
| Fewer than ~5 samples per group | Caution | Effect sizes over p-values; report honestly |
| Zero-inflated metabolomics | No | Methods built for that structure |

## The Uncomfortable Truth

No transform rescues a table where the true total biomass changed and you never measured it. CLR answers "which ratios shifted", which is often *not* the biological question you were asked. If a clinician wants "did Bug X go up in absolute terms", a compositional method cannot tell them — and pretending otherwise is how the field accumulated a decade of irreproducible associations.

## Quick Start

```
pip install -r requirements.txt
python demo.py
python aldex_clr.py --counts your_counts.csv --groups your_groups.csv
```

## Further Reading

- "Microbiome Datasets Are Compositional: And This Is Not Optional" by Gloor, Macklaim, Pawlowsky-Glahn and Egozcue.
- "ANOVA-Like Differential Expression (ALDEx) Analysis for Mixed Population RNA-Seq" by Fernandes, Macklaim, Linn, Reid and Gloor.
- "Analyzing Compositional Data with R" by van den Boogaart and Tolosana-Delgado.
