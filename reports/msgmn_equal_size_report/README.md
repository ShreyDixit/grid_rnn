# MSGMN Equal-Size Report

This folder is a frozen report snapshot for the completed seven-seed core
equal-size comparison.

Build:

```bash
cd reports/msgmn_equal_size_report
pdflatex main.tex
pdflatex main.tex
```

Main file:

- `main.tex`

Frozen inputs:

- `data/equal_size_multiseed_summary_snapshot.csv`
- `data/equal_size_multiseed_summary_snapshot.json`
- `data/msgmn_ablation_snapshot.csv`

Figures:

- `figures/equal_size_multiseed_nrmse.png`
- `figures/equal_size_multiseed_rank_time.png`
- `figures/msgmn_feature_ablation.png`
- `figures/msgmn_coupling_epsilon.png`
