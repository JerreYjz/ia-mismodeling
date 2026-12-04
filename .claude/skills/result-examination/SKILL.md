---
name: result-examination
description: Checks that a result behaves as expected before it is reported. Use every time a plot, table, fit or data vector is produced.
---

# Result examination

## Rules

Examine the results every time a plot or table is produced. For example:

1. If the figure of bias decreases as k_max increases, or Delta chi2 decreases as k_max increases or as theta_min decreases, either the code or the setup has a problem, or errors cancel somewhere in the sum.
2. A kink in a data vector probably means an issue. It must be a kink in physical scale: a jump at the boundary between two redshift bins is not a kink, only a result of how the data vector is laid out. A kink within one bin is probably a problem; find out how it is produced.
3. More complex models should give a smaller (better) figure of bias, through more modeling freedom, more physical reasoning, higher-order expansions, etc. For example, I generally expect TATT to do better than NLA. This may not always hold, but when a result suggests that NLA does better than TATT, or anything similar, scrutinize it more: look at how the bias or Delta chi2 accumulates, etc.
