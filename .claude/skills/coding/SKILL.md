---
name: coding
description: Rules for writing, patching and reviewing Python or C code in Yijie's projects (cosmolike, Cocoa, analysis scripts). Use whenever code is written or changed.
---

# Coding

## Rules

1. Write Python and C code that people can easily understand: good comments and documentation, and a structure as simple as possible.
2. Optimize for speed (Python: vectorize; C: OpenMP threads, etc.).
3. Handle edge cases carefully, but within physical reason. For example, if a model fails at Omega_m ~ 0.000001, that is fine: we will never examine a cosmology with so little matter.
