# Phase 3B/3C update notes
Overlay these files on the existing repository after backing it up. Do not delete original root-level outputs. The three archived ablation files are byte-identical copies from the audit ZIP. Existing primary evidence and manuscript files are not replaced. Review git diff before committing.

Tests executed: syntax compilation of all updated Python files; frozen feature mapping on a synthetic 252-name list with reversed order; missing-feature rejection; direct execution guard; runner help; byte equality of ablation copies. Full AWID3 execution, dynamic training, and installation on Windows were not tested. Preprocessing now recognizes pandas string dtype as well as object dtype; exact original matrix equivalence remains unverified.
