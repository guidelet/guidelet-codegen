# FOLLOWUPS

## CG-R/R-b3: zip length invariant

- Owner: hauuto.
- `codegen/data.py`, `iter_problems`: `rows` and `sizes` originate from the same Arrow batch and should have equal lengths.
- R-b3 explicitly keeps `strict=False` to preserve existing behavior.
- Consider `strict=True` only in a separately approved behavior change, with a regression test for length mismatch.
