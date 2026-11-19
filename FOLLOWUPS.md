# FOLLOWUPS

## CG-R/R-b3: zip length invariant

- Owner: hauuto.
- `codegen/data.py`, `iter_problems`: `rows` and `sizes` originate from the same Arrow batch and should have equal lengths.
- R-b3 explicitly keeps `strict=False` to preserve existing behavior.
- Consider `strict=True` only in a separately approved behavior change, with a regression test for length mismatch.

## Lan C service: CI build image (G6)

- Chua them buoc `docker build` vao `.github/workflows/ci.yml` (ngoai pham vi file cua lan C; Docker daemon local khong chay nen chua build thu image).
- Adapter `ApproachGenerator` -> `CodegenFacade` cho cho PR lan A merge; hien composition root dung `UnwiredGenerator` (job fail `LLM_UNAVAILABLE`).
- `docs/QUY-TAC-CODE.md` khong ton tai tren main tai thoi diem lam.
