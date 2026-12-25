# Add Lộc's Package A sections to the group report

**Source:** `minhton-mcs/math-of-computing`, existing shared `report/sections/` LaTeX layout. Prepared 24 December 2026.

## Windows / GitHub Desktop (recommended)

1. In GitHub Desktop, select repository `math-of-computing` and **your own** branch (e.g. `loc/package-a-optimizer-arena`). If currently on `master`, create/switch to a personal branch first.
2. Open **Repository > Show in Explorer**. The opened folder containing `pyproject.toml` is the repository root.
3. Extract this ZIP. Double-click `UPLOAD_LOC_REPORT_WINDOWS.bat`. It will look for the usual folder under `Documents\GitHub`; if not found, paste the full path of the repository folder from Explorer.
4. The script replaces **only Lộc-owned subsections** inside the four shared files, keeping the other members' sections untouched. It also copies two images. It creates backups **inside the extracted ZIP folder**, not the repository.
5. Return to GitHub Desktop: verify **six** changed files (four `.tex`, two `.png`) and no surprising changes. In particular, do not replace the entire common report with an individual Word document.
6. Commit summary: `Complete Loc Package A LaTeX report sections`; click **Commit to loc/...**, **Push origin**, then **Create Pull Request** targeting `master`. Ask Minh to review before merge.

## Exact target files

- `report/sections/02-foundations.tex` — GD, Heavy-ball, Nesterov, Quadratic.
- `report/sections/03-design.tex` — P01, P02, P03, P04.
- `report/sections/04-results.tex` — P01, P02, P03, P04.
- `report/sections/05-discovery.tex` — Lộc's discoveries.
- `report/assets/loc-p01-loss.png`
- `report/assets/loc-p02-loss.png`

## Optional local compilation

From the repository root, in a system with TeX Live / latexmk:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The `report` is a **shared 10–15-page group document**; the standalone Word document is for personal review only. The numerical claims distinguish saved local experiments from the problem checkers verified in the project documents. As of this package, no full LaTeX compilation was verified in the actual GitHub clone.

## Review checklist

- P01–P04 proofs and labels correctly cross-reference existing chapter numbers.
- Both graphs render and appear near P01/P02.
- All other teammates' parts remain unchanged.
- Build is within the required page count and bibliography compiles.
- For P01 / P02, do not infer exact parameter contraction by fitting the **loss** slope; the bound concerns parameter error.
