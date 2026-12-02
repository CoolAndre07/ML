EventFlow marked extension - code snapshot v1.0

MAIN ENTRY POINT
Open Run_in_Colab.ipynb in Google Colab. Select Runtime > Change runtime type > T4 GPU.
Choose Runtime > Run all, authorize Drive when prompted, and keep the notebook open.
The notebook downloads datasets and executes StackOverflow, Taxi and Reddit in order.
No manual edits are required for its default protocol. Expect a multi-hour run; no
validated fixed wall-clock or peak-memory estimate exists in the historical record.
The user observed runs around five hours; this is a planning allowance, not a benchmark.

DATA AND STORAGE
Create or use MyDrive/QQQ. The notebook creates dataset and marked_run_XX directories.
StackOverflow and Taxi come from easytpp/stackoverflow and easytpp/taxi on Hugging Face.
Reddit-C comes from the official triangular-tpp URL in cell 84. It has NO semantic marks.
No raw datasets or model checkpoints are redistributed in this archive.
For an independent fresh run, use a separate Google account/Drive workspace whose
MyDrive/QQQ contains no old marked_run_XX directories. The default protocol deliberately
allows reuse of compatible count/time-only/Reddit checkpoints and compares a fresh
seed-123 candidate to a prior candidate on validation. Do not mix artifacts silently.
Dataset snapshots/revisions from the reported run were not recorded. New downloads
and re-execution can produce different metrics; saved evidence is the reported result.

VERSIONS
The runnable notebook pins the upstream commit recovered from saved stdout:
4c29a74ce9ed31405d1d247a9444d3259ea17b8d.
requirements-colab.txt contains the original direct pins plus unrecorded dependencies.
environment_recorded.json separates known versions from unknown ones. Use the appended
metadata cell to preserve pip freeze and runtime metadata after future runs.

CODE LAYOUT
eventflow/ contains the inherited upstream implementation with its MIT license plus
four project modules extracted from cells 13/20/21/22 and the Gaussian patch in cell 24.
Training adapters and forecast/NLL implementations also live in notebook_cells/ as
readable cell excerpts; they depend on notebook globals and are not standalone CLIs.
configs/ documents actual run settings; the notebook is the executable entry point.

EXACT COMMANDS THAT DO NOT TRAIN
From the submission_package root:
  python code/scripts/verify_package.py
  python code/scripts/rebuild_figures.py
Generated copies go to generated_figures/; frozen report/evidence figures are preserved.
To rebuild the report from report/ with a TeX installation:
  tectonic Report.tex
or pdflatex Report.tex, bibtex Report, then pdflatex Report.tex twice.

ATTRIBUTION AND LIMITS
See CONTRIBUTION_STATEMENT.txt and source_manifest.json. Packaging syntax/data checks
do not establish a fresh GPU run or a correct exact likelihood. The report documents
missing isolating ablations, seed coverage, tied timestamps, limited NLL diagnostics,
and Reddit checkpoint selection. No unperformed experiment is claimed.
