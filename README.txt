EventFlow marked extension - review submission v1.0

START HERE
Report.pdf is the LaTeX-compiled report for review. Its main text is eight pages;
references and optional appendices add three pages. It reports saved experimental
evidence, not a new training run. Read SUBMISSION_GUIDE_RU.txt for upload instructions.

CONTENTS
report/                 LaTeX source, bibliography, figures and compilation instructions
code/                   Source snapshot, runnable Colab notebook, configs and commands
evidence/               Unchanged executed notebook, stdout, metric tables and old sweeps
CONTRIBUTION_STATEMENT.txt
                        Inherited code, project additions, AI assistance and limits
defense/                Synchronized slides in PPTX/PDF and Russian/English scripts
planning/               Original proposal and paper-selection files, preserved unchanged
response/               Response status; no reviews or instructor comments supplied yet
SHA256SUMS.json          File hashes for this package
Submission_Source.bundle
                        Local Git snapshot and version tag, not a public repository URL

QUICK CHECK (Python 3.10+, no ML dependencies or GPU)
  python code/scripts/verify_package.py
FIGURES (requires reportlab)
  python -m pip install reportlab
  python code/scripts/rebuild_figures.py
Generated copies go to generated_figures/; frozen report/evidence figures are preserved.
REPORT (from report/ with a TeX installation)
  tectonic Report.tex
Alternatively use pdfLaTeX + BibTeX as described in report/README.txt.
TRAINING
Open code/Run_in_Colab.ipynb in a Colab T4 GPU runtime and run cells in order.
Read code/README.txt first for Drive storage and checkpoint reuse behavior.

VERSIONED SOURCE
To inspect the local immutable snapshot:
  git clone Submission_Source.bundle eventflow-submission
  git -C eventflow-submission checkout submission-v1.0
The author's repository URL has not been supplied. This bundle provides an offline
version record; it does not claim that a public repository has been created.

STATUS AND LIMITS
This is a review package with explicit scientific and administrative gaps. No clean
isolating ablation or three-seed rerun was performed during packaging. The original
run lacks full dependency/data revision records and measured wall-clock/peak VRAM.
Final labeled joint checkpoint binaries are not available locally. Neither proposal
hypothesis is supported. All such limits remain visible in the report.
Author response cannot be completed before the two reviews and instructor feedback
arrive. The final archive must then be revised and include the actual response.
No experiment result, reviewer comment, repository URL or approval is fabricated.
