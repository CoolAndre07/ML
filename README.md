# EventFlow with Event Types

Research seminar project by **Kamilla Farzalieva (S11)**. The project extends
EventFlow with a categorical event-type head sharing Transformer parameters
with the continuous time flow.

The recorded study evaluates StackOverflow and Taxi, plus a temporal diagnostic
on Reddit-C. Neither proposal hypothesis meets its stated cross-dataset
threshold. The implementation and the measured results are reported separately
from the experiments that remain incomplete.

## Read the report

- [LaTeX-compiled report](Report.pdf): eight pages of main text, followed by
  references and two appendices.
- [Editable LaTeX source](report/Report.tex), [bibliography](report/references.bib)
  and [build instructions](report/README.txt).
- [Presentation](defense/Slides.pdf) and [editable slides](defense/Slides.pptx).
- Defense scripts and code explanations in
  [Russian](defense/Defense_script_ru.html) and
  [English](defense/Defense_script_en.html). Download HTML files to view them.

## Recorded results

| Dataset | Time-only W1 | Candidate W1 | W1 decrease | Type accuracy | History accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| StackOverflow | 1.6684 | 1.6490 | 1.17% | 44.09% | 43.45% |
| Taxi | 3.5796 | 2.8058 | 21.62% | 45.49% | 45.38% |
| Reddit-C | 14.4938 | 14.4406 | 0.37% | Not available | Not available |

Lower W1 is better. Type metrics use matched target events: coverage is 61.31%
on StackOverflow and 95.37% on Taxi. The score therefore does not measure
classification of every true event. Reddit-C has no semantic type labels.

Approximate conditional time NLL improves by 0.2581 nats/event on Taxi and
worsens by 0.2435 nats/event on Reddit-C. StackOverflow NLL is excluded because
of eight tied gaps. The score conditions on the true future event count and
is not a complete marked-sequence likelihood. Read the report for the numerical
and experimental limitations.

Values come from saved notebook stdout, not from a new training run during
repository preparation. Machine-readable values are in
[final_results.json](evidence/final_results.json) and
[final_results.csv](evidence/final_results.csv).

## Verify the saved evidence

Requirements: Python 3.10 or later. These checks use the Python standard library;
they do not require PyTorch, datasets, a GPU or a Google account.

```bash
git clone https://github.com/CoolAndre07/ML.git
cd ML
python code/scripts/verify_package.py
```

The check verifies hashes, metric arithmetic against captured stdout, counts,
coverage, historical validation minima and Python/notebook syntax. It does not
train a model, load final checkpoints or certify an exact likelihood.

After intentional edits, stage added/removed files, refresh the manifest and
rerun verification before committing:

```bash
git add .
python code/scripts/update_checksums.py
python code/scripts/verify_package.py
git add SHA256SUMS.json
```

## Run training in Colab

For the new paired Taxi objective control, use
[Taxi_Ablation_Run_All.ipynb](https://colab.research.google.com/github/CoolAndre07/ML/blob/ablation-v1.0/code/Taxi_Ablation_Run_All.ipynb).
Select T4, run all and authorize Drive. It trains fresh weight-0/weight-2 models
with paired initialization, then exports time metrics and measured resources.
Read the [ablation protocol](code/ablation/README.md). This notebook prepares a new
experiment; no ablation result is claimed until it has actually been run.

[Open the runnable notebook in Google Colab](https://colab.research.google.com/github/CoolAndre07/ML/blob/main/code/Run_in_Colab.ipynb)

1. Select **Runtime > Change runtime type > T4 GPU**.
2. Read [code/README.txt](code/README.txt), especially checkpoint reuse.
3. Run cells in order and authorize Google Drive when prompted.

The notebook downloads the public datasets, creates directories under
`MyDrive/QQQ`, and executes StackOverflow, Taxi and Reddit in sequence. Training
can take several hours. No measured training wall-clock or peak-VRAM benchmark
was preserved in the original run.

The default historical protocol permits reuse of compatible checkpoints. An
independent fresh run requires a clean Drive artifact root as explained in the
code README; do not silently mix old and new runs. The unchanged
[executed evidence notebook](evidence/executed_final_notebook.ipynb) is separate
from the runnable source notebook.

The upstream code is pinned to commit
`4c29a74ce9ed31405d1d247a9444d3259ea17b8d`, recovered from saved stdout.
[Environment records](code/environment_recorded.json) distinguish known
versions from unrecorded dependencies. Historical dataset revisions and a
complete dependency freeze were not retained, so bit-identical reruns are not
promised. No raw datasets or model checkpoints are redistributed here.

## Rebuild figures and report

```bash
python -m pip install -r code/requirements-figures.txt
python code/scripts/rebuild_figures.py
```

Generated vector figures go to `generated_figures/`, preserving the frozen
evidence. To compile the supplied report, run from `report/`:

```bash
tectonic Report.tex
```

Alternatively use pdfLaTeX, BibTeX, then pdfLaTeX twice, or upload the report
source folder to Overleaf. The tracked report is already compiled.

## Repository map

| Path | Contents |
| --- | --- |
| `code/eventflow/` | Pinned upstream code and four extracted project modules |
| `code/notebook_cells/` | Training/evaluation cell excerpts that depend on notebook globals |
| `code/configs/` | Documented dataset and run settings |
| `evidence/` | Executed notebook, stdout, metric tables and historical validation logs |
| `report/` | LaTeX source, bibliography, figures and compiled manuscript |
| `defense/` | Slides and Russian/English defense scripts |
| `planning/` | Original proposal and paper selection, preserved unchanged |
| `response/` | Review-response status |

## Attribution and remaining work

EventFlow is by Gavin Kerrigan, Kai Nelson and Padhraic Smyth. Its code retains
the [upstream MIT license](code/eventflow/LICENSE). Project-specific additions
and substantial Codex assistance are disclosed in
[CONTRIBUTION_STATEMENT.txt](CONTRIBUTION_STATEMENT.txt).

Remaining scientific gaps include a clean isolating ablation, repeated seeds,
the proposal's MSE/resource table, and unavailable final labeled checkpoint
binaries. Historical weight sensitivity is included but does not replace a
clean isolation of the modification. These gaps are disclosed in the report.

No peer reviews or instructor comments have been supplied, so there is no
completed author response yet. The original review package and the first three
packaging commits are retained; new repository preparation commits do not
represent historical model-development experiments.

## Version history

- `submission-v1.0`: preserved original local submission snapshot.
- `github-submission-v1.0`: repository preparation snapshot.

Use the [commit history](https://github.com/CoolAndre07/ML/commits/main) and
tags to identify the inspected version. For Moodle, see
[the upload guide in Russian](SUBMISSION_GUIDE_RU.txt).
