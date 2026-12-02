# Change log

## Taxi ablation notebook

- Added a standalone run-all Colab notebook for a paired fresh weight-0/weight-2
  Taxi objective control, with shared count predictions and common checkpoint rules.
- Added measured fit time/peak CUDA memory, interruption recovery, forecast W1,
  explicitly defined padded rank MSE, approximate RK2 conditional NLL and ZIP export.
- Added analytic and end-to-end CPU software checks. No new model-quality result
  or completed Colab T4 run is claimed by this code change.

## GitHub preparation

- Preserved all three existing submission-packaging commits and the original
  `submission-v1.0` tag.
- Restored the verified submission bytes and disabled automatic Git line-ending
  conversion so evidence hashes survive Windows and Linux checkouts.
- Added a GitHub README, a Colab entry link, exclusions for training artifacts,
  the supplied repository URL and an automated evidence-verification workflow.
- Added a separate GitHub submission version and a checksummed file manifest.

The existing commits record actual packaging stages. They are not a reconstructed
history of the earlier model-development or training work. Repository preparation
does not add new experiments or change the report's recorded metrics.

## Original submission snapshot

The preserved snapshot contains the LaTeX report, runnable and executed evidence
notebooks, upstream EventFlow code and extracted project modules, captured stdout,
historical validation sweeps, slides, defense scripts and attribution statements.
