# Taxi objective ablation

[Run all in Colab](https://colab.research.google.com/github/CoolAndre07/ML/blob/ablation-v1.0/code/Taxi_Ablation_Run_All.ipynb)

Select T4 GPU, run every cell in order and authorize Drive. No manual code edits,
prior checkpoints or dataset uploads are needed. The numbered notebook has 11
code cells with Russian instructions. Run one session at a time for a Drive root.

## Predefined comparison

- Taxi train/validation/test: 1400/200/400 sequences. Official train/dev/test JSON
  is downloaded from fixed revision `31af59ee1ae184b5b7abbf0094099b1172d66e2a`.
  The combined content hash is checked against the locally verified Taxi data.
  No datasets/Arrow/Hugging Face SDK upgrade or raw-data upload is needed.
  Times are rounded to ten decimal places to reproduce the saved Hugging Face
  JSON-reader representation exactly; original JSON files are retained unchanged
  in the data cache. Diagnostic tensors then preserve those values in float64.
- One fresh shared count model, trained for 30 epochs with seed 9123.
- Two fresh marked models with seed 123, weights 0 and 2, 30 epochs, batch size 32,
  Adam at 0.001, no weight decay, gradient clipping at 1, FP32.
- The same 128/256, 6-layer, 4-head architecture, historical mark inputs, initial
  tensor hash, per-epoch permutation and per-batch random seed in both arms.
  Both forward paths are evaluated even when the mark-loss coefficient is zero.
- Both checkpoints are selected by the same temporal validation-flow loss with
  fixed random draws. No test-based model/decoder/step selection or early stopping.

This isolates the coefficient of the auxiliary mark loss. It does not isolate
the presence of historical marks, reproduce a shared/separate-encoder ablation,
or establish robustness across training seeds. The mark head is deliberately
untrained at weight zero. No mark-accuracy claim is made by this experiment.

## Evaluation

Forecasts use a shared predicted count, shared Gaussian noise and 25 Euler steps.
W1 is the normalized counting-sequence distance (sum of ordered absolute errors
with the shorter sequence padded by the forecast endpoint). Count MAE is common
to the arms because the count model is shared. The supplemental MSE averages
squared end-padded rank errors per sequence, then averages sequences. It is not
claimed to replicate a paper metric with a different or unspecified convention.

The approximate time NLL conditions on the true future event count and excludes
future marks. Its prior is iid standard Gaussian in unconstrained coordinates,
with the finite-window stick-breaking Jacobian. Reverse integration uses genuine
spatial-midpoint RK2 and two fixed Rademacher Hutchinson probes. The first 16
validation sequences check 16/32, then 32/64 steps if needed. A common resolution
is used for both arms. The prespecified stability tolerance is 0.05 nats/event
plus 5% of the finer estimate. Clipping, non-finite values or a failed diagnostic
mark NLL invalid; finite resolution/probe checks do not certify exact likelihood.

The evaluation cutoff uses the record's last timestamp, matching the earlier
offline window rule; this is not a general online deployment protocol.

Both arms are new. Their common time-loss checkpoint rule, raw PyTorch loop,
count-horizon input and proper RK2 calculation differ from aspects of the old
run. Compare arms within this experiment; keep original report tables separate.

## Saving and interruption

Outputs are stored under `MyDrive/QQQ/taxi_ablation_v1/<protocol hash>/`.
The hash covers settings, data, source files, relevant package versions and GPU.
Old `taxi/marked_run_*` checkpoints are never loaded. Resume checkpoints are
saved every five epochs; best models are saved whenever validation improves.
Running all again resumes that exact protocol, potentially repeating up to four
epochs after interruption. Completed matching components are reused explicitly.

`taxi_ablation_results.zip` contains JSON/CSV metrics, logs, source copies,
per-sequence forecasts/NLL, resource measurements, protocol and checkpoint hashes.
The model checkpoints remain on Drive outside the ZIP. Send the ZIP to update
the report, including when there is no improvement or NLL is invalid.

Fit time includes validation/checkpoint overhead and excludes data setup and
test evaluation. Training-loop time is also reported. Peak allocated and reserved
CUDA memory are reset for each component and accumulated across resume segments.
Shared count-model cost is reported separately. These measurements apply only
to the new runs, not to the historical experiments.

## Verification

The local CPU checks exercise a tiny synthetic one-epoch experiment, paired
initialization, gradients, resumption, forecasts, NLL and ZIP export. An analytic
linear field verifies RK2 direction and trace accumulation. A separate local
preflight used the full default architecture on actual Taxi data. These are
software checks, not completed T4 experiments or model-quality evidence.

```bash
python code/ablation/test_ablation.py
```

Colab retains its preinstalled CUDA-enabled PyTorch. Dependencies are in
`requirements.txt`; run-specific versions and code/data fingerprints are saved.
The seed controls follow the [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html).
