# Presentation Script

## Extending EventFlow to Model Event Types

**Speaking language:** English  
**Estimated delivery time:** 9–11 minutes

## How to use this script

Present slides 1–14 in about 9–11 minutes at a comfortable pace. Slides 15–18 are backups for questions. Do not read every table entry: state the main comparison and its implication. The presentation script is followed by defense questions and a short code walkthrough.

## Main presentation script

### Slide 1. Extending EventFlow

Hello. This project tests whether EventFlow can be extended to predict not only when future events happen, but also what type each event has. For a sequence of user actions, the model should answer two questions: when will events occur within a future window, and what types will they have?

### Slide 2. What the EventFlow paper investigates

The source paper is EventFlow: Forecasting Temporal Point Processes with Flow Matching, by Gavin Kerrigan, Kai Nelson, and Padhraic Smyth, published at AISTATS 2026. It studies irregular event sequences: given a history, how can we generate an entire future segment? Autoregressive prediction can accumulate errors when events are generated one at a time. The authors propose non-autoregressive flow matching. On seven real-world forecasting datasets, their sequence-distance error is 20–53 percent lower than the nearest baseline, with results reported over five seeds. These are the authors’ results, not results from our extension, and the percentage is not an NLL improvement.

### Slide 3. How the source method works

The method separates event counts from event times. A Transformer encodes history, and a separate model defines the future-count distribution. For a chosen count, a reference sequence is transported towards the data distribution by a learned vector field. Training pairs sequences with equal counts through balanced coupling and regresses the velocity. Generation solves an ODE, updating all future time positions at each step. Non-autoregressive therefore does not mean one network call. The paper also studies generation without observed history. Its scope is event times; event categories are left for future work. That limitation motivates our proposal.

### Slide 4. Two falsifiable hypotheses

The proposal sets two hypotheses. First, joint training of times and event types should reduce time NLL by at least ten percent compared with a time-only model on at least two of three datasets. Second, event-type accuracy should reach at least seventy percent and exceed a history-only baseline. These thresholds were specified in advance, so the experiments can also show that a hypothesis is not supported.

### Slide 5. What the proposal set out to test

The proposal considered ten improvement directions. I selected support for event types because the original model focuses on event times. Adaptive time reparameterization ranked second and missing-event robustness ranked third. These were alternative directions, not a list of completed experiments. The selected idea was to share Transformer weights between temporal and categorical tasks, allowing time-type dependencies to potentially help both. The plan included three datasets, validation-based loss weighting, three seeds if compute allowed, and ablations isolating shared representations and joint training. The success thresholds remain those shown on the previous slide.

### Slide 6. What we implemented

The implementation adds four main components. First, the data pipeline loads times and categories together and preserves their alignment through padding and sorting. Second, the Transformer gains category embeddings and a discrete output head; time and type paths share weights. Third, the network learns to reconstruct masked types alongside the temporal vector field, with a final type-loss weight of two on labeled datasets. Fourth, evaluation includes a time-only model, history baselines on identical matched targets, coverage, and numerical conditional NLL. Type support extends the model capability. Measured gains are a separate question: Taxi improves temporally and type gains are small, while the overall proposal thresholds are not reached. Implementing these components does not by itself establish better predictive quality.

### Slide 7. The forecasting pipeline

First, a Transformer encodes the event history. A separate count model predicts how many future events will occur. A flow model then generates their times, while a discrete head predicts each event type. The goal is to generate the future sequence as a whole instead of predicting one event at a time.

### Slide 8. Datasets and splits

The experiment uses StackOverflow, Taxi, and Reddit AskScience. A fresh candidate was trained on a T4 for 30 epochs with seed 123 and compared with the previous checkpoint on validation; settings were not selected on the test set. The split sizes used for StackOverflow and Taxi differ from the planned 80/10/10 split in the proposal. The version of Reddit-C used here has no event-type labels, so it can only contribute to the time evaluation.

### Slide 9. Evaluation metrics

For event times, I report NLL and W1. Conditional NLL numerically estimates the density of observed event times, conditional on the true number of future events. W1 compares generated and observed times. Count MAE measures the error in the predicted event count. For event types, I report accuracy and Macro-F1. I also report match coverage: the fraction of true target events that could be matched to generated events.

### Slide 10. Time forecasts using W1

W1 results vary by dataset. On StackOverflow, W1 decreased from 1.668 to 1.649, an improvement of about 1.17 percent. On Taxi, it decreased from 3.580 to 2.806, about 21.62 percent. On Reddit-C, the time candidate was slightly better: 14.441 compared with 14.494, a decrease of about 0.37 percent. These data have no semantic type labels. W1 adds context, but it does not replace the proposal’s NLL criterion.

### Slide 11. Event-type prediction

On StackOverflow, the joint model reached 44.09 percent accuracy, compared with 43.45 percent for the history baseline. On Taxi, the scores were 45.49 and 45.38 percent. Macro-F1 was also slightly higher than the baseline on both datasets. This is a small positive difference, but accuracy remains well below the 70 percent threshold, so the event-type hypothesis is not supported. Match coverage was about 61 percent on StackOverflow and 95 percent on Taxi.

### Slide 12. Time NLL and the hypothesis result

On Taxi, the joint model’s NLL was minus 0.5974 nats per event, compared with minus 0.3393 for the time-only baseline. The difference is minus 0.258 nats per event; under the notebook’s percentage formula, this is a 76.09 percent reduction. The formula uses the absolute baseline value because continuous-density NLL can be negative.

On Reddit-C, the candidate was 11.31 percent worse than the baseline. Since type labels are unavailable, this temporal comparison does not test the benefit of mark supervision. StackOverflow NLL is invalid: after preserving the original timestamp precision, the diagnostic found eight consecutive event pairs with identical timestamps in the source data. This transform cannot correctly score those ties as continuous times. Therefore, only Taxi passes the time criterion, while the proposal requires at least two of three datasets. The hypothesis is not supported.

### Slide 13. Conclusions and limitations

The final experiment does not support either hypothesis at its stated threshold. Taxi shows an improvement in time NLL, and the joint model slightly exceeds the history baseline for event types on StackOverflow and Taxi. However, the time criterion passes on only one dataset, and type accuracy remains below seventy percent.

The results should be interpreted with several limitations in mind: one selected new seed, split sizes that differ from the proposal, no event-type labels in Reddit-C, and low match coverage on StackOverflow. Repeated timestamps also limit the use of continuous NLL on StackOverflow.

### Slide 14. Sources and closing

The main reference is the EventFlow paper published at AISTATS 2026. The hypotheses and thresholds come from my project proposal. The main conclusion is that joint modeling showed some individual improvements, but the experiments do not provide evidence that the proposal’s hypotheses are supported. Thank you.

## Backup slide scripts

### Slide 15 — How conditional time NLL is computed

Both models use the same held-out history and forecast horizon. This evaluation conditions on the observed number of future events. Stick-breaking maps ordered times to unconstrained coordinates. We then integrate the learned flow backwards towards its Gaussian prior, accounting for volume change along the ODE and the time-transform Jacobian. This gives a numerical conditional NLL estimate. The flow-matching training loss is a different quantity. Eight zero-length gaps in StackOverflow violate the transform assumptions, so its NLL is excluded.

### Slide 16 — How event-type accuracy is formed

For forecasting, the count model predicts the number of events. The joint model generates times and types. Hungarian matching pairs predictions with observations by time distance, and type metrics use those pairs. The history baseline is evaluated on the same true target events. Coverage is 61.31 percent on StackOverflow and 95.37 percent on Taxi. Therefore, accuracy describes matched events; missed events must also be considered through coverage and count error.

### Slide 17 — Detailed event-type results

StackOverflow accuracy is 44.09 percent versus 43.45 for the baseline, and Macro-F1 is 0.0524 versus 0.0365. Taxi accuracy is 45.49 percent versus 45.38, and Macro-F1 is 0.1274 versus 0.1180. These are small improvements, but neither dataset reaches 70 percent accuracy. Low Macro-F1 also indicates weak performance when classes receive equal weight. Reddit is excluded because its event-type labels are unavailable.

### Slide 18 — Proposal commitments and completed scope

This backup slide compares the plan with the completed study. Joint time-type modeling was implemented, but the available Reddit data have no category labels, contrary to the proposal assumption that all three datasets would provide marks. Final time evaluation reports W1 and numerical conditional NLL; there is no completed MSE table promised in the proposal; the paper’s main forecasting result uses sequence distance. The history comparator uses recent category features rather than a separate neural classifier on the same encoder as originally planned. A fresh seed-123 candidate was compared with a previous checkpoint on validation, but this is not three independent runs summarized by mean and standard deviation. Shared-versus-separate and frozen-time ablations are absent from the current notebook. The final run fixes weight 2.0 and cannot establish a full weight-sensitivity curve. These limitations narrow the conclusion while preserving the implemented extension and observed results.

## Answers to questions after the talk

### 1. What is the project contribution

I tested an extension of EventFlow from predicting times to predicting times and event categories. The experimental pipeline adds label handling, a discrete prediction head, masked-type training, and evaluation against a history baseline. It also implements conditional time-NLL estimation for comparison with a time-only model. This is an extension and experimental study; the original EventFlow method belongs to the paper authors.

### 2. What are the inputs and outputs

The inputs are event times and available event categories before a cutoff, together with a forecast horizon. The output is a predicted count and a sequence of time-type pairs within that horizon. For Reddit, only time-related results are available.

### 3. What is a temporal point process and a mark

A temporal point process describes events at irregular times. A mark is a category attached to an event. A message text or embedding is not automatically a mark: this experiment requires discrete class labels.

### 4. How does flow matching work

The model learns to transform noise into coordinates for observed future times. During training, both noise and the target example are known, so a target velocity can be constructed. During generation, a numerical solver follows the learned velocity field from noise towards a future sequence.

### 5. Which distribution is used and where is lambda

The final time-flow configuration starts from a Gaussian prior. The learned transformation defines the output distribution, so generated times need not be normally distributed. A Poisson intensity lambda and the mark-loss weight are different parameters. This configuration does not fit a single exponential distribution as the full distribution of future times.

### 6. How are event types learned

Some target types are replaced with a MASK token. The discrete head predicts category logits and reconstructs hidden types using weighted cross-entropy. The time component learns the flow velocity. The combined loss is L = L_time + w × L_mark. The final labeled-data setting uses w = 2.0; Reddit uses w = 0 because it has no type labels.

### 7. What is NLL and why can it be negative

NLL is the negative log density assigned to observed times. Lower values are better under the same protocol and time scale. A continuous density can exceed one, so NLL can be negative. The difference in nats per event is a direct comparison. Percentage changes depend on the chosen convention and time scale.

### 8. How is your NLL calculated

The quantity is p(future times | history, true future count). Observed times are encoded with logistic stick-breaking, and the flow is numerically integrated backwards towards a Gaussian prior. A Hutchinson estimator with two random probes estimates divergence; the time-transform Jacobian is then included. The code compares 16 and 32 steps on one validation batch and uses 64 if needed. This is a limited numerical stability check, not a proof of accuracy across the entire dataset. Count NLL is reported separately.

### 9. Is it the full model likelihood

The main time metric conditions on the true future count and does not include type likelihood. The notebook separately reports count NLL and a count-time sum per sequence. These quantities should not be confused with time NLL per event. Ordinary forecasting does not receive the true future count.

### 10. What does the 76.09 percent Taxi improvement mean

The notebook uses 100 × (NLL_baseline − NLL_joint) / |NLL_baseline|. Taxi values of −0.3393 and −0.5974 imply about 0.258 nats per event improvement; the unrounded logs give 76.09 percent under that convention. It is a relative metric change, not the percentage of correct predictions. With negative NLL, the absolute difference is easier to interpret.

### 11. Why is StackOverflow NLL excluded

Eight consecutive event pairs share timestamps. The transform requires strictly positive gaps, so these ties cause boundary corrections. The resulting score cannot be presented as a valid continuous NLL of the original data under this transform. This is a limitation of this transform and protocol, not a claim that likelihood is impossible for all tied-time data. A rounded-time observation model or a stated tie-handling protocol would require a separate experiment.

### 12. Why report W1, accuracy, Macro-F1, and coverage

W1 measures temporal forecast error. Accuracy measures correct types among matched events. Macro-F1 gives classes equal weight and helps reveal weak rare-class performance. Coverage reports how many true targets entered the type comparison. Count MAE measures event-count error. No single metric describes the full sequence forecast.

### 13. Why is accuracy around 45 percent while Macro-F1 is low

This pattern is consistent with class imbalance and predictions concentrated on frequent categories. Correct predictions for a frequent class can produce moderate accuracy while other classes perform poorly. The prediction histogram and per-class report printed by the notebook help check this explanation. Accuracy alone does not demonstrate good performance on every category.

### 14. What are the baselines and is the comparison fair

The temporal comparator is a separately trained time-only model. The type comparator uses history features and simple classifiers selected on validation. On test, it is scored on the same matched true targets as the joint model. This aligns the evaluated targets, but coverage remains a limitation: the type score does not cover every event.

### 15. Are the hypotheses supported and are small gains significant

Neither hypothesis meets its specified thresholds in this experiment. Taxi passes the time criterion, Reddit worsens, and StackOverflow NLL is invalid. Type accuracy stays below 70 percent on both labeled datasets. Small baseline differences cannot be called statistically significant without repeated runs and uncertainty estimates. Lack of support does not prove that the approach can never improve performance.

### 16. Does Reddit test the benefit of marks

No. The available Reddit-C data have no type labels and use zero mark-loss weight. Reddit provides an additional temporal comparison, but not a direct test of the benefit of type supervision. This limits alignment with the original joint-modeling hypothesis.

### 17. How did you avoid test tuning and what limits the conclusions

The current code selects checkpoints, decoders, and generation step counts on validation, then evaluates the selected configuration on test. This describes the final procedure. Further changes after inspecting test results cannot be treated as independent confirmation on that same test set. Limitations include few runs, split differences from the proposal, missing Reddit marks, incomplete matching, and limited numerical NLL checks.

### 18. What would you do next

I would first audit timestamps and labeled data, then repeat comparisons across seeds with uncertainty intervals. For types, I would examine per-class errors and validate methods for handling imbalance. NLL needs stronger solver checks and a consistent tied-time protocol. These are follow-up experiments, not a guarantee of reaching the proposal thresholds.

### 19. How does this project differ from the source study

The paper studies event-time forecasting and generation with flow matching. Its main forecasting result uses sequence distance over five seeds; MSE is also considered in the appendix. Our proposal instead extends the method to discrete event types and tests whether joint learning helps time prediction. Our NLL and accuracy thresholds are project hypotheses, not the authors’ results, and our table does not reproduce every source-paper setting.

## Short code walkthrough

### A one-minute explanation

The notebook runs StackOverflow, Taxi, and Reddit in sequence. It splits each sequence into observed history and a future window. A count model learns how many future events occur. The time flow learns to transform Gaussian noise into coordinates that decode to ordered timestamps. On labeled data, a discrete head learns to recover masked types. Validation selects models and generation settings. Test evaluation reports time error, count error, type metrics, and coverage. A separate reverse-flow procedure estimates conditional NLL and checks whether the result is admissible. Checkpoints and JSON files retain the results for the final summary.

### Code locations to show during questions

Numbers are one-based cell positions in QQQ/ml_project_ready_to_run_final.ipynb, including markdown and code. Searching by function or section title is easier in Colab.

| Topic | Location | Explanation |
|---|---|---|
| Data preparation | MarkedDataModule, sections 3–4 | Aligned times, marks, and masks; raw_time preserves source precision |
| Time coordinates | Cell 21, encode_stick_breaking_times and decode_stick_breaking_times | Forward and inverse finite-horizon time transforms |
| Joint training | Cell 22, MarkedConditionalFlowMatching._compute_losses | History-target split, noise, MASK, and two loss terms |
| Checkpoints | Cells 31–33 | Count, time-only, and joint models; validation selection |
| Generation and accuracy | Cell 38, generate_times_batched | Predicted count, generation, Hungarian matching, and history baseline |
| Time NLL | Cell 39, calculate_conditional_time_nll | True count, reverse flow, Hutchinson, Jacobian, and diagnostics |
| Taxi | Corresponding cells 62–63, 73, 79–80 | Repetition of the protocol on the second dataset |
| Reddit and aggregation | From cell 84; Cross-dataset summary | No type supervision, time results, and JSON aggregation |

### What to keep open during the defense

Keep the presentation, executed notebook outputs, and saved results table available. Open a relevant function or backup slide if asked. Training does not need to be rerun during the talk. Use the phrases “not supported in this experiment,” “numerical conditional NLL estimate,” and “accuracy on matched events.”

## Detailed notebook code reference

This reference describes QQQ/ml_project_ready_to_run_final.ipynb. Cell positions count markdown and code from one. Copied Notebook cell comments in the Taxi and Reddit stages sometimes differ from those positions. Use the function name and the cell index below. This is a description of the current notebook, not a new experimental run.

### Quick lookup

| Question | Search term | Cell position |
|---|---|---|
| Dataset and forecast horizon | DATASET_ID, HORIZON, T_MAX | 10, 51, 84 |
| Dataset, padding, and masks | MarkedSequence, MarkedBatch, MarkedDataModule | 13, 54, 87 |
| Transformer inputs and heads | MarkedPredictionPointDataModel.forward | 20, 61, 94 |
| Time coordinates | encode_stick_breaking_times | 21, 62, 95 |
| Training objectives | discrete_flow_matching_loss, _compute_losses | 21–22, 62–63, 95–96 |
| Gaussian-prior patch | old_prior, new_prior | 24, 65, 98 |
| Count and time-only models | BatchSafeNPoint, BatchSafeConditionalFlowMatching | 31, 72, 105 |
| Joint checkpoint selection | MARK_LOSS_WEIGHTS, candidate_callback | 32, 73, 106 |
| History baselines | make_history_features, history_baseline_name | 38, 79 |
| Forecast generation | generate_times_batched | 38, 79 |
| Validation settings | evaluate_mark_decoder, validation_decoder_grid | 38, 79 |
| Type matching and coverage | linear_sum_assignment, matched_total | 38, 79 |
| Conditional time NLL | calculate_conditional_time_nll | 39, 80, 113 |
| NLL admissibility | nll_metric_valid, clipped_events | 39, 80, 113 |
| Unmarked Reddit data | REDDIT_MARKS_AVAILABLE | 84, 106, 112 |
| Final hypothesis status | criterion1_pass_on_dataset, criterion2_pass | 41, 82, 115, 117 |

### 1 — The pipeline and three prediction tasks

The count model predicts logits over future event counts; argmax selects N. The temporal flow generates N event times. The discrete head predicts event categories. These are separate outputs. A count is not a Poisson intensity lambda.

The notebook repeats the pipeline for StackOverflow, Taxi, and Reddit. Global names such as hf_data, dm, flow, T_MAX, and run_dir are overwritten at each stage. Forecast evaluation uses predicted counts; conditional time-NLL evaluation uses observed future counts. These protocols answer different questions.

### 2 — Stage map

| Operation | StackOverflow | Taxi | Reddit |
|---|---|---|---|
| Environment | 4–7 | 45–48 | Reuses the existing environment |
| Drive and data | 9–11 | 50–52 | 84–85 |
| Data objects and checks | 13–18 | 54–59 | 87–92 |
| Architecture and prior | 20–24 | 61–65 | 94–98 |
| Finite-loss and gradient check | 25 | 66 | 99 |
| Trainer, logs, adapter | 27–30 | 68–71 | 101–104 |
| Count and time-only training | 31 | 72 | 105 |
| Joint candidate | 32–33 | 73–74 | 106–107 |
| Restored validation losses | 35 | 76 | 109 |
| Test forecasts | 38 | 79 | 112 |
| Time NLL | 39 | 80 | 113 |
| Dataset status | 41 | 82 | 115 |
| Cross-dataset aggregation | 117 | 117 | 117 |

### 3 — Environment and dependency handling

Cells 4 and 7 report Python, PyTorch, CUDA, and GPU information. Cell 5 clones EventFlow into /content/eventflow if absent. The clone is not pinned to a commit, so a later clone may not reproduce identical source code. Cell 6 installs the listed dependencies. /content is temporary Colab storage, whereas /content/drive/MyDrive/QQQ retains data and results.

Both lightning and pytorch_lightning are imported. The custom DataModule uses the former while Trainer uses the latter. LightningDataModuleAdapter wraps the existing loaders in the class expected by Trainer. Its setup does nothing because dm.setup() has already prepared the original datasets.

### 4 — Input records and dataset configuration

StackOverflow and Taxi use easytpp/stackoverflow and easytpp/taxi. HORIZON=4.0 defines the future-window width in prepared-data units. T_MAX=64.0 or 24.0 controls normalization and cutoff limits. Do not call these units hours without checking the dataset definition.

time_since_start stores event times; type_event stores integer categories; dim_process is the number of categories. MarkedDataset reads these fields rather than time_since_last_event. Diagnostic cells inspect empty records, sorting, and label ranges. Reading test schema statistics is distinct from fitting model parameters on test.

The fallback for n_marks uses the maximum label in the first train record if dim_process is absent. This assumes that record represents the class schema. n_max is the longest training sequence, not a known future count.

### 5 — Data objects and tensor shapes

MarkedSequence creates raw_time in float64, model time in float32, and marks as long integers. It checks matching lengths, nonempty sequences, and nondecreasing times. Ties are accepted here even though the likelihood transform later requires positive gaps.

MarkedBatch.from_sequence_list pads sequences to length L and creates a boolean validity mask from their lengths. A zero value alone does not distinguish a real event or class from padding. MarkedBatch.to(device) moves all fields together and returns the same object.

| Tensor | Shape | Meaning |
|---|---|---|
| time, raw_time | B × L | Model times and source-precision times |
| marks, mask | B × L | Categories and validity flags |
| last_time | B | End of each sequence |
| cond_mask | B × L | Observed history positions |
| target_mask, pred_mask | B × K | Active future positions |
| time_velocity | B × K | Velocity in transformed time coordinates |
| mark_logits | B × K × C | Scores for C real categories |

B is batch size, L is padded input length, and K is padded future length. K depends on true counts during training/NLL and predicted counts during generation. The first two datasets use batches of 32 with num_workers=0 in the constructed DataModule. Reddit uses REDDIT_BATCH_SIZE=4.

### 6 — Architecture and forward inputs

make_model receives d_model=128, d_ff=256, N=6, h=4, and n_max. Its complete internal topology is defined in the imported nn/transformer.py. The notebook copies the base model's time_mlp, pos_mlp, input_mlp1, transformer, and final into MarkedPredictionPointDataModel. There is no stored base_model attribute; the time-output layer is model.final.

The extension adds an embedding with C+1 entries and a Linear mark_head with C output scores. Token C is MASK, not a real category. forward accepts future coordinates x, validity mask, history x_cond and cond_mask, flow time t, normalized cutoff h, future mark_state, and historical cond_mark_state. Here h means cutoff; it is unrelated to the h=4 attention-head parameter in make_model.

Future time features combine coordinate, flow-time, and position embeddings. Historical features combine observed times, positions, and marks, with an additional cutoff token. The first Transformer pass yields res_time and final produces time_velocity. Unknown future marks do not enter this path, but historical marks do.

For multiple real classes, a second pass through the same Transformer adds future mark-state embeddings and produces mark features. The two passes share weights. Mark training can therefore update parameters used by the temporal path. With C=1 or return_time_only=True, the second pass is skipped; a simpler mark feature is still passed through mark_head.

### 7 — Stick-breaking coordinates

Subtract the cutoff to obtain relative event times τ within horizon H. For strictly ordered times, q_i=(τ_i−τ_(i−1))/(H−τ_(i−1)), with τ_0=0, lies between zero and one. The unconstrained coordinate is u_i=log(q_i/(1−q_i)). encode_stick_breaking_times computes this in float64, clamps fractions using eps=1e-12, and optionally reports clipped positions or retains float64 output.

decode_stick_breaking_times uses sigmoid fractions to allocate successive gaps from the remaining horizon, then generation adds the cutoff. The mathematical transform preserves order; finite precision can make very close values difficult to distinguish. stick_breaking_logdet_u_to_times sums the logarithms of the remaining horizon and sigmoid derivatives. This supplies log|dτ/du|, which is essential when converting coordinate density to time density.

### 8 — The prior patch and two kinds of time

Cell 22 initially writes an HPP/exponential-prior block. Cell 24 replaces it with self.prior.sample and reloads the module while the chosen prior is GAUSS_prior. The final executed configuration therefore uses Gaussian noise. Reading only the earlier HPP comment would misdescribe the model.

Event times lie inside the prediction window. Flow time t lies between zero and one and indicates progress from noise to data. GaussianInterpolant(std=1e-5) returns an intermediate location and target velocity; its formula is imported from flows/interpolant.py. The interpolant's std should not be confused with the Gaussian prior's standard deviation.

### 9 — What _compute_losses does

The batch moves to the flow device. Times become float32, marks long, and masks boolean. A random cutoff is drawn using the horizon, T_MAX, and last event. Context includes events at or before cutoff; the target contains events strictly inside the future window when long_range=False.

Target times subtract cutoff and are sorted. The same order is applied to target marks and masks. After stick-breaking encoding, the method samples prior noise and flow time and obtains intermediate xt and target velocity from the interpolant. Future types begin as MASK and are independently revealed with probability t. Historical marks remain available.

The temporal loss compares the target velocity with the network velocity using inherited self.loss and normalizes by active future-event count. Its base loss implementation lives in ConditionalFlowMatching. It is not the observed-data NLL.

The discrete loss applies cross-entropy to still-masked valid targets, weights it by 1/(1−t) with a lower-bound safeguard, and divides by all valid target positions rather than only masked positions. The combined objective is L_time+mark_loss_weight×L_mark. Both training_step and validation_step log all three quantities with explicit batch_size.

### 10 — Gradient checks and actual training

Cell 25 computes one loss, checks finiteness, runs backward, and inspects gradients in final and mark_head. This verifies graph connectivity, not predictive quality. Cells 27–28 create logging/checkpoint settings and a Trainer; constructing Trainer does not run fit. Actual count/time-only fitting is in cell 31 and candidate fitting in 32.

The joint candidate uses max_epochs=30, one GPU, lr=1e-3, weight_decay=0, and gradient_clip_val=1.0. The epochs=1000 constructor argument does not override Trainer's 30-epoch limit. deterministic=True is not a guarantee of identical outputs across all software and hardware versions.

BatchSafeNPoint supplies batch_size during validation logging. BatchSafeConditionalFlowMatching trains on transformed times and uses a cheaper validation loss instead of repeatedly generating forecasts each epoch. That class defines training_step twice; Python uses the final definition calling _compute_flow_loss.

### 11 — Checkpoint reuse and candidate selection

Count and time-only models search for the latest count_last.ckpt and time_only_gap_last.ckpt by modification time. If found, weights are restored instead of retraining. The printed path matters for experiment provenance.

The current labeled-data run uses MARK_LOSS_WEIGHTS=(2.0,), FINAL_SEED=123, and FORCE_FRESH_FINAL_TRAINING=True. It trains one fresh candidate and retains a compatible prior candidate tagged stickbreaking_nll_v1 for later comparison. Old markdown describing a four-weight sweep does not describe this final grid.

The candidate checkpoint is initially selected by minimum val_mark_loss and restored in cell 35. Cell 38 then compares candidate models and decoders by validation accuracy. The test model may therefore be the previous checkpoint despite training a new candidate. Recomputed validation losses remain stochastic because cutoffs, t, and masking are resampled.

### 12 — History baselines

make_history_features returns the last five observed class IDs as lag_1…lag_5. Histories are not updated with true future marks when creating training targets, so future labels do not become observed inputs. All future positions for one history receive the same simple baseline features.

DictVectorizer is fitted on train. Because lag values are integers, they are numeric features, not automatically one-hot categories. This limits the baseline representation. LogisticRegression is trained with and without balanced class weights using max_iter=3000. Validation selects between those two models and last_observed_mark by accuracy, then Macro-F1. training_majority is reported as an additional test comparator but does not enter that selection grid.

### 13 — Cutoff and future generation

fixed_split uses lo=HORIZON, hi=min(T_MAX−2×HORIZON,last_time−HORIZON), then takes lo+0.5×max(0,hi−lo). It uses the complete record's ending time to position an experimental evaluation window. It should not be described as a general online cutoff rule using only currently available history.

Count-logit argmax defines pred_counts and the B×max(pred_counts) future-position mask. Generation uses no true future slots. The zero-count branch returns empty times and, for joint=True, empty marks. The return structure differs between joint and time-only calls.

generate_times_batched samples Gaussian coordinates and advances them by explicit Euler steps z←z+dt×velocity for the entire batch. Types begin at MASK. Each step obtains argmax or Categorical samples and reveals hidden positions with probability min(dt/(1−t),1); revealed types remain fixed. Even argmax generation retains random prior samples and reveal times.

Finally, coordinates decode to relative times, cutoff is added, and times are sorted with the same permutation applied to marks. This retains time-type alignment.

### 14 — Validation grid

evaluate_mark_decoder uses seed 2027, predicted counts, and matching on validation. The grid contains 25, 50, or 100 steps with argmax or sample, for each available flow candidate. Selection maximizes the tuple (accuracy, Macro-F1, coverage), using later values only as tie-breakers. True future values are validation scoring targets, not model inputs. Further changes after observing test do not create an independent test set.

### 15 — Matching and forecast metrics

linear_sum_assignment minimizes the matrix of absolute predicted-versus-true time distances. There is no maximum permitted match-distance threshold, so distant events can still be paired. The number of pairs is generally min(N_pred,N_true).

Accuracy uses true and predicted types on these pairs. Macro-F1 uses average=macro and zero_division=0 over classes present in its supplied arrays. The printed classification_report explicitly includes labels=range(C), so it may show a broader class set.

Coverage is matched pairs divided by all true target events. Without a temporal threshold, it reflects count-based matching completeness rather than the fraction of sufficiently close forecasts. Count MAE averages |N_pred−N_true| over sequences. W1 calls imported forecast_wasserstein with the window boundaries; its exact unequal-count handling lives in flows/eval.py. Both temporal models use the same predicted counts and windows, but prior samples are drawn through separate calls, so identical noise should not be claimed.

### 16 — Conditional NLL calculation

calculate_conditional_time_nll receives the model, marked flag, loader, step count, and optional batch limit. It builds windows using raw_time, packs true future times, checks gaps/boundaries, and encodes coordinates in float64. The ODE state is then cast to the network dtype; the whole computation is not float64. Historical marks remain available for the joint model; future marks stay MASK and return_time_only=True is used.

Count NLL is computed separately with cross-entropy against the true count. Counts outside the predictor's support receive infinity. This does not silently become a valid finite score because the indexing count is clamped.

Two random ±1 Hutchinson probes estimate divergence. autograd.grad differentiates velocity·eps with respect to coordinates; epsᵀJ eps estimates trace(J). Padding is excluded and seeds reset to 2027 per call. Reverse integration starts from observed coordinates at flow time one with ds=−1/n_steps. Each step updates x using velocity and accumulates A using divergence.

The tag says reverse midpoint ODE, but only flow time is evaluated at the interval midpoint; the code does not construct the spatial midpoint of a full midpoint RK2 method. Describe it as numerical reverse integration with a step-refinement check.

The final Gaussian density uses GAUSS_mean and GAUSS_var, with the latter used algebraically as a standard deviation called scale. Its interpretation must agree with the imported prior.sample. A comment mentions a sorted-Gaussian n! factor, but the code does not add log(n!). The final prior import is GAUSS_prior, not GAUSS_prior_sorted; do not claim an absent correction.

The implemented density conversion is NLL_time(sequence)=−(log p_prior(x0)+A)+log|dτ/du|. Summing nonempty sequence contributions and dividing by total event count gives nats/event. This is event-weighted aggregation. The separate sequence mean and count-time sum use nats/sequence and exclude mark likelihood.

### 17 — NLL validity

The code compares 16 versus 32 steps on one validation batch for both models. If either relative change exceeds 5%, it checks 32 versus 64 and uses 64 on test. Otherwise it uses 32. This is a limited stability heuristic, not a full accuracy guarantee.

A valid metric requires solver stability, no stick-breaking clipping, and finite time NLL for both models. Invalid results become null in JSON with a reason. The eight tied StackOverflow gaps explain boundary corrections. Clamping fractions makes an internal computation possible but does not make the corrected times an exact score for the original tied observations.

The percentage formula is 100×(baseline−joint)/max(|baseline|,1e−8). With negative continuous NLL this is a stated convention. Also report the difference in nats/event and keep time units identical.

### 18 — Reddit-specific behavior

Cell 84 downloads the pickle if absent, removes non-finite times, sorts arrivals, skips sequences shorter than two, and checks [0,T_MAX]. T_MAX comes from the file. A seed-42 sequence-level split supplies 80/10/10 partitions. Zero type labels and dim_process=1 are placeholders for interface compatibility, not recovered semantic Reddit categories.

The type-loss weight is zero. The type hypothesis is not evaluated. Batches contain four sequences. Candidate selection in cell 106 still monitors val_mark_loss even though single-class cross-entropy is zero. That criterion cannot select the best temporal Reddit checkpoint; do not claim that it minimizes validation time loss.

Reddit permits checkpoint reuse with seed 42. generate_reddit_times uses 25 Euler steps without a type-decoder grid. Its joint=True flag identifies the model interface, not genuine mark supervision.

### 19 — Saved files and provenance

Each dataset stores runs under /content/drive/MyDrive/QQQ/DATASET_NAME/marked_run_XX. CSV log folders record the respective training loops. count_last.ckpt and time_only_gap_last.ckpt restore comparators. mark_sweep/w_2p0/checkpoints stores the labeled candidate; Reddit uses w_0p0. mark_sweep_results.json stores weight, validation score, checkpoint, and architecture tag.

test_results.json is first written by forecast evaluation and then updated by the NLL cell. A temporary NOT EVALUATED message after W1 is not necessarily the final NLL status. Inspect the completed JSON and final status cell.

Important keys include selected_model, mark_decoder, mark_decoder_n_steps, joint_time_w1, time_only_w1, count_mae, matched_events, match_coverage, joint_mark_accuracy, history_accuracy_same_targets, joint_macro_f1, time_nll_valid, time_nll_invalid_reason, joint_time_nll_nats_per_event, and criterion1_pass_on_dataset.

The labeled forecast JSON hardcodes seed=42 although a fresh candidate trains with FINAL_SEED=123. That field alone does not identify the selected checkpoint's seed. Check selected_model and checkpoint provenance. Reused comparators may come from earlier run directories.

### 20 — Cross-dataset hypothesis status

Cell 117 selects each dataset's most recently modified test_results.json. It does not enforce one common experiment ID, seed, repository commit, or training history. Latest-file aggregation is therefore not proof of a synchronized experiment.

Criterion 1 needs valid NLL reductions of at least 10% on two datasets. Fewer than two valid estimates yields NOT EVALUATED; enough valid estimates but fewer than two passes yields NOT SUPPORTED. Criterion 2 needs accuracy≥0.70 and strictly above the history baseline on both labeled datasets. Reddit is excluded from that type comparison.

The presented run passes the temporal threshold on Taxi, worsens on Reddit, and excludes StackOverflow NLL. Both labeled datasets miss 70% type accuracy. Small gains without repeated runs and uncertainty estimates are not statistical significance.

### 21 — Parameter glossary

| Parameter | Value | Role |
|---|---|---|
| HORIZON | 4.0 | Future-window width |
| T_MAX | 64, 24, or Reddit file | Time scale and cutoff limits |
| batch_size | 32; Reddit 4 | Sequences per batch |
| d_model, d_ff | 128, 256 | Representation and feed-forward dimensions |
| N, h in make_model | 6, 4 | Base depth and attention-head settings |
| n_marks, mask_token | C, C | Class count and extra MASK index |
| lr | 1e-3 | Flow learning-rate argument |
| max_epochs | 30 | Actual Trainer budget |
| epochs in flow | 1000 | Internal argument, not the Trainer budget |
| mark_loss_weight | 2.0; Reddit 0 | Relative type objective weight |
| gradient_clip_val | 1.0 for joint | Gradient clipping |
| Interpolant std | 1e-5 | Interpolant parameter |
| Stick-breaking eps | 1e-12 | Fraction-clamping safeguard |
| Generation steps | 25/50/100; Reddit 25 | Cost and numerical generation resolution |
| NLL steps, probes | 32 or 64; 2 | Reverse resolution and trace estimation |
| Seeds | 42, fresh joint 123, evaluation 2027 | Different random processes |

### 22 — Why runtime is long

The pipeline trains three model roles, then generates validation samples across decoder grids and candidates. Multiclass joint calls use two Transformer passes. NLL also requires input gradients at each reverse step for divergence estimation. It can therefore be expensive without training updates.

eval() changes training-specific behavior such as dropout but does not disable autograd. Generation uses no_grad(). NLL explicitly enables gradients with respect to coordinates while model weights are not optimized.

### 23 — Frequent messages

| Message | Meaning | Relevant code |
|---|---|---|
| Torch not compiled with CUDA | CPU-only PyTorch | Runtime checks |
| GPU available True, used True | Lightning uses GPU | accelerator=gpu |
| Double versus Float | Input and network dtypes differ | .float(), model_dtype |
| CPU versus cuda:0 | Tensors and weights differ in device | .to(device) |
| Missing marked module | Creation/import ordering problem | Cells 20–24 |
| Notebook global undefined inside module | Separate module namespace | Explicit arguments and constructor defaults |
| Cannot infer batch_size | Custom batch logging issue | Explicit batch_size in self.log |
| Not enough values to unpack | Return structure differs by branch | joint flag and empty-generation return |
| lbfgs reached limit | Logistic classifier iteration limit | max_iter=3000 |
| max_epochs reached | Planned epoch budget completed | Trainer configuration |
| NLL INVALID | Admissibility check failed | Stability, clipping, finite checks |

No traceback and finite losses do not establish that the proposal hypotheses passed.

### 24 — Short explanations beside the code

“This mask distinguishes real events from padding. A zero category is a valid class.”

“This t is flow time; event timestamps are stored elsewhere.”

“This head predicts velocity. Integration and decoding produce timestamps.”

“True count is used here because this is conditional NLL; forecasting uses predicted count.”

“The next cell adds NLL to the JSON, so the intermediate W1 message is not the completed result.”

“This checkpoint may be reused from an earlier run; the printed path identifies its origin.”

“The code explains the procedure. Saved logs and result JSON files establish which numerical results belong to a particular presentation.”
