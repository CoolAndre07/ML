# Notebook cell 38
# End-to-end test evaluation: predict count, sample times and marks; no oracle future slots are inputs.
import json
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from flows.flow import normalize, unnormalize
from flows.eval import forecast_wasserstein

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required: connect to T4 and rerun the notebook from the top.")
device_eval = torch.device("cuda:0")
flow = flow.to(device_eval).eval()
count_flow = count_flow.to(device_eval).eval()
time_only_flow = time_only_flow.to(device_eval).eval()

def make_history_features(history, width=5):
    recent = list(history)[-width:]
    return {f"lag_{k}": int(recent[-k]) for k in range(1, len(recent)+1)}

def fixed_split(last_time):
    lo = HORIZON
    hi = min(T_MAX - 2*HORIZON, float(last_time) - HORIZON)
    return lo + 0.5 * max(0.0, hi - lo)

# Train candidate history-only baselines on TRAIN and choose one by VALIDATION accuracy.
clf_x, clf_y, train_last_marks = [], [], []
val_x, val_y, val_last_marks = [], [], []
for split_name, dataset in (("train", hf_data["train"]), ("validation", hf_data["validation"])):
    for row in dataset:
        ts, ms = row["time_since_start"], row["type_event"]
        if not ts:
            continue
        cut = fixed_split(ts[-1])
        history = []
        for t_event, mark in zip(ts, ms):
            if t_event <= cut:
                history.append(int(mark))
            elif cut < t_event < cut + HORIZON:
                features = make_history_features(history)
                last_mark = history[-1] if history else 0
                if split_name == "train":
                    clf_x.append(features)
                    clf_y.append(int(mark))
                    train_last_marks.append(last_mark)
                else:
                    val_x.append(features)
                    val_y.append(int(mark))
                    val_last_marks.append(last_mark)
if not clf_y or not val_y:
    raise RuntimeError("Train/validation has no target events in the selected horizon.")
vec = DictVectorizer(sparse=True)
clf_train = vec.fit_transform(clf_x)
clf_validation = vec.transform(val_x)
y_train = np.asarray(clf_y)
y_validation = np.asarray(val_y)
train_majority_mark = int(np.bincount(y_train, minlength=dm.n_marks).argmax())

balanced_classifier = LogisticRegression(max_iter=3000, class_weight="balanced")
balanced_classifier.fit(clf_train, y_train)
unweighted_classifier = LogisticRegression(max_iter=3000, class_weight=None)
unweighted_classifier.fit(clf_train, y_train)

validation_baseline_predictions = {
    "logistic_balanced": balanced_classifier.predict(clf_validation),
    "logistic_unweighted": unweighted_classifier.predict(clf_validation),
    "last_observed_mark": np.asarray(val_last_marks, dtype=int),
}
validation_baseline_scores = {}
for name, predictions in validation_baseline_predictions.items():
    validation_baseline_scores[name] = {
        "accuracy": float(accuracy_score(y_validation, predictions)),
        "macro_f1": float(f1_score(y_validation, predictions, average="macro", zero_division=0)),
    }

# Choose the history-only comparator using validation accuracy (macro-F1 breaks ties).
history_baseline_name = max(
    validation_baseline_scores,
    key=lambda name: (validation_baseline_scores[name]["accuracy"], validation_baseline_scores[name]["macro_f1"]),
)
print("Validation history-baseline scores:", validation_baseline_scores)
print("Selected history-only baseline:", history_baseline_name)
print("Training-set majority mark (reported as an additional simple baseline):", train_majority_mark)

from point_processes.marked_losses import decode_stick_breaking_times

@torch.no_grad()
def generate_times_batched(flow_model, cond_times, cond_mask, cuts, pred_mask, n_steps=25, joint=False, cond_marks=None, mark_decode="sample"):
    """Generate a whole DataLoader batch per Euler step instead of one sequence at a time."""
    B = cond_times.shape[0]
    if pred_mask.shape[1] == 0:
        empty_times = cond_times.new_empty((B, 0))
        if joint:
            return empty_times, torch.empty((B, 0), device=device_eval, dtype=torch.long)
        return empty_times
    z = flow_model.prior.sample(pred_mask.float()).to(device_eval) * pred_mask
    x_cond = normalize(cond_times, T_MAX) * cond_mask
    split_norm = normalize(cuts, T_MAX)
    dt = 1.0 / n_steps
    if joint:
        mark_state = torch.full(pred_mask.shape, flow_model.mask_token, device=device_eval, dtype=torch.long)
    for step in range(n_steps):
        t_flow = torch.full((B,), step/n_steps, device=device_eval)
        if joint:
            time_vec, mark_logits = flow_model.model(
                z*pred_mask, pred_mask, x_cond, cond_mask,
                t_flow, split_norm, mark_state, cond_marks,
            )
            if mark_decode == "argmax":
                sampled = mark_logits.argmax(dim=-1)
            elif mark_decode == "sample":
                sampled = torch.distributions.Categorical(logits=mark_logits).sample()
            else:
                raise ValueError(f"Unknown mark decoder: {mark_decode}")
            reveal_p = min(dt / max(1.0-step/n_steps, 1e-8), 1.0)
            reveal = (torch.rand_like(mark_state.float()) < reveal_p) & (mark_state == flow_model.mask_token) & pred_mask
            mark_state[reveal] = sampled[reveal]
        else:
            time_vec = flow_model.model(
                z*pred_mask, pred_mask, x_cond, cond_mask, t_flow, split_norm
            )
        z = (z + dt*time_vec*pred_mask).masked_fill(~pred_mask, 0)
    generated_times = decode_stick_breaking_times(z, pred_mask, HORIZON) + cuts[:, None]
    generated_times = generated_times.masked_fill(~pred_mask, float("inf"))
    order = torch.argsort(generated_times, dim=-1)
    generated_times = generated_times.gather(1, order)
    if joint:
        generated_marks = mark_state.gather(1, order)
        generated_times = generated_times.masked_fill(~pred_mask.gather(1, order), 0)
        generated_marks = generated_marks.masked_fill(~pred_mask.gather(1, order), flow_model.mask_token)
        return generated_times.detach(), generated_marks.detach()
    generated_times = generated_times.masked_fill(~pred_mask.gather(1, order), 0)
    return generated_times.detach()

# Select mark decoding settings on validation only; test is untouched until the final evaluation.
def evaluate_mark_decoder(dataloader, n_steps, mark_decode, seed=2027, flow_candidate=None):
    candidate_flow = flow if flow_candidate is None else flow_candidate
    truths, predictions = [], []
    matched_count = 0
    true_count = 0
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device_eval)
            B = batch.time.shape[0]
            lengths = batch.mask.sum(-1).long()
            cuts_list = [fixed_split(float(batch.time[b, lengths[b]-1].item())) for b in range(B)]
            cuts = torch.tensor(cuts_list, device=device_eval, dtype=batch.time.dtype)
            cond_mask = batch.mask.bool() & (batch.time <= cuts[:, None])
            truth_mask = batch.mask.bool() & (batch.time > cuts[:, None]) & (batch.time < (cuts + HORIZON)[:, None])
            keep = cond_mask.any(dim=1)
            if not keep.all():
                keep_list = keep.detach().cpu().tolist()
                cuts_list = [v for v, k in zip(cuts_list, keep_list) if k]
                cond_mask, truth_mask, cuts = cond_mask[keep], truth_mask[keep], cuts[keep]
                batch = type("BatchView", (), {
                    "time": batch.time[keep], "marks": batch.marks[keep],
                    "mask": batch.mask[keep], "batch_size": int(keep.sum())
                })()
                B = batch.time.shape[0]
            if B == 0:
                continue
            horizon_tensor = torch.full((B,), HORIZON, device=device_eval, dtype=batch.time.dtype)
            pred_counts = count_flow.get_logits(batch.time, cond_mask, horizon_tensor).argmax(dim=-1)
            max_count = int(pred_counts.max().item())
            positions = torch.arange(max_count, device=device_eval)[None, :]
            pred_mask = positions < pred_counts[:, None]
            cond_marks = batch.marks.masked_fill(~cond_mask, 0)
            pred_t, pred_m = generate_times_batched(
                candidate_flow, batch.time, cond_mask, cuts, pred_mask, n_steps=n_steps,
                joint=True, cond_marks=cond_marks, mark_decode=mark_decode,
            )
            for b in range(B):
                n_pred = int(pred_counts[b].item())
                true_t = batch.time[b][truth_mask[b]].detach().cpu().numpy()
                true_m = batch.marks[b][truth_mask[b]].detach().cpu().numpy()
                pred_times = pred_t[b, :n_pred].detach().cpu().numpy()
                pred_marks = pred_m[b, :n_pred].detach().cpu().numpy()
                true_count += len(true_t)
                if n_pred == 0 or len(true_t) == 0:
                    continue
                rows, cols = linear_sum_assignment(np.abs(pred_times[:, None] - true_t[None, :]))
                matched_count += len(rows)
                truths.extend(true_m[cols].tolist())
                predictions.extend(pred_marks[rows].tolist())
    if not truths:
        return {"accuracy": 0.0, "macro_f1": 0.0, "coverage": 0.0, "matched": 0}
    return {
        "accuracy": float(accuracy_score(truths, predictions)),
        "macro_f1": float(f1_score(truths, predictions, average="macro", zero_division=0)),
        "coverage": matched_count / max(true_count, 1),
        "matched": matched_count,
    }

validation_decoder_grid = [(25, "argmax"), (50, "argmax"), (100, "argmax"),
                           (25, "sample"), (50, "sample"), (100, "sample")]
flow_candidates = {"fresh_seed_123": flow}
if previous_selected_joint_checkpoint is not None:
    prior_base, _ = make_model(d_model=128, d_ff=256, N=6, h=4, n_max=dm.n_max)
    prior_marked_model = MarkedPredictionPointDataModel(
        base_model=prior_base, n_marks=dm.n_marks
    ).to(device_eval)
    prior_flow = MarkedConditionalFlowMatching(
        model=prior_marked_model,
        interpolant=GaussianInterpolant(std=1e-5).to(device_eval),
        prior=GAUSS_prior().to(device_eval),
        horizon=HORIZON,
        n_marks=dm.n_marks,
        mark_loss_weight=MARK_LOSS_WEIGHT,
        long_range=False,
        lr=1e-3,
        weight_decay=0.0,
        annealing=None,
        T_max=T_MAX,
        epochs=1000,
    ).to(device_eval)
    prior_checkpoint_data = torch.load(
        previous_selected_joint_checkpoint, map_location=device_eval, weights_only=False
    )
    prior_flow.load_state_dict(prior_checkpoint_data["state_dict"])
    prior_flow.eval()
    flow_candidates["previous_best"] = prior_flow
    print("Validation comparison includes previous checkpoint:", previous_selected_joint_checkpoint)

validation_decoder_scores = {}
for candidate_name, candidate_flow in flow_candidates.items():
    for n_steps_candidate, decode_candidate in validation_decoder_grid:
        key = f"{candidate_name}|steps={n_steps_candidate},decoder={decode_candidate}"
        validation_decoder_scores[key] = evaluate_mark_decoder(
            dm.val_dataloader(), n_steps_candidate, decode_candidate,
            flow_candidate=candidate_flow,
        )
        validation_decoder_scores[key]["candidate"] = candidate_name
        print("Validation candidate:", key, validation_decoder_scores[key])
selected_decoder_key = max(
    validation_decoder_scores,
    key=lambda k: (validation_decoder_scores[k]["accuracy"],
                   validation_decoder_scores[k]["macro_f1"],
                   validation_decoder_scores[k]["coverage"]),
)
selected_result = validation_decoder_scores[selected_decoder_key]
selected_model_name = selected_result["candidate"]
flow = flow_candidates[selected_model_name]
if selected_model_name == "previous_best":
    selected_joint_checkpoint = previous_selected_joint_checkpoint
selected_config = selected_decoder_key.split("|", 1)[1]
selected_n_steps, selected_mark_decoder = selected_config.split(",")
selected_n_steps = int(selected_n_steps.split("=")[1])
selected_mark_decoder = selected_mark_decoder.split("=")[1]
print("Selected by validation:", selected_decoder_key, selected_result)

# Generate joint and time-only samples in batches. Counts and test windows are identical for both.
joint_w1, baseline_w1, count_abs_errors = [], [], []
matched_truth, joint_predictions, matched_features, matched_last_marks = [], [], [], []
matched_total = 0
pred_events_total = true_events_total = 0
with torch.no_grad():
    for batch in dm.test_dataloader():
        batch = batch.to(device_eval)
        B, L = batch.time.shape
        lengths = batch.mask.sum(-1).long()
        cuts_list = [fixed_split(float(batch.time[b, lengths[b]-1].item())) for b in range(B)]
        cuts = torch.tensor(cuts_list, device=device_eval, dtype=batch.time.dtype)
        cond_mask = batch.mask.bool() & (batch.time <= cuts[:, None])
        truth_mask = batch.mask.bool() & (batch.time > cuts[:, None]) & (batch.time < (cuts + HORIZON)[:, None])
        if not cond_mask.any(dim=1).all():
            keep = cond_mask.any(dim=1)
            keep_list = keep.detach().cpu().tolist()
            cuts_list = [cut for cut, keep_item in zip(cuts_list, keep_list) if keep_item]
            batch_times, batch_marks = batch.time[keep], batch.marks[keep]
            cond_mask, truth_mask, cuts = cond_mask[keep], truth_mask[keep], cuts[keep]
            batch = type("BatchView", (), {"time": batch_times, "marks": batch_marks, "mask": batch.mask[keep], "batch_size": int(keep.sum())})()
            B = batch.time.shape[0]
        cond_times = batch.time
        cond_marks = batch.marks.masked_fill(~cond_mask, 0)
        horizon_tensor = torch.full((B,), HORIZON, device=device_eval, dtype=batch.time.dtype)
        count_logits = count_flow.get_logits(cond_times, cond_mask, horizon_tensor)
        pred_counts = count_logits.argmax(dim=-1)
        max_pred_count = int(pred_counts.max().item()) if B else 0
        event_positions = torch.arange(max_pred_count, device=device_eval)[None, :]
        pred_mask = event_positions < pred_counts[:, None]

        pred_t_mat, pred_m_mat = generate_times_batched(
            flow, cond_times, cond_mask, cuts, pred_mask,
            n_steps=selected_n_steps, joint=True, cond_marks=cond_marks,
            mark_decode=selected_mark_decoder,
        )
        base_t_mat = generate_times_batched(
            time_only_flow, cond_times, cond_mask, cuts, pred_mask,
            n_steps=selected_n_steps, joint=False,
        )

        for b in range(B):
            n_pred = int(pred_counts[b].item())
            valid_truth = truth_mask[b]
            hist_m = batch.marks[b][cond_mask[b]]
            true_t = batch.time[b][valid_truth].cpu().numpy()
            true_m = batch.marks[b][valid_truth].cpu().numpy()
            p_t = pred_t_mat[b, :n_pred].cpu().numpy()
            p_m = pred_m_mat[b, :n_pred].cpu().numpy()
            base_t = base_t_mat[b, :n_pred].cpu().numpy()
            pred_events_total += n_pred
            true_events_total += len(true_t)
            count_abs_errors.append(abs(n_pred-len(true_t)))
            joint_w1.append(float(forecast_wasserstein([true_t], [p_t], cuts_list[b], cuts_list[b]+HORIZON)))
            baseline_w1.append(float(forecast_wasserstein([true_t], [base_t], cuts_list[b], cuts_list[b]+HORIZON)))
            if n_pred == 0 or len(true_t) == 0:
                continue
            rows, cols = linear_sum_assignment(np.abs(p_t[:, None]-true_t[None, :]))
            matched_truth.extend(true_m[cols].astype(int).tolist())
            joint_predictions.extend(p_m[rows].astype(int).tolist())
            history_list = hist_m.cpu().tolist()
            matched_features.extend([make_history_features(history_list) for _ in rows])
            matched_last_marks.extend([history_list[-1] if history_list else train_majority_mark] * len(rows))
            matched_total += len(rows)


matched_feature_matrix = vec.transform(matched_features)
test_baseline_predictions = {
    "logistic_balanced": balanced_classifier.predict(matched_feature_matrix),
    "logistic_unweighted": unweighted_classifier.predict(matched_feature_matrix),
    "last_observed_mark": np.asarray(matched_last_marks, dtype=int),
    "training_majority": np.full(len(matched_truth), train_majority_mark, dtype=int),
}
test_baseline_scores = {
    name: {
        "accuracy": float(accuracy_score(matched_truth, predictions)),
        "macro_f1": float(f1_score(matched_truth, predictions, average="macro", zero_division=0)),
    }
    for name, predictions in test_baseline_predictions.items()
}
history_predictions = test_baseline_predictions[history_baseline_name]
joint_acc = accuracy_score(matched_truth, joint_predictions)
base_acc = accuracy_score(matched_truth, history_predictions)
joint_macro_f1 = f1_score(matched_truth, joint_predictions, average="macro", zero_division=0)
base_macro_f1 = f1_score(matched_truth, history_predictions, average="macro", zero_division=0)
mean_joint_w1 = float(np.mean(joint_w1))
mean_baseline_w1 = float(np.mean(baseline_w1))
time_w1_reduction_pct = 100.0 * (mean_baseline_w1-mean_joint_w1) / max(mean_baseline_w1, 1e-12)
match_coverage = matched_total / max(true_events_total, 1)

print("Dataset:", DATASET_NAME, "| GPU:", torch.cuda.get_device_name(0))
print("Held-out test sequences evaluated:", len(joint_w1))
print("Joint generated-time forecast W1:", mean_joint_w1)
print("Time-only baseline forecast W1:", mean_baseline_w1)
print("Joint W1 reduction vs time-only (%):", time_w1_reduction_pct)
print("Count MAE:", float(np.mean(count_abs_errors)))
print("Selected validation model:", selected_model_name)
print("Selected validation decoder:", selected_mark_decoder, "| ODE steps:", selected_n_steps)
print("Generated / true events:", pred_events_total, true_events_total)
print("Matched events:", matched_total, "| match coverage vs true:", match_coverage)
print("Joint generated-mark accuracy on matched events:", joint_acc)
print("Selected history-only baseline:", history_baseline_name)
print("History-only baseline scores on identical matched targets:", test_baseline_scores)
print("Selected history-only accuracy on identical matched targets:", base_acc)
print("Joint macro-F1:", joint_macro_f1, "| history-only macro-F1:", base_macro_f1)
print("Joint prediction class distribution:", np.bincount(joint_predictions, minlength=dm.n_marks).tolist())
print("Matched target class distribution:", np.bincount(matched_truth, minlength=dm.n_marks).tolist())
print("Joint per-class report:\n", classification_report(matched_truth, joint_predictions, labels=list(range(dm.n_marks)), zero_division=0))
print("Criterion 1 (proposal NLL >=10% on >=2/3 datasets): NOT EVALUATED; this run reports forecast W1, not NLL.")
print("Criterion 2 on this dataset:", "SUPPORTED" if joint_acc >= 0.70 and joint_acc > base_acc else "NOT SUPPORTED")

result = {
    "dataset": DATASET_NAME,
    "mark_loss_weight": MARK_LOSS_WEIGHT,
    "selected_model": selected_model_name,
    "mark_decoder": selected_mark_decoder,
    "mark_decoder_n_steps": selected_n_steps,
    "validation_decoder_scores": validation_decoder_scores,
    "seed": 42,
    "test_sequences": len(joint_w1),
    "joint_time_w1": mean_joint_w1,
    "time_only_w1": mean_baseline_w1,
    "joint_w1_reduction_pct": time_w1_reduction_pct,
    "count_mae": float(np.mean(count_abs_errors)),
    "matched_events": matched_total,
    "match_coverage": match_coverage,
    "joint_mark_accuracy": float(joint_acc),
    "history_baseline_name": history_baseline_name,
    "validation_baseline_scores": validation_baseline_scores,
    "test_baseline_scores_same_matched_targets": test_baseline_scores,
    "history_accuracy_same_targets": float(base_acc),
    "joint_macro_f1": float(joint_macro_f1),
    "history_macro_f1": float(base_macro_f1),
    "criterion2_pass": bool(joint_acc >= 0.70 and joint_acc > base_acc),
}
result_path = run_dir / "test_results.json"
result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("Saved test result:", result_path)
