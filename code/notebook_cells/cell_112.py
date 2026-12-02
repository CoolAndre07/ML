# Reddit-C time-only evaluation. No event-type score is computed because this dataset has no marks.
import json
import numpy as np
import torch
from flows.flow import normalize, unnormalize
from flows.eval import forecast_wasserstein

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required: connect to T4 and rerun the notebook from the top.")
device_eval = torch.device("cuda:0")
flow = flow.to(device_eval).eval()
count_flow = count_flow.to(device_eval).eval()
time_only_flow = time_only_flow.to(device_eval).eval()

def fixed_split(last_time):
    lo = HORIZON
    hi = min(T_MAX - 2 * HORIZON, float(last_time) - HORIZON)
    return lo + 0.5 * max(0.0, hi - lo)

from point_processes.marked_losses import decode_stick_breaking_times

@torch.no_grad()
def generate_reddit_times(flow_model, batch, cond_mask, cuts, pred_mask, joint, n_steps=25):
    B = batch.time.shape[0]
    if pred_mask.shape[1] == 0:
        return batch.time.new_empty((B, 0))
    z = flow_model.prior.sample(pred_mask.float()).to(device_eval) * pred_mask
    x_cond = normalize(batch.time, T_MAX) * cond_mask
    split_norm = normalize(cuts, T_MAX)
    dummy_history_marks = batch.marks.masked_fill(~cond_mask, 0)
    mark_state = torch.full(pred_mask.shape, flow.mask_token, device=device_eval, dtype=torch.long) if joint else None
    dt = 1.0 / n_steps
    for step in range(n_steps):
        t_flow = torch.full((B,), step / n_steps, device=device_eval)
        if joint:
            time_vec, _ = flow_model.model(z * pred_mask, pred_mask, x_cond, cond_mask,
                                           t_flow, split_norm, mark_state, dummy_history_marks)
        else:
            time_vec = flow_model.model(z * pred_mask, pred_mask, x_cond, cond_mask, t_flow, split_norm)
        z = (z + dt * time_vec * pred_mask).masked_fill(~pred_mask, 0)
    generated = decode_stick_breaking_times(z, pred_mask, HORIZON) + cuts[:, None]
    generated = generated.masked_fill(~pred_mask, float("inf"))
    order = torch.argsort(generated, dim=-1)
    generated = generated.gather(1, order)
    return generated.masked_fill(~pred_mask.gather(1, order), 0).detach()

joint_w1, time_only_w1, count_abs_errors = [], [], []
with torch.no_grad():
    for batch in dm.test_dataloader():
        batch = batch.to(device_eval)
        B = batch.time.shape[0]
        lengths = batch.mask.sum(-1).long()
        cuts_list = [fixed_split(float(batch.time[b, lengths[b]-1].item())) for b in range(B)]
        cuts = torch.tensor(cuts_list, device=device_eval, dtype=batch.time.dtype)
        cond_mask = batch.mask.bool() & (batch.time <= cuts[:, None])
        truth_mask = batch.mask.bool() & (batch.time > cuts[:, None]) & (batch.time < (cuts + HORIZON)[:, None])
        keep = cond_mask.any(dim=1)
        if not keep.all():
            original_keep = keep.detach().cpu().tolist()
            cuts_list = [cut for cut, keep_item in zip(cuts_list, original_keep) if keep_item]
            cond_mask, truth_mask, cuts = cond_mask[keep], truth_mask[keep], cuts[keep]
            batch = type("BatchView", (), {"time": batch.time[keep], "marks": batch.marks[keep],
                    "mask": batch.mask[keep], "batch_size": int(keep.sum())})()
            B = batch.time.shape[0]
        if B == 0:
            continue
        horizon_tensor = torch.full((B,), HORIZON, device=device_eval, dtype=batch.time.dtype)
        pred_counts = count_flow.get_logits(batch.time, cond_mask, horizon_tensor).argmax(dim=-1)
        max_count = int(pred_counts.max().item())
        positions = torch.arange(max_count, device=device_eval)[None, :]
        pred_mask = positions < pred_counts[:, None]
        pred_joint = generate_reddit_times(flow, batch, cond_mask, cuts, pred_mask, joint=True)
        pred_baseline = generate_reddit_times(time_only_flow, batch, cond_mask, cuts, pred_mask, joint=False)
        for b in range(B):
            n_pred = int(pred_counts[b].item())
            true_times = batch.time[b][truth_mask[b]].detach().cpu().numpy()
            joint_times = pred_joint[b, :n_pred].detach().cpu().numpy()
            baseline_times = pred_baseline[b, :n_pred].detach().cpu().numpy()
            joint_w1.append(float(forecast_wasserstein([true_times], [joint_times], cuts_list[b], cuts_list[b] + HORIZON)))
            time_only_w1.append(float(forecast_wasserstein([true_times], [baseline_times], cuts_list[b], cuts_list[b] + HORIZON)))
            count_abs_errors.append(abs(n_pred - len(true_times)))

mean_joint_w1 = float(np.mean(joint_w1))
mean_time_only_w1 = float(np.mean(time_only_w1))
w1_reduction_pct = 100.0 * (mean_time_only_w1 - mean_joint_w1) / max(mean_time_only_w1, 1e-12)
count_mae = float(np.mean(count_abs_errors))
print("Dataset:", DATASET_NAME, "| GPU:", torch.cuda.get_device_name(0))
print("Test sequences evaluated:", len(joint_w1))
print("Reddit-C has no event-type labels: mark accuracy = NOT EVALUABLE")
print("Time-model W1:", mean_joint_w1)
print("Time-only baseline W1:", mean_time_only_w1)
print("W1 reduction vs time-only (%):", w1_reduction_pct)
print("Count MAE:", count_mae)
print("Proposal time-NLL criterion: NOT EVALUATED; W1 is not NLL.")
result = {"dataset": DATASET_NAME, "event_type_labels_available": False, "mark_accuracy": None,
          "test_sequences": len(joint_w1), "joint_time_w1": mean_joint_w1,
          "time_only_w1": mean_time_only_w1, "w1_reduction_pct": w1_reduction_pct,
          "count_mae": count_mae, "criterion1_time_nll_evaluable": False,
          "criterion2_mark_accuracy_evaluable": False, "split_seed": 42, "split_ratio": [0.8, 0.1, 0.1]}
result_path = run_dir / "test_results.json"
result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("Saved test result:", result_path)
