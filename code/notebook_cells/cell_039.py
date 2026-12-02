# Approximate continuous-normalizing-flow time NLL on the same held-out windows.
# The time head is mark-independent; historical marks remain available to the joint model.
import json
import math
import torch
import torch.nn.functional as F
from flows.flow import normalize
from point_processes.marked_losses import encode_stick_breaking_times, stick_breaking_logdet_u_to_times

NLL_STEPS = 32
NLL_HUTCHINSON_PROBES = 2
NLL_SOLVER_TAG = "reverse midpoint ODE; Hutchinson trace; float64 finite-horizon logistic stick-breaking; Gaussian prior"


def calculate_conditional_time_nll(flow_model, marked, dataloader, n_steps, max_batches=None):
    flow_model.eval()
    sequence_time_nll = []
    event_time_nll_sum = 0.0
    event_total = 0
    count_nll_values = []
    clipped_events_total = 0
    nonpositive_gap_events_total = 0
    horizon_boundary_events_total = 0
    evaluated_sequences = 0

    # Reuse the same Hutchinson probes for both models and solver resolutions.
    torch.manual_seed(2027)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2027)

    for batch_idx, original_batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        batch = original_batch.to(device_eval)
        B = batch.time.shape[0]
        lengths = batch.mask.sum(-1).long()
        # Use preserved source precision for split/target construction. batch.time remains float32 for the networks.
        raw_times = batch.raw_time
        cut_values = [fixed_split(float(raw_times[b, lengths[b]-1].item())) for b in range(B)]
        cuts64 = torch.tensor(cut_values, device=device_eval, dtype=torch.float64)
        cuts = cuts64.to(dtype=batch.time.dtype)
        cond_mask = batch.mask.bool() & (raw_times <= cuts64[:, None])
        future_mask = batch.mask.bool() & (raw_times > cuts64[:, None]) & (raw_times < (cuts64 + HORIZON)[:, None])
        keep = cond_mask.any(dim=1)
        if not keep.any():
            continue
        if not keep.all():
            batch = type("BatchView", (), {
                "time": batch.time[keep], "raw_time": raw_times[keep], "marks": batch.marks[keep],
                "mask": batch.mask[keep], "batch_size": int(keep.sum())
            })()
            cond_mask, future_mask, cuts = cond_mask[keep], future_mask[keep], cuts[keep]
            cuts64 = cuts64[keep]
            B = batch.time.shape[0]

        counts = future_mask.sum(dim=1).long()
        max_n = int(counts.max().item())
        target_mask = torch.arange(max_n, device=device_eval)[None, :] < counts[:, None]
        target = torch.zeros((B, max_n), device=device_eval, dtype=torch.float64)
        for b in range(B):
            n = int(counts[b].item())
            if n:
                delta = batch.raw_time[b][future_mask[b]] - cuts64[b]
                target[b, :n] = delta

        if max_n > 1:
            adjacent = target_mask[:, 1:] & target_mask[:, :-1]
            nonpositive_gap_events_total += int((((target[:, 1:] - target[:, :-1]) <= 0) & adjacent).sum().item())
        horizon_boundary_events_total += int(((target >= HORIZON) & target_mask).sum().item())
        target, clipped_events = encode_stick_breaking_times(target, target_mask, HORIZON, return_clipped=True, return_double=True)
        clipped_events_total += int(clipped_events.sum().item())

        # The count predictor supplies p(n | history); this is also reported separately.
        horizon_tensor = torch.full((B,), HORIZON, device=device_eval, dtype=batch.time.dtype)
        count_logits = count_flow.get_logits(batch.time, cond_mask, horizon_tensor)
        out_of_support = counts >= count_logits.shape[-1]
        safe_counts = counts.clamp(max=count_logits.shape[-1] - 1)
        count_nll = F.cross_entropy(count_logits, safe_counts, reduction="none")
        count_nll[out_of_support] = float("inf")
        count_nll_values.extend(count_nll.detach().cpu().tolist())

        x_cond = normalize(batch.time, T_MAX) * cond_mask
        split_norm = normalize(cuts, T_MAX)
        cond_marks = batch.marks.masked_fill(~cond_mask, 0)
        if marked:
            mark_state = torch.full(target_mask.shape, flow_model.mask_token, device=device_eval, dtype=torch.long)
        else:
            mark_state = None

        if max_n == 0:
            time_nll = torch.zeros(B, device=device_eval)
        else:
            eps = (torch.rand((NLL_HUTCHINSON_PROBES, B, max_n), device=device_eval) < 0.5).float() * 2 - 1
            eps = eps * target_mask[None, :, :]

            def vector_field_and_divergence(x_value, flow_time):
                x = x_value.detach().requires_grad_(True)
                t = torch.full((B,), float(flow_time), device=device_eval, dtype=batch.time.dtype)
                if marked:
                    velocity, _ = flow_model.model(
                        x * target_mask, target_mask, x_cond, cond_mask,
                        t, split_norm, mark_state, cond_marks,
                        return_time_only=True,
                    )
                else:
                    velocity = flow_model.model(
                        x * target_mask, target_mask, x_cond, cond_mask, t, split_norm,
                    )
                velocity = velocity * target_mask
                trace_estimate = torch.zeros(B, device=device_eval, dtype=velocity.dtype)
                for probe_idx in range(NLL_HUTCHINSON_PROBES):
                    grad = torch.autograd.grad(
                        (velocity * eps[probe_idx]).sum(), x,
                        retain_graph=(probe_idx < NLL_HUTCHINSON_PROBES - 1),
                        create_graph=False,
                    )[0]
                    trace_estimate += (grad * eps[probe_idx]).sum(dim=-1)
                trace_estimate /= NLL_HUTCHINSON_PROBES
                return velocity.detach(), trace_estimate.detach()

            # Reverse integrate x(1)=observed target to x(0), accumulating log p change.
            # The network and ODE stay in model dtype; target coordinates and Jacobian were
            # computed in float64 above to avoid falsely clipping valid near-boundary events.
            model_dtype = next(flow_model.model.parameters()).dtype
            x = target.detach().to(dtype=model_dtype)
            log_density_change = torch.zeros(B, device=device_eval, dtype=model_dtype)
            ds = -1.0 / n_steps
            for step in range(n_steps):
                s_mid = 1.0 + (step + 0.5) * ds
                with torch.enable_grad():
                    v_mid, div_mid = vector_field_and_divergence(x, s_mid)
                x = (x + ds * v_mid * target_mask).detach()
                log_density_change += ds * div_mid

            # Density of n sorted iid Gaussian samples includes the n! order-statistic factor.
            prior = flow_model.prior
            mean = float(prior.GAUSS_mean.detach().cpu().item())
            scale = float(prior.GAUSS_var.detach().cpu().item())
            if scale <= 0:
                raise ValueError(f"Gaussian prior scale must be positive, got {scale}")
            log_normal = -0.5 * math.log(2.0 * math.pi) - math.log(scale)
            logp0_each = log_normal - 0.5 * ((x - mean) / scale) ** 2
            logp0 = (logp0_each * target_mask).sum(dim=1)
            time_nll = -(logp0 + log_density_change)
            # Change of variables from unconstrained coordinates to ordered times in [0, HORIZON].
            logdet_u_to_times = stick_breaking_logdet_u_to_times(target, target_mask, HORIZON)
            time_nll += logdet_u_to_times.to(dtype=time_nll.dtype)

        time_values = time_nll.detach().cpu().tolist()
        count_values = counts.detach().cpu().tolist()
        sequence_time_nll.extend(time_values)
        event_time_nll_sum += sum(v for v, n in zip(time_values, count_values) if n > 0)
        event_total += sum(count_values)
        evaluated_sequences += B

    return {
        "time_nll_nats_per_event": event_time_nll_sum / max(event_total, 1),
        "time_nll_nats_per_sequence": sum(sequence_time_nll) / max(len(sequence_time_nll), 1),
        "count_nll_nats_per_sequence": sum(count_nll_values) / max(len(count_nll_values), 1),
        "joint_count_time_nll_nats_per_sequence": (
            sum(a + b for a, b in zip(sequence_time_nll, count_nll_values)) / max(len(sequence_time_nll), 1)
        ),
        "events": event_total,
        "sequences": evaluated_sequences,
        "stickbreaking_clipped_events": clipped_events_total,
        "nonpositive_gap_events": nonpositive_gap_events_total,
        "horizon_boundary_events": horizon_boundary_events_total,
    }


# Use validation windows to check numerical integration stability before scoring the test set.
val_joint_16 = calculate_conditional_time_nll(flow, True, dm.val_dataloader(), 16, max_batches=1)
val_joint_32 = calculate_conditional_time_nll(flow, True, dm.val_dataloader(), 32, max_batches=1)
val_base_16 = calculate_conditional_time_nll(time_only_flow, False, dm.val_dataloader(), 16, max_batches=1)
val_base_32 = calculate_conditional_time_nll(time_only_flow, False, dm.val_dataloader(), 32, max_batches=1)
def relative_solver_change(low, high):
    denom = max(abs(high["time_nll_nats_per_event"]), 1e-8)
    return abs(high["time_nll_nats_per_event"] - low["time_nll_nats_per_event"]) / denom

solver_diffs = [
    relative_solver_change(val_joint_16, val_joint_32),
    relative_solver_change(val_base_16, val_base_32),
]
nll_solver_converged = max(solver_diffs) <= 0.05
if not nll_solver_converged:
    val_joint_64 = calculate_conditional_time_nll(flow, True, dm.val_dataloader(), 64, max_batches=1)
    val_base_64 = calculate_conditional_time_nll(time_only_flow, False, dm.val_dataloader(), 64, max_batches=1)
    changes_32_64 = [
        relative_solver_change(val_joint_32, val_joint_64),
        relative_solver_change(val_base_32, val_base_64),
    ]
    solver_diffs.extend(changes_32_64)
    NLL_STEPS = 64
    nll_solver_converged = max(changes_32_64) <= 0.05
print("Validation NLL solver relative changes (16 -> 32, then possibly 32 -> 64):", solver_diffs)
print("Selected test ODE steps:", NLL_STEPS)
print("NLL solver stability within 5%:", nll_solver_converged)

joint_nll = calculate_conditional_time_nll(flow, True, dm.test_dataloader(), NLL_STEPS)
baseline_nll = calculate_conditional_time_nll(time_only_flow, False, dm.test_dataloader(), NLL_STEPS)
candidate_time_nll_reduction_pct = 100.0 * (
    baseline_nll["time_nll_nats_per_event"] - joint_nll["time_nll_nats_per_event"]
) / max(abs(baseline_nll["time_nll_nats_per_event"]), 1e-8)
nll_boundary_valid = (
    joint_nll["stickbreaking_clipped_events"] == 0
    and baseline_nll["stickbreaking_clipped_events"] == 0
)
nll_values_finite = (
    math.isfinite(joint_nll["time_nll_nats_per_event"])
    and math.isfinite(baseline_nll["time_nll_nats_per_event"])
)
nll_metric_valid = nll_solver_converged and nll_boundary_valid and nll_values_finite
if not nll_solver_converged:
    nll_invalid_reason = "ODE solver stability check failed"
elif not nll_boundary_valid:
    nll_invalid_reason = "one or more target events were clipped by the stick-breaking transform"
elif not nll_values_finite:
    nll_invalid_reason = "time-NLL estimate was non-finite"
else:
    nll_invalid_reason = None
time_nll_reduction_pct = candidate_time_nll_reduction_pct if nll_metric_valid else None

print("=== Conditional time NLL validity ===")
if nll_metric_valid:
    print("Joint model time NLL (nats/event, conditional on true future count):", joint_nll["time_nll_nats_per_event"])
    print("Time-only baseline NLL (nats/event, conditional on true future count):", baseline_nll["time_nll_nats_per_event"])
    print("Relative time-NLL reduction (%):", time_nll_reduction_pct)
else:
    print("INVALID / NOT EVALUABLE:", nll_invalid_reason)
print("Joint model count NLL (nats/sequence):", joint_nll["count_nll_nats_per_sequence"])
print("Time-only baseline count NLL (same count model):", baseline_nll["count_nll_nats_per_sequence"])
print("Stick-breaking boundary-clipped events (joint / baseline):", joint_nll["stickbreaking_clipped_events"], baseline_nll["stickbreaking_clipped_events"])
print("Raw nonpositive time gaps (joint / baseline):", joint_nll["nonpositive_gap_events"], baseline_nll["nonpositive_gap_events"])
print("Raw horizon-boundary events (joint / baseline):", joint_nll["horizon_boundary_events"], baseline_nll["horizon_boundary_events"])
print("NLL estimator:", NLL_SOLVER_TAG, "| ODE steps:", NLL_STEPS, "| Hutchinson probes:", NLL_HUTCHINSON_PROBES)

result_path = run_dir / "test_results.json"
saved_result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {"dataset": DATASET_NAME}
saved_result.update({
    "time_nll_estimator": NLL_SOLVER_TAG,
    "time_nll_ode_steps": NLL_STEPS,
    "time_nll_hutchinson_probes": NLL_HUTCHINSON_PROBES,
    "time_nll_solver_validation_relative_changes": solver_diffs,
    "time_nll_solver_converged": nll_solver_converged,
    "time_nll_conditioning": "history and true future event count; no future marks",
    "time_nll_valid": nll_metric_valid,
    "time_nll_invalid_reason": nll_invalid_reason,
    "time_nll_boundary_valid": nll_boundary_valid,
    "joint_time_nll_nats_per_event": joint_nll["time_nll_nats_per_event"] if nll_metric_valid else None,
    "time_only_nll_nats_per_event": baseline_nll["time_nll_nats_per_event"] if nll_metric_valid else None,
    "time_nll_reduction_pct": time_nll_reduction_pct,
    "joint_count_nll_nats_per_sequence": joint_nll["count_nll_nats_per_sequence"],
    "baseline_count_nll_nats_per_sequence": baseline_nll["count_nll_nats_per_sequence"],
    "joint_count_time_nll_nats_per_sequence": joint_nll["joint_count_time_nll_nats_per_sequence"] if nll_metric_valid else None,
    "baseline_count_time_nll_nats_per_sequence": baseline_nll["joint_count_time_nll_nats_per_sequence"] if nll_metric_valid else None,
    "nll_stickbreaking_clipped_events_joint": joint_nll["stickbreaking_clipped_events"],
    "nll_stickbreaking_clipped_events_baseline": baseline_nll["stickbreaking_clipped_events"],
    "nll_nonpositive_gap_events_joint": joint_nll["nonpositive_gap_events"],
    "nll_nonpositive_gap_events_baseline": baseline_nll["nonpositive_gap_events"],
    "nll_horizon_boundary_events_joint": joint_nll["horizon_boundary_events"],
    "nll_horizon_boundary_events_baseline": baseline_nll["horizon_boundary_events"],
    "criterion1_pass_on_dataset": bool(nll_metric_valid and time_nll_reduction_pct >= 10.0),
})
result_path.write_text(json.dumps(saved_result, indent=2), encoding="utf-8")
print("Updated test result with approximate CNF time NLL:", result_path)
