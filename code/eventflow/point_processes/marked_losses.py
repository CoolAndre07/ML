
import torch
import torch.nn.functional as F


def discrete_flow_matching_loss(
    logits,
    target_marks,
    target_mask,
    noisy_marks,
    t,
    mask_token=22,
):
    """
    Absorbing-mask Discrete Flow Matching loss.
    """
    masked_positions = (
        target_mask.bool() & (noisy_marks == mask_token)
    )

    ce = F.cross_entropy(
        logits.transpose(1, 2),
        target_marks.long(),
        reduction="none",
    )

    weight = 1.0 / (1.0 - t).clamp_min(1e-5)
    weighted_ce = ce * weight[:, None]

    numerator = (
        weighted_ce * masked_positions.float()
    ).sum()

    denominator = target_mask.float().sum().clamp_min(1.0)

    return numerator / denominator


def encode_stick_breaking_times(times, mask, horizon, eps=1e-12, return_clipped=False, return_double=False):
    """Encode ordered times; calculate stably in float64, preserving input dtype by default."""
    work = times.to(torch.float64)
    B, L = work.shape
    result = torch.zeros_like(work)
    previous = torch.zeros(B, device=work.device, dtype=work.dtype)
    clipped = torch.zeros(B, device=work.device, dtype=torch.long)
    for i in range(L):
        active = mask[:, i].bool()
        remaining = (float(horizon) - previous).clamp_min(eps)
        fraction_raw = (work[:, i] - previous) / remaining
        was_clipped = active & ((fraction_raw <= 0.0) | (fraction_raw >= 1.0))
        clipped += was_clipped.long()
        fraction = fraction_raw.clamp(eps, 1.0 - eps)
        encoded = torch.logit(fraction)
        result[:, i] = torch.where(active, encoded, torch.zeros_like(encoded))
        previous = torch.where(active, work[:, i], previous)
    if not return_double:
        result = result.to(dtype=times.dtype)
    if return_clipped:
        return result, clipped
    return result


def decode_stick_breaking_times(coordinates, mask, horizon):
    """Map unconstrained coordinates to strictly ordered times inside (0, horizon)."""
    B, L = coordinates.shape
    result = torch.zeros_like(coordinates)
    previous = torch.zeros(B, device=coordinates.device, dtype=coordinates.dtype)
    remaining = torch.full_like(previous, float(horizon))
    for i in range(L):
        active = mask[:, i].bool()
        gap = remaining * torch.sigmoid(coordinates[:, i])
        current = previous + gap
        result[:, i] = torch.where(active, current, torch.zeros_like(current))
        remaining = torch.where(active, remaining - gap, remaining)
        previous = torch.where(active, current, previous)
    return result


def stick_breaking_logdet_u_to_times(coordinates, mask, horizon, eps=1e-12):
    """Log |d(times)/d(coordinates)| for the finite-horizon stick transform."""
    B, L = coordinates.shape
    previous = torch.zeros(B, device=coordinates.device, dtype=coordinates.dtype)
    remaining = torch.full_like(previous, float(horizon))
    logdet = torch.zeros_like(previous)
    for i in range(L):
        active = mask[:, i].bool()
        u = coordinates[:, i]
        log_term = (
            torch.log(remaining.clamp_min(eps))
            + torch.nn.functional.logsigmoid(u)
            + torch.nn.functional.logsigmoid(-u)
        )
        logdet += torch.where(active, log_term, torch.zeros_like(log_term))
        gap = remaining * torch.sigmoid(u)
        current = previous + gap
        remaining = torch.where(active, remaining - gap, remaining)
        previous = torch.where(active, current, previous)
    return logdet

