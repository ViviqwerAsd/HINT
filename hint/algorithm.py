"""Group-level HINT decisions, independent of the worker and rollout backends."""

import math

import torch


def groups(uids):
    mapping = {}
    for i, uid in enumerate(uids):
        mapping.setdefault(uid, []).append(i)
    return list(mapping.values())


def rescue_indices(uids, scores):
    """Exactly one retry for each group in which all binary rewards are zero."""
    totals = scores.sum(-1)
    return [i for ids in groups(uids) if totals[ids].eq(0).all() for i in ids]


@torch.no_grad()
def affinity(log_ratio, advantages, response_mask, clip=0.2):
    """EUR, UC and Affinity for one question, over all its completion tokens."""
    delta = math.log1p(clip)
    if delta <= 0:
        raise ValueError("clip must be positive")
    active = response_mask.bool()
    z = log_ratio[active].float()
    mass = advantages[active].float().abs()
    if not torch.isfinite(z).all() or not torch.isfinite(mass).all():
        raise ValueError("Non-finite log-ratio or advantage on an active token")
    inside = z.abs() <= delta
    weights = mass[inside]
    denom = weights.sum().clamp_min(1e-12)
    eur = weights.sum() / mass.sum().clamp_min(1e-12)
    mu = (weights * z[inside]).sum() / denom
    uc = ((weights * (z[inside] - mu).square()).sum() / denom).sqrt()
    return eur, uc, eur * torch.exp(-uc / (delta / 2))


@torch.no_grad()
def apply_aapo(batch, uids, guided, clip, exponent):
    """Weight GRPO before sharding. One full-batch policy update per rollout."""
    if not math.isfinite(exponent) or exponent < 1:
        raise ValueError("AAPO requires lambda >= 1")
    ids_by_question = groups(uids)
    stats = []
    # verl recomputes the anchor under q. The sampler saw q+h for rescued groups.
    anchor = batch["old_log_probs"].float()
    behavior = batch["rollout_log_probs"].float()
    advantages = batch["advantages"].clone()
    old = anchor.clone()
    for ids in ids_by_question:
        if not any(guided[ids]):
            continue
        if not all(guided[ids]):
            raise ValueError("Mixed rollout sources in a single group")
        eur, uc, alpha = affinity(
            anchor[ids] - behavior[ids],
            advantages[ids],
            batch["response_mask"][ids],
            clip,
        )
        weight = alpha.pow(exponent)
        # Positive, detached scaling commutes with the clipped GRPO objective.
        advantages[ids] *= weight
        old[ids] = behavior[ids]
        stats.append(torch.stack((eur, uc, alpha, weight)))
    batch["advantages"] = advantages
    batch["old_log_probs"] = old
    metrics = {"hint/rescue_fraction": len(stats) / len(ids_by_question)}
    if stats:
        values = torch.stack(stats).mean(0).tolist()
        metrics.update(
            zip(("hint/eur", "hint/uc", "hint/affinity", "hint/weight"), values)
        )
    return metrics
