"""Scalar learner diagnostics computed from the tensors used by an update."""

import jax
import jax.numpy as jnp

from jaxbl.math.policy_math import MAX_LOG_RATIO
from jaxbl.math.returns import masked_mean, masked_std


def _weighted(value, weight):
    return jnp.where(weight > 0, jnp.asarray(value) * weight, 0)


@jax.jit
def _start_totals(metrics, metric_counts):
    return (
        {name: _weighted(value, metric_counts[name]) for name, value in metrics.items()},
        {name: jnp.asarray(metric_counts[name]) for name in metrics},
    )


@jax.jit
def _add_totals(totals, metrics, metric_counts):
    sums, counts = totals
    return (
        {name: sums[name] + _weighted(metrics[name], metric_counts[name]) for name in sums},
        {name: counts[name] + metric_counts[name] for name in counts},
    )


@jax.jit
def _mean_totals(totals):
    sums, counts = totals
    return {name: sums[name] / jnp.maximum(counts[name], 1) for name in sums}, counts


class MetricTotals:
    """Count-weighted means of per-report metrics, weighted like :func:`reduce_metrics`.

    Reports are folded in one at a time, so each compiled call sees a fixed input structure.
    A pulse-sized tuple would recompile for every new report count: checkpoint pulses vary
    from one to ~1000 chunks, and a diagnostic pulse spent up to 25 s compiling its reducer.
    A metric missing from a report gets no contribution from that report.
    """

    def __init__(self):
        self.sums = {}
        self.counts = {}

    def add(self, metrics, metric_counts):
        shared = [name for name in metrics if name in self.sums]
        if shared:
            sums, counts = _add_totals(
                ({name: self.sums[name] for name in shared}, {n: self.counts[n] for n in shared}),
                {name: metrics[name] for name in shared},
                {name: metric_counts[name] for name in shared},
            )
            self.sums.update(sums)
            self.counts.update(counts)
        new = [name for name in metrics if name not in self.sums]
        if new:
            sums, counts = _start_totals(
                {name: metrics[name] for name in new}, {name: metric_counts[name] for name in new}
            )
            self.sums.update(sums)
            self.counts.update(counts)

    def means(self):
        """Return ``(means, counts)`` like :func:`reduce_metrics`."""
        return _mean_totals((self.sums, self.counts))


@jax.jit
def reduce_metrics(metrics, metric_counts):
    """Average along the update axis, excluding zero-count observations."""
    means = {}
    counts = {}
    for name, values in metrics.items():
        values = jnp.asarray(values)
        weights = jnp.asarray(metric_counts[name])
        counts[name] = jnp.sum(weights)
        weights = weights.reshape((-1,) + (1,) * (values.ndim - 1))
        means[name] = jnp.sum(jnp.where(weights > 0, values * weights, 0), axis=0) / jnp.maximum(
            counts[name], 1
        )
    return means, counts


def array_metrics(values: jax.Array, prefix: str) -> dict[str, jax.Array]:
    return {
        f"{prefix}_mean": jnp.mean(values),
        f"{prefix}_std": jnp.std(values),
        f"{prefix}_min": jnp.min(values),
        f"{prefix}_max": jnp.max(values),
    }


def td_metrics(
    predictions: jax.Array, targets: jax.Array, prefix: str = "loss/td"
) -> dict[str, jax.Array]:
    """Summarize target minus prediction, independently of the optimized loss."""
    residual = jnp.ravel(targets) - jnp.ravel(predictions)
    return {
        f"{prefix}_signed_mean": jnp.mean(residual),
        f"{prefix}_abs_mean": jnp.mean(jnp.abs(residual)),
        f"{prefix}_abs_p95": jnp.percentile(jnp.abs(residual), 95),
    }


def rollout_metrics(values, targets, raw_advantages, valid) -> dict[str, jax.Array]:
    """Statistics of the valid rows of a rollout; every array has the shape of ``valid``.

    The explained variance is NaN for constant targets, but 0 like the rest without a valid row.
    """
    target_std = masked_std(targets, valid)
    return {
        "loss/explained_variance": jnp.where(
            target_std > 0,
            1 - jnp.square(masked_std(targets - values, valid) / target_std),
            jnp.where(jnp.any(valid), jnp.nan, 0.0),
        ),
        "loss/value_mean": masked_mean(values, valid),
        "loss/value_std": masked_std(values, valid),
        "loss/mean_target": masked_mean(targets, valid),
        "loss/target_std": target_std,
        "loss/advantage_mean": masked_mean(raw_advantages, valid),
        "loss/advantage_std": masked_std(raw_advantages, valid),
    }


def gaussian_metrics(log_std: jax.Array, valid: jax.Array | None = None) -> dict[str, jax.Array]:
    std = jnp.exp(log_std)
    std_mean, log_std_mean = masked_mean(std, valid), masked_mean(log_std, valid)
    if valid is not None:
        # The mean takes the place of the other rows, so the valid ones set the extrema. Without a
        # valid row it is 0.
        std = jnp.where(valid, std, std_mean)
        log_std = jnp.where(valid, log_std, log_std_mean)
    return {
        "loss/policy_std_mean": std_mean,
        "loss/policy_std_min": jnp.min(std),
        "loss/policy_std_max": jnp.max(std),
        "loss/log_std_mean": log_std_mean,
        "loss/log_std_min": jnp.min(log_std),
        "loss/log_std_max": jnp.max(log_std),
    }


def policy_ratio_metrics(new_log_prob, old_log_prob, clip_eps, valid=None) -> dict[str, jax.Array]:
    log_ratio = new_log_prob - old_log_prob
    ratio = jnp.exp(log_ratio)
    return {
        # One unbounded sample would turn the logged mean into inf.
        "loss/approx_kl": masked_mean(
            jnp.expm1(jnp.minimum(log_ratio, MAX_LOG_RATIO)) - log_ratio, valid
        ),
        "loss/clip_fraction": masked_mean(jnp.abs(ratio - 1) > clip_eps, valid),
    }


def replay_metrics(weights, priorities) -> dict[str, jax.Array]:
    """Priorities submitted by the learner; ESS concerns sampled IS weights only."""
    priorities = jnp.ravel(priorities)
    weights = jnp.broadcast_to(jnp.ravel(weights), priorities.shape)
    return {
        "loss/priority_mean": jnp.mean(priorities),
        "loss/priority_max": jnp.max(priorities),
        "loss/priority_p95": jnp.percentile(priorities, 95),
        "loss/is_weight_mean": jnp.mean(weights),
        "loss/is_weight_min": jnp.min(weights),
        "loss/is_weight_max": jnp.max(weights),
        "loss/is_weight_ess": jnp.square(jnp.sum(weights)) / jnp.sum(jnp.square(weights)),
    }


def categorical_metrics(
    probabilities, target_probs, support, prefix: str = "loss"
) -> dict[str, jax.Array]:
    if probabilities.shape[-1] != support.size:
        raise ValueError("categorical support must have one value per probability bin")
    target_log = jnp.log(jnp.maximum(target_probs, jnp.finfo(target_probs.dtype).tiny))
    online_log = jnp.log(jnp.maximum(probabilities, jnp.finfo(probabilities.dtype).tiny))
    return {
        f"{prefix}/categorical_cross_entropy": -jnp.mean(
            jnp.sum(target_probs * online_log, axis=-1)
        ),
        f"{prefix}/categorical_kl": jnp.mean(
            jnp.sum(target_probs * (target_log - online_log), axis=-1)
        ),
        f"{prefix}/target_entropy": -jnp.mean(jnp.sum(target_probs * target_log, axis=-1)),
        f"{prefix}/online_edge_mass_low": jnp.mean(probabilities[..., 0]),
        f"{prefix}/online_edge_mass_high": jnp.mean(probabilities[..., -1]),
        f"{prefix}/target_edge_mass_low": jnp.mean(target_probs[..., 0]),
        f"{prefix}/target_edge_mass_high": jnp.mean(target_probs[..., -1]),
    }


def support_metrics(
    probabilities, target_atoms, support_min, support_max, prefix: str = "loss"
) -> dict[str, jax.Array]:
    """Probability mass outside the support before projection, summed per sample."""
    return {
        f"{prefix}/support_clipped_mass_low": jnp.mean(
            jnp.sum(
                (probabilities * (target_atoms < support_min)).reshape(probabilities.shape[0], -1),
                axis=1,
            )
        ),
        f"{prefix}/support_clipped_mass_high": jnp.mean(
            jnp.sum(
                (probabilities * (target_atoms > support_max)).reshape(probabilities.shape[0], -1),
                axis=1,
            )
        ),
    }


def quantile_metrics(quantiles, taus=None, prefix: str = "loss") -> dict[str, jax.Array]:
    """Distribution width and adjacent crossings, with outputs ordered by tau."""
    if taus is not None:
        quantiles = jnp.take_along_axis(
            quantiles, jnp.argsort(jnp.broadcast_to(taus, quantiles.shape), axis=-1), axis=-1
        )
    return {
        f"{prefix}/quantile_spread": jnp.mean(
            jnp.max(quantiles, axis=-1) - jnp.min(quantiles, axis=-1)
        ),
        f"{prefix}/quantile_crossing_rate": (
            jnp.mean(quantiles[..., :-1] > quantiles[..., 1:])
            if quantiles.shape[-1] > 1
            else jnp.asarray(0.0)
        ),
    }
