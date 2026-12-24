import math
import numbers

import jax
import jax.numpy as jnp
import numpy as np


def entropy_target_from_sigma(action_dim: int, sigma_target: float) -> float:
    if sigma_target <= 0:
        raise ValueError("sigma_target must be greater than 0")
    return 0.5 * action_dim * np.log(2.0 * np.pi * np.e * sigma_target**2)


def truncated_mixture(quantiles, cut):
    """Concatenates and sorts quantile values, then truncates the highest values.

    Used in TQC and CrossQ_TQC algorithms to implement truncated quantile critics.

    Args:
        quantiles: List of quantile values from multiple critics to be mixed
        cut: Number of highest quantile values to remove

    Returns:
        Sorted and truncated quantile values with the highest 'cut' values removed
    """
    quantiles = jnp.concatenate(quantiles, axis=1)
    sorted_quantiles = jnp.sort(quantiles, axis=1)
    return sorted_quantiles[:, :-cut]


def q_log_pi(q, entropy_tau, clip=False, min_clip=-1.0, max_clip=0.0):
    q_submax = q - jnp.max(q, axis=1, keepdims=True)
    logsum = jax.nn.logsumexp(q_submax / entropy_tau, axis=1, keepdims=True)
    tau_log_pi = q_submax - entropy_tau * logsum
    # Munchausen RL (arXiv:2007.14430, Eq. 3): the scaled log-policy is unclipped by
    # default (soft-bootstrap term); the reward log-policy term passes clip=True to bound it.
    if clip:
        tau_log_pi = jnp.clip(tau_log_pi, min_clip, max_clip)
    return q_submax, tau_log_pi


def kl_divergence_discrete(p, q, eps: float = 1e-8):
    # eps guards log(0); the outer weight uses the raw p so zero-mass atoms drop out.
    log_p = jnp.log(p + eps)
    log_q = jnp.log(q + eps)
    return jnp.sum(p * (log_p - log_q))


def kl_divergence_continuous(p, q):
    p_mu, p_std = p
    q_mu, q_std = q
    variance_ratio = jnp.square(p_std / q_std)
    mean_difference = jnp.square((p_mu - q_mu) / q_std)
    return 0.5 * jnp.sum(
        variance_ratio + mean_difference - 1.0 - jnp.log(variance_ratio), axis=-1, keepdims=True
    )


def parse_ent_coef(ent_coef: str | float | int, *, default_auto: float = 1.0) -> tuple[bool, float]:
    """Parse ``ent_coef`` into ``(auto_entropy, initial_or_fixed_value)``."""
    if isinstance(ent_coef, str):
        if ent_coef == "auto":
            return True, float(default_auto)
        if ent_coef.startswith("auto_"):
            suffix = ent_coef[len("auto_") :]
            try:
                value = float(suffix)
            except ValueError as exc:
                raise ValueError(f"Invalid value for ent_coef: {ent_coef!r}") from exc
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("Initial auto ent_coef must be finite and positive")
            return True, value
        try:
            value = float(ent_coef)
        except ValueError as exc:
            raise ValueError(f"Invalid value for ent_coef: {ent_coef!r}") from exc
    elif isinstance(ent_coef, numbers.Real) and not isinstance(ent_coef, bool):
        value = float(ent_coef)
    else:
        raise ValueError(f"Invalid value for ent_coef: {ent_coef!r}")

    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Fixed ent_coef must be finite and nonnegative")
    return False, value


def gaussian_log_prob(mu, log_std, actions):
    """Diagonal Gaussian log-density summed over the action axis."""
    std = jnp.exp(log_std)
    return -0.5 * jnp.sum(
        jnp.square((actions - mu) / std) + 2.0 * log_std + jnp.log(2.0 * np.pi),
        axis=-1,
        keepdims=True,
    )


def tanh_squash_log_prob(pre_log_prob, pre_actions):
    """Numerically stable log-probability for tanh-squashed actions from pre-tanh samples.

    Applies ``log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u))`` (PPO+ Section 4.1)
    so saturated pre-actions remain finite without inverting ``tanh`` via ``atanh``.
    """
    correction = jnp.sum(
        2.0 * (jnp.log(2.0) - pre_actions - jax.nn.softplus(-2.0 * pre_actions)),
        axis=-1,
        keepdims=True,
    )
    if pre_log_prob.ndim != correction.ndim or pre_log_prob.shape != correction.shape:
        raise ValueError(
            f"pre_log_prob shape {pre_log_prob.shape} must match correction shape {correction.shape}"
        )
    return pre_log_prob - correction


def sample_squashed_gaussian(mu, log_std, key, *, sample_shape=(), bound_actions: bool = True):
    """Sample diagonal-Gaussian (optionally tanh-squashed) actions and exact float32 log-probs.

    Evaluates ``gaussian_log_prob`` on the quantized ``pre_actions`` sample (matching
    ``distrax.MultivariateNormalDiag.sample_and_log_prob``) so re-evaluating the same
    ``pre_actions`` at unchanged parameters yields bit-exact ``log_ratio == 0`` even on
    saturated policies with small ``std``.
    """
    std = jnp.exp(log_std)
    noise = jax.random.normal(key, (*sample_shape, *mu.shape), dtype=mu.dtype)
    if sample_shape:
        lead = (None,) * len(sample_shape)
        mu = mu[lead]
        log_std = log_std[lead]
        std = std[lead]
    pre_actions = mu + std * noise
    pre_log_prob = gaussian_log_prob(mu, log_std, pre_actions)
    if bound_actions:
        return (
            jax.nn.tanh(pre_actions),
            tanh_squash_log_prob(pre_log_prob, pre_actions),
            pre_actions,
        )
    return pre_actions, pre_log_prob, pre_actions
