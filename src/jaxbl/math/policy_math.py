import math

import jax
import jax.numpy as jnp

# Bound on the log of the highest power of the policy ratio in a loss. exp overflows float32 at
# ~88.7, but adaptive optimizers square the gradient, so that power overflows from ~44.4. The rest
# of the range is headroom for the advantage and the score function.
MAX_LOG_RATIO = 20.0


def entropy_target_from_sigma(action_dim: int, sigma_target: float) -> float:
    if sigma_target <= 0:
        raise ValueError("sigma_target must be greater than 0")
    return 0.5 * action_dim * math.log(2.0 * math.pi * math.e * sigma_target**2)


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
    return sorted_quantiles[:, : sorted_quantiles.shape[1] - cut]


def q_log_pi(q, entropy_tau, clip=False, min_clip=-1.0, max_clip=0.0):
    q_submax = q - jnp.max(q, axis=1, keepdims=True)
    logsum = jax.nn.logsumexp(q_submax / entropy_tau, axis=1, keepdims=True)
    tau_log_pi = q_submax - entropy_tau * logsum
    # Munchausen RL (arXiv:2007.14430, Eq. 3): the scaled log-policy is unclipped by
    # default (soft-bootstrap term); the reward log-policy term passes clip=True to bound it.
    if clip:
        tau_log_pi = jnp.clip(tau_log_pi, min_clip, max_clip)
    return q_submax, tau_log_pi


def bounded_policy_ratio(log_ratio, loss_degree=1):
    """exp(log_ratio), bounded so that the loss, its gradient and the squared gradient stay finite.

    ``loss_degree`` is the highest power of the ratio in the loss: 1 for PPO and TPPO, 2 for the
    squared penalty of SPO. An unbounded ratio also turns a zero advantage into ``0 * inf = NaN``.
    Ratios above the bound get no gradient.
    """
    return jnp.exp(jnp.minimum(log_ratio, MAX_LOG_RATIO / loss_degree))


def categorical_log_prob(log_probs, action):
    return jnp.take_along_axis(log_probs, action.astype(jnp.int32), axis=1)


def categorical_entropy(log_probs):
    return -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1, keepdims=True)


def kl_divergence_discrete(log_p, log_q):
    """KL(p || q) from ``log_softmax`` outputs, which stay finite where a probability underflows."""
    return jnp.sum(jnp.exp(log_p) * (log_p - log_q), axis=-1, keepdims=True)


def kl_divergence_continuous(p, q):
    p_mu, p_std = p
    q_mu, q_std = q
    variance_ratio = jnp.square(p_std / q_std)
    mean_difference = jnp.square((p_mu - q_mu) / q_std)
    return 0.5 * jnp.sum(
        variance_ratio + mean_difference - 1.0 - jnp.log(variance_ratio), axis=-1, keepdims=True
    )
