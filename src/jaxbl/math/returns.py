import jax
import jax.numpy as jnp

# Both estimators below bootstrap a timeout from the value of its own observation, V(s_t): the next
# entry of a rollout may already belong to the next episode. The last step of a rollout that ends
# neither way bootstraps from the exact V(s_T).


def discount_with_terminated(rewards, terminateds, truncateds, values, next_values, gamma, valid):
    """Discounted returns of one worker, ``[T, 1]``."""
    # Rows that are not valid return 0 and pass nothing on to the steps before them.
    # rewards/terminateds/truncateds arrive flat ([T]) from the scalar-per-step
    # buffer, while the critic's values keep a trailing unit dim ([T, 1]).
    # Align them so the scan stays [T, 1], as in get_gaes.
    rewards = rewards.reshape(values.shape)
    terminateds = terminateds.reshape(values.shape).astype(bool)
    truncateds = truncateds.reshape(values.shape).astype(bool)
    valid = valid.reshape(values.shape)

    def f(ret, info):
        reward, term, trunc, value, valid = info
        bootstrap = jnp.where(term, jnp.zeros_like(value), jnp.where(trunc, value, ret))
        ret = jnp.where(valid, reward + gamma * bootstrap, 0)
        return ret, ret

    _, discounted = jax.lax.scan(
        f, next_values[-1], (rewards, terminateds, truncateds, values, valid), reverse=True
    )
    return discounted


def get_gaes(rewards, terminateds, truncateds, values, next_values, gamma, lamda, valid):
    # Rows that are not valid get advantage 0 and pass nothing on to the steps before them.
    # rewards/terminateds/truncateds arrive flat ([T]) from the scalar-per-step
    # buffer, while the critic's values/next_values keep a trailing unit dim
    # ([T, 1]). Align them so deltas stays [T, 1]; otherwise [T] broadcasts
    # against [T, 1] into a [T, T] matrix and the scan carry shape blows up.
    rewards = rewards.reshape(values.shape)
    terminateds = terminateds.reshape(values.shape).astype(bool)
    truncateds = truncateds.reshape(values.shape).astype(bool)
    bootstrap = jnp.where(
        terminateds, jnp.zeros_like(values), jnp.where(truncateds, values, next_values)
    )
    valid = valid.reshape(values.shape)
    deltas = jnp.where(valid, rewards + gamma * bootstrap - values, jnp.zeros_like(values))

    def f(last_gae_lam, info):
        delta, boundary = info
        continuation = jnp.where(boundary, jnp.zeros_like(last_gae_lam), last_gae_lam)
        last_gae_lam = delta + gamma * lamda * continuation
        return last_gae_lam, last_gae_lam

    _, advs = jax.lax.scan(
        f,
        jnp.zeros_like(deltas[0]),
        (deltas, terminateds | truncateds | ~valid),
        reverse=True,
    )
    return advs


ADVANTAGE_NORMALIZE_SCOPES = ("batch", "minibatch")


def masked_mean(x, valid=None):
    """Mean of ``x`` over the ``valid`` rows, or over all rows without a mask; 0 if none is valid."""
    if valid is None:
        return jnp.mean(x)
    if x.ndim != valid.ndim:
        raise ValueError(f"Cannot align a mask of shape {valid.shape} with values of {x.shape}")
    x, valid = jnp.broadcast_arrays(x, valid)
    return jnp.sum(jnp.where(valid, x, 0)) / jnp.maximum(jnp.sum(valid), 1)


def masked_std(x, valid=None):
    """Population standard deviation of ``x`` over the ``valid`` rows."""
    return jnp.sqrt(masked_mean(jnp.square(x - masked_mean(x, valid)), valid))


def normalize_advantage(adv, valid):
    """Standardize the valid advantages to zero mean / unit std (eps-guarded); the others get 0.

    Reduces over every valid element of ``adv``, so the scope is set by what is passed
    in: the whole flattened rollout gives batch-scope normalization (once per
    update), a single minibatch gives minibatch-scope normalization (PPO2-style,
    recomputed per minibatch per epoch).
    """
    normalized = (adv - masked_mean(adv, valid)) / (masked_std(adv, valid) + 1e-6)
    return jnp.where(valid, normalized, 0)


def validate_advantage_normalize_scope(scope):
    if scope not in ADVANTAGE_NORMALIZE_SCOPES:
        raise ValueError(
            f"gae_normalize_scope must be one of {ADVANTAGE_NORMALIZE_SCOPES}, got {scope!r}"
        )
    return scope


def get_vtrace(rewards, rhos, c_ts, terminateds, truncateds, values, next_values, gamma):
    terminateds = terminateds.astype(bool)
    truncateds = truncateds.astype(bool)
    bootstrap = jnp.where(
        terminateds, jnp.zeros_like(values), jnp.where(truncateds, values, next_values)
    )
    deltas = rhos * (rewards + gamma * bootstrap - values)

    def f(last_v, info):
        delta, c_t, term, trunc = info
        boundary = jnp.logical_or(term, trunc)
        continuation = jnp.where(boundary, jnp.zeros_like(last_v), last_v)
        last_v = delta + gamma * c_t * continuation
        return last_v, last_v

    _, A = jax.lax.scan(
        f,
        jnp.zeros((1,), dtype=jnp.float32),
        (deltas, c_ts, terminateds, truncateds),
        reverse=True,
    )
    return A + values
