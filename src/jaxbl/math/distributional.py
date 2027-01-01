"""Pure distributional TD-target operator and backends.

This module owns the *scalar scaffolding* shared by every distributional Q-Net
``_target`` (C51, apex_c51, SPR, BBF): double-Q action selection, Munchausen
reward shaping, and the action-mixture weights. The representation-specific
projection step is delegated to a **Distributional backend**
(``CategoricalBackend`` or ``HLGaussBackend``), which
``make_distributional_backend`` selects from an agent's ``hl_gauss`` option.

Everything here is pure (no network calls, no ``self``, no PRNG) so it is
unit-testable with synthetic arrays. Callers compute next-state / current-state
distributions with their own ``get_q`` and pass them in.

See ``CONTEXT.md`` for the locked domain vocabulary and canonical-semantics
decisions (the canonical Munchausen form is ``c51.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol, overload

import jax
import jax.numpy as jnp

from jaxbl.math.metrics import support_metrics
from jaxbl.math.policy_math import q_log_pi


@dataclass(frozen=True)
class HLGaussTransform:
    """HL-Gauss transform between scalar values and a categorical distribution.

    Maps a scalar onto a fixed support by integrating a Gaussian over each bin
    (``to_probs``), and recovers a scalar as the support-weighted mean of a
    distribution (``to_scalar``). This is the histogram-loss / Gaussian-smoothing
    representation behind the ``hl_gauss`` option of C51, SPR and BBF.

    Stores only scalar geometry so ``support`` and ``centers`` are constructed
    inside traced functions and constant-folded by XLA with zero host-device copies.
    """

    support_min: float
    support_max: float
    n_bins: int
    sigma_ratio: float = 0.75

    @property
    def support(self) -> jax.Array:
        return jnp.linspace(self.support_min, self.support_max, self.n_bins + 1, dtype=jnp.float32)

    @property
    def centers(self) -> jax.Array:
        edges = self.support
        return (edges[:-1] + edges[1:]) / 2.0

    @property
    def sigma(self) -> float:
        return self.sigma_ratio * (self.support_max - self.support_min) / self.n_bins

    def to_probs(self, target: jax.Array) -> jax.Array:
        # target: [batch, 1] -> probs: [batch, n_bins]
        edges = self.support
        sigma = self.sigma
        target = jnp.clip(target, self.support_min, self.support_max)

        def f(target):
            cdf_evals = jax.scipy.special.erf((edges - target) / (jnp.sqrt(2.0) * sigma))
            z = cdf_evals[-1] - cdf_evals[0]
            bin_probs = cdf_evals[1:] - cdf_evals[:-1]
            return bin_probs / z

        return jax.vmap(f)(target)

    def to_scalar(self, probs: jax.Array) -> jax.Array:
        # probs: [batch, n, n_bins] -> scalar: [batch, n]
        centers = self.centers

        def f(probs):
            return jnp.sum(probs * centers)

        return jax.vmap(jax.vmap(f))(probs)


def categorical_projection(
    next_dist: jax.Array,
    shifted_atom_values: jax.Array,
    support_min: float,
    support_max: float,
    delta: float,
    n_bins: int,
) -> jax.Array:
    """Pure C51 projection of one batch of distributions onto the fixed support.

    Redistributes the probability mass of ``next_dist`` onto the ``n_bins`` fixed
    atoms after each atom has been shifted by the Bellman update to
    ``shifted_atom_values``. Mirrors ``c51.py``'s ``tdist`` / ``project_one``
    (the ``l == u`` integer-bracket form; numerically equivalent to the
    ``l -= 1 / u += 1`` form used in apex_c51).

    Args:
        next_dist: ``[B, n_bins]`` source probability mass per atom.
        shifted_atom_values: ``[B, n_bins]`` Bellman-shifted value of each atom.
        support_min: lower edge of the value support.
        support_max: upper edge of the value support.
        delta: spacing between adjacent atoms.
        n_bins: number of atoms.

    Returns:
        ``[B, n_bins]`` projected probability mass.
    """

    b = ((jnp.clip(shifted_atom_values, support_min, support_max) - support_min) / delta).astype(
        jnp.float32
    )
    lower = jnp.floor(b).astype(jnp.int32)
    upper = jnp.ceil(b).astype(jnp.int32)
    exact = lower == upper
    w_l = jnp.where(exact, next_dist, next_dist * (upper.astype(jnp.float32) - b))
    w_u = jnp.where(exact, jnp.zeros_like(next_dist), next_dist * (b - lower.astype(jnp.float32)))
    # [B, source atom, fixed atom] one-hot mass, reduced over source atoms. The added zeros are
    # exact, so the sums match the per-atom scatter form.
    atoms = jnp.arange(n_bins)
    mass = jnp.where(lower[..., None] == atoms, w_l[..., None], 0) + jnp.where(
        upper[..., None] == atoms, w_u[..., None], 0
    )
    return mass.sum(axis=1)


def validate_cvar_params(cvar_alpha: float, cvar_weight: float) -> tuple[float, float]:
    """Validate lower-tail CVaR fraction ``(0, 1]`` and mean/CVaR blend weight ``[0, 1]``."""
    alpha = float(cvar_alpha)
    weight = float(cvar_weight)
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("actor_cvar_alpha must be finite and in (0, 1]")
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("actor_cvar_weight must be finite and in [0, 1]")
    return alpha, weight


def categorical_cvar(
    probs: jax.Array,
    value_support: jax.Array,
    cvar_alpha: float = 1.0,
    cvar_weight: float = 1.0,
) -> jax.Array:
    """Compute a risk-neutral mean or lower-tail CVaR_alpha blend over a categorical distribution.

    When ``cvar_alpha >= 1.0`` or ``cvar_weight <= 0.0``, returns the exact
    risk-neutral expectation ``sum(probs * value_support, axis=-1)`` with zero
    extra operations. Otherwise computes the exact lower-tail ``CVaR_alpha``
    over ascending atoms in ``value_support`` and blends it with the mean:
    ``(1 - cvar_weight) * mean_q + cvar_weight * cvar_q``.

    Args:
        probs: ``(..., n_atoms)`` categorical probability masses summing to 1.
        value_support: ``(n_atoms,)`` ascending atom values.
        cvar_alpha: lower-tail mass fraction in ``(0, 1]``. ``1.0`` is risk-neutral.
        cvar_weight: blend weight in ``[0, 1]`` between risk-neutral mean (``0.0``)
            and pure lower-tail ``CVaR_alpha`` (``1.0``).

    Returns:
        ``(...)`` scalar values with the trailing atom axis reduced.
    """
    if not math.isfinite(cvar_alpha) or not math.isfinite(cvar_weight):
        raise ValueError("cvar_alpha and cvar_weight must be finite")
    mean_q = jnp.sum(probs * value_support, axis=-1)
    if cvar_alpha >= 1.0 or cvar_weight <= 0.0:
        return mean_q
    if cvar_alpha <= 0.0:
        raise ValueError("cvar_alpha must be positive")
    cdf = jnp.cumsum(probs, axis=-1)
    prev_cdf = cdf - probs
    tail_weights = jnp.clip(cvar_alpha - prev_cdf, 0.0, probs) / cvar_alpha
    cvar_q = jnp.sum(tail_weights * value_support, axis=-1)
    return (1.0 - cvar_weight) * mean_q + cvar_weight * cvar_q


class DistributionalBackend(Protocol):
    """Seam between the shared target operator and a value representation."""

    @property
    def atoms(self) -> jax.Array:
        """``[bins]`` value each bin represents."""
        ...

    def action_values(self, dist: jax.Array) -> jax.Array:
        """Map ``[B, A, bins]`` distributions to ``[B, A]`` scalar action values."""
        ...

    def project(
        self,
        next_dists: jax.Array,
        weights: jax.Array,
        entropy_shift: jax.Array | None,
        reward: jax.Array,
        not_terminated: jax.Array,
        gamma: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Build the ``[B, bins]`` target distribution from per-action next dists.

        Args:
            next_dists: ``[B, A, bins]`` next-state distributions.
            weights: ``[B, A]`` action-mixture weights (one-hot for greedy,
                ``pi_next`` for Munchausen).
            entropy_shift: ``[B, A]`` per-action support shift (``tau_log_pi_next``)
                or ``None`` for greedy (treated as 0).
            reward: ``[B, 1]`` (possibly Munchausen-shaped) reward.
            not_terminated: ``[B, 1]`` terminal mask.
            gamma: scalar or ``[B, 1]`` discount.

        Returns:
            ``[B, bins]`` target distribution and pre-projection support diagnostics.
        """
        ...


@dataclass(frozen=True)
class CategoricalBackend:
    """Fixed-atom C51 backend. Mixes Munchausen targets in *distribution space*."""

    support_min: float
    support_max: float
    delta: float
    n_bins: int

    @property
    def atoms(self) -> jax.Array:
        return jnp.linspace(self.support_min, self.support_max, self.n_bins, dtype=jnp.float32)

    def action_values(self, dist: jax.Array) -> jax.Array:
        # dist: [B, A, bins], atoms: [bins] -> [B, A]
        return jnp.sum(dist * self.atoms, axis=2)

    def project(
        self,
        next_dists: jax.Array,
        weights: jax.Array,
        entropy_shift: jax.Array | None,
        reward: jax.Array,
        not_terminated: jax.Array,
        gamma: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        support = self.atoms
        if entropy_shift is None:
            entropy_shift = jnp.zeros(weights.shape, dtype=support.dtype)
        # per-action shifted support: [B, A, bins]
        shifted_support = support[None, None, :] - entropy_shift[:, :, None]
        # broadcast gamma/not_terminated/reward to [B, 1, 1]
        scale = jnp.expand_dims(gamma * not_terminated, axis=2)
        target_atoms = scale * shifted_support + jnp.expand_dims(reward, axis=2)

        def project_action(next_dist_a, target_atoms_a):
            return categorical_projection(
                next_dist_a,
                target_atoms_a,
                self.support_min,
                self.support_max,
                self.delta,
                self.n_bins,
            )

        # vmap over the action axis (axis 1)
        dist_per_action = jax.vmap(project_action, in_axes=(1, 1), out_axes=1)(
            next_dists, target_atoms
        )
        return jnp.sum(jnp.expand_dims(weights, axis=2) * dist_per_action, axis=1), support_metrics(
            next_dists * weights[:, :, None], target_atoms, self.support_min, self.support_max
        )


@dataclass(frozen=True, eq=False)
class HLGaussBackend:
    """HL-Gauss backend. Mixes Munchausen targets in *scalar space*."""

    hl_gauss: HLGaussTransform

    @property
    def atoms(self) -> jax.Array:
        return self.hl_gauss.centers

    def action_values(self, dist: jax.Array) -> jax.Array:
        # dist: [B, A, bins] -> [B, A]
        return self.hl_gauss.to_scalar(dist)

    def project(
        self,
        next_dists: jax.Array,
        weights: jax.Array,
        entropy_shift: jax.Array | None,
        reward: jax.Array,
        not_terminated: jax.Array,
        gamma: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        next_q = self.hl_gauss.to_scalar(next_dists)  # [B, A]
        if entropy_shift is None:
            entropy_shift = jnp.zeros(next_q.shape, dtype=next_q.dtype)
        next_vals = (
            jnp.sum(weights * (next_q - entropy_shift), axis=1, keepdims=True) * not_terminated
        )
        target_q = next_vals * gamma + reward
        return self.hl_gauss.to_probs(target_q), support_metrics(
            jnp.ones_like(target_q), target_q, self.hl_gauss.support[0], self.hl_gauss.support[-1]
        )


def make_distributional_backend(
    *, hl_gauss: bool, support_min: float, support_max: float, n_bins: int
) -> DistributionalBackend:
    """Select the value representation of a distributional Q-head."""
    if hl_gauss:
        return HLGaussBackend(HLGaussTransform(support_min, support_max, n_bins))
    return CategoricalBackend(
        support_min=support_min,
        support_max=support_max,
        delta=(support_max - support_min) / (n_bins - 1),
        n_bins=n_bins,
    )


@dataclass(frozen=True)
class MunchausenSpec:
    """Munchausen reward-shaping hyperparameters."""

    alpha: float
    tau: float


@overload
def distributional_td_target(
    *,
    next_dists: jax.Array,
    actions: jax.Array,
    reward: jax.Array,
    not_terminated: jax.Array,
    gamma: jax.Array,
    backend: DistributionalBackend,
    online_next_dists: jax.Array | None = None,
    behavior_dists: jax.Array | None = None,
    munchausen: MunchausenSpec | None = None,
    return_diagnostics: Literal[False] = False,
) -> jax.Array:
    ...


@overload
def distributional_td_target(
    *,
    next_dists: jax.Array,
    actions: jax.Array,
    reward: jax.Array,
    not_terminated: jax.Array,
    gamma: jax.Array,
    backend: DistributionalBackend,
    online_next_dists: jax.Array | None = None,
    behavior_dists: jax.Array | None = None,
    munchausen: MunchausenSpec | None = None,
    return_diagnostics: Literal[True],
) -> tuple[jax.Array, dict[str, jax.Array]]:
    ...


def distributional_td_target(
    *,
    next_dists: jax.Array,
    actions: jax.Array,
    reward: jax.Array,
    not_terminated: jax.Array,
    gamma: jax.Array,
    backend: DistributionalBackend,
    online_next_dists: jax.Array | None = None,
    behavior_dists: jax.Array | None = None,
    munchausen: MunchausenSpec | None = None,
    return_diagnostics: bool = False,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Compute the distributional TD target distribution ``[B, bins]``.

    Owns the scalar scaffolding shared by every distributional ``_target``;
    delegates the representation-specific projection to ``backend``.

    Double-Q is expressed purely by which distributions the caller passes:
    ``online_next_dists`` (online next-state dists) drives action selection when
    present, and ``behavior_dists`` carries the current-state distributions used
    by the Munchausen addon (online if double-Q else target). When they are
    ``None`` the target-network ``next_dists`` is used instead.

    Args:
        next_dists: ``[B, A, bins]`` target-network next-state distributions.
        actions: ``[B, 1]`` taken actions (Munchausen addon index).
        reward: ``[B, 1]`` reward.
        not_terminated: ``[B, 1]`` terminal mask.
        gamma: scalar or ``[B, 1]`` discount (broadcasts either way).
        backend: distributional backend adapter.
        online_next_dists: ``[B, A, bins]`` online next-state dists for double-Q
            action selection; falls back to ``next_dists`` when ``None``.
        behavior_dists: ``[B, A, bins]`` current-state dists for the Munchausen
            addon; required when ``munchausen`` is set.
        munchausen: Munchausen spec, or ``None`` for the greedy target.
        return_diagnostics: include probability mass clipped before projection.

    Returns:
        ``[B, bins]`` target distribution.
    """
    selection_dists = next_dists if online_next_dists is None else online_next_dists

    if munchausen is None:
        q_next = backend.action_values(selection_dists)
        greedy = jnp.argmax(q_next, axis=1)
        weights = jax.nn.one_hot(greedy, q_next.shape[1], dtype=next_dists.dtype)
        target, metrics = backend.project(
            next_dists,
            weights,
            None,
            reward,
            not_terminated,
            gamma,
        )
        return (target, metrics) if return_diagnostics else target

    tau = munchausen.tau
    q_next = backend.action_values(selection_dists)
    sub_q, tau_log_pi_next = q_log_pi(q_next, tau)
    pi_next = jax.nn.softmax(sub_q / tau)

    if behavior_dists is None:
        raise ValueError("munchausen target requires behavior_dists")
    q_k = backend.action_values(behavior_dists)
    _, clipped_tau_log_pi = q_log_pi(q_k, tau, clip=True)
    addon = jnp.take_along_axis(clipped_tau_log_pi, actions, axis=1)
    shaped_reward = reward + munchausen.alpha * addon

    target, metrics = backend.project(
        next_dists,
        pi_next,
        tau_log_pi_next,
        shaped_reward,
        not_terminated,
        gamma,
    )
    return (target, metrics) if return_diagnostics else target
