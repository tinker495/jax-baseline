"""Serializable checkpoint state for the local algorithm families.

Sibling to :mod:`jaxbl.core.checkpoint` (the schedule) and
:mod:`jaxbl.core.rollout` (the rollout loop): where
:class:`~jaxbl.core.checkpoint.CheckpointController` owns the checkpoint
*schedule*, this module owns the checkpoint *state* an agent persists to warm-start
training and run eval-consistent behaviour.

:class:`CheckpointState` is the DPG family-wide spine. The per-algorithm network
bundle -- the only part that varies across DDPG/TD3/SAC/TQC/CrossQ/TD7 -- is
supplied by each algorithm as its own typed JAX pytree dataclass bundle and carried in
the ``params`` field (with the eval-time snapshot in ``eval_snapshot``). The spine
itself never names a concrete algorithm's parameters.

Serialization rides the existing pytree
:class:`~jaxbl.core.checkpoint_store.CheckpointStore`: every field is a
pytree node, so the struct *is* the wire format. There is no spine-level
``to_state``/``from_state`` ladder; the sibling ``CheckpointController`` and
``RunningMeanStd`` keep their own and are embedded here as plain ``dict`` fields.

This is deliberately not an exact execution-resume snapshot: optimizer moments,
PRNG streams, replay contents, and environment state are not serialized.
"""

from dataclasses import dataclass
from typing import Any

import jax


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ACCheckpointState:
    """Actor-critic parameters and the observation statistics used for inference."""

    actor_params: Any
    critic_params: Any
    obs_rms_state: dict | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class QNetCheckpointState:
    """Q-Net parameters plus optional discounted-return statistics."""

    params: Any
    reward_rms_state: dict | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CheckpointState:
    """The serializable warm-start spine an off-policy DPG agent saves and restores.

    Fields:
        params: The algorithm's own registered JAX pytree dataclass checkpoint bundle
            (the real seam). The spine treats it opaquely.
        train_steps_count: Gradient-step counter (``np.int64`` scalar).
        ckpt_residual: Training-cadence residual carried across save/load
            (``np.float32`` scalar).
        controller_state: ``CheckpointController.to_state()`` schedule snapshot.
        eval_snapshot: The ``{"encoder", "policy"}`` behaviour-state captured for
            eval-consistent action selection; ``None`` until the first snapshot.
        obs_rms_state / action_obs_rms_state / checkpoint_obs_rms_state: optional RMS
            observation-normalizer states (``RunningMeanStd.to_state()``); ``None``
            when observation RMS normalization is disabled or the normalizer has
            not been snapshotted.
        reward_rms_state: Discounted-return statistics used to normalize rewards;
            the worker-local partial returns are intentionally not serialized.
    """

    params: Any
    train_steps_count: Any
    ckpt_residual: Any
    controller_state: dict
    eval_snapshot: Any | None = None
    obs_rms_state: dict | None = None
    action_obs_rms_state: dict | None = None
    checkpoint_obs_rms_state: dict | None = None
    reward_rms_state: dict | None = None
