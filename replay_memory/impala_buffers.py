"""IMPALA worker-local rollout buffer.

Unlike off-policy replay it stores the behavior policy's ``log_prob``, which V-trace needs for
importance sampling. The core reaches it only through the ``WorkerReplayBufferFactory`` seam.
"""

import numpy as np

from jaxbl.core.distributed_runtime import ImpalaBatch


class EpochBuffer:
    """The latest ``size`` steps of one worker.

    ``env_dict`` gives the ``shape`` and ``dtype`` of ``action``, ``log_prob``, ``reward``,
    ``terminated``, ``truncated`` and of every ``obs:<key>`` and ``next_obs:<key>``.
    """

    def __init__(self, size: int, env_dict: dict):
        self._size = size
        self._count = 0
        self._columns = {
            name: np.zeros((size, *spec["shape"]), spec["dtype"]) for name, spec in env_dict.items()
        }

    def __len__(self) -> int:
        return min(self._count, self._size)

    def add(self, obs_t, action, log_prob, reward, nxtobs_t, terminated, truncated=False) -> None:
        step = {
            **{f"obs:{key}": value for key, value in obs_t.items()},
            "action": action,
            "log_prob": log_prob,
            "reward": reward,
            **{f"next_obs:{key}": value for key, value in nxtobs_t.items()},
            "terminated": terminated,
            "truncated": truncated,
        }
        row = self._count % self._size
        for name, column in self._columns.items():
            column[row] = np.reshape(step[name], column.shape[1:])
        self._count += 1

    def get_buffer(self) -> ImpalaBatch:
        rows = {name: column[: len(self)].copy() for name, column in self._columns.items()}
        return ImpalaBatch(
            obses=_observations(rows, "obs:"),
            actions=rows["action"],
            mu_log_prob=rows["log_prob"],
            rewards=rows["reward"],
            nxtobses=_observations(rows, "next_obs:"),
            terminateds=rows["terminated"],
            truncateds=rows["truncated"],
        )


def _observations(rows: dict, prefix: str) -> dict:
    return {name.removeprefix(prefix): rows[name] for name in rows if name.startswith(prefix)}
