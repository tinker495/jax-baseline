from collections.abc import Callable

import jax

from jaxbl.APE_X.exploration import EpsilonGreedy
from jaxbl.APE_X.learner import ApexLearner


class Ape_X_Family(ApexLearner):
    _run_name = "APE_X"
    # Greedy actions for `(params, obses, key)`, one index per row.
    _get_actions: Callable[..., jax.Array]

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        num_workers=1,
        *,
        double_q=False,
        dueling_model=False,
        target_network_update_freq=2000,
        param_noise=False,
        munchausen=False,
        **kwargs,
    ):
        self.double_q = double_q
        self.dueling_model = dueling_model
        self.target_network_update_freq = self._publish_freq = int(target_network_update_freq)
        self.param_noise = param_noise
        self.munchausen = munchausen
        self.munchausen_alpha = 0.9
        self.munchausen_entropy_tau = 0.03
        self.params = None
        self.target_params = None
        super().__init__(env_builder, model_builder_maker, num_workers, **kwargs)

    @property
    def _train_state(self):
        return self.params, self.target_params, self.opt_state

    @_train_state.setter
    def _train_state(self, state):
        self.params, self.target_params, self.opt_state = state

    def _acting_params(self):
        return self.params

    def _metric_suffixes(self):
        # Under parameter noise no worker has an epsilon to tell it from the others.
        return [""] * self.num_workers if self.param_noise else super()._metric_suffixes()

    def _make_policy(self):
        return EpsilonGreedy(
            self._get_actions,
            self.action_size[0],
            self.num_workers,
            None if self.param_noise else self.epsilons,
            next(self.key_seq),
            self.seed,
        )

    def run_name_update(self, run_name):
        if self.munchausen:
            run_name = "M-" + run_name
        if self.param_noise:
            run_name = "Noisy_" + run_name
        if self.dueling_model:
            run_name = "Dueling_" + run_name
        if self.double_q:
            run_name = "Double_" + run_name
        return super().run_name_update(run_name)

    def save_params(self, path):
        self.checkpoint_store.save(path, self.params)

    def load_params(self, path):
        self.params = self.target_params = jax.device_put(self.checkpoint_store.restore(path))
