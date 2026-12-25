import jax.numpy as jnp

from jaxbl.math.param_updates import reset_tau_tree, tree_random_normal_like
from jaxbl.SPR.spr import SPR


class BBF(SPR):
    _run_name = "BBF"

    def __init__(
        self,
        env_builder: callable,
        model_builder_maker,
        off_policy_fix=False,
        spr_weight=5.0,
        categorial_bar_n=51,
        categorial_max=250,
        categorial_min=-250,
        **kwargs,
    ):
        # Set BBF-specific defaults. off_policy_fix/spr_weight/categorial_* (and
        # shift_size/prediction_depth/intensity_scale) are owned by SPR.__init__;
        # setting them on self here would be clobbered when super() reapplies SPR's
        # defaults.
        bbf_kwargs = {
            "off_policy_fix": off_policy_fix,
            "spr_weight": spr_weight,
            "categorial_bar_n": categorial_bar_n,
            "categorial_max": categorial_max,
            "categorial_min": categorial_min,
            "double_q": True,
            "dueling_model": True,
            "n_step": 10,
            "prioritized_replay": True,
            "target_network_update_freq": 0,
            **kwargs,
        }

        super().__init__(env_builder, model_builder_maker, **bbf_kwargs)

    def setup_model(self):
        model_builder = self.model_builder_maker(
            self.observation_space,
            self.action_size,
            self.dueling_model,
            self.param_noise,
            self.categorial_bar_n,
            self.policy_kwargs,
        )
        (
            self.preproc,
            self.model,
            self.transition,
            self.projection,
            self.prediction,
            self.params,
        ) = model_builder(next(self.key_seq), print_model=True)
        self.target_params = tree_random_normal_like(next(self.key_seq), self.params)
        self.reset_taus = reset_tau_tree(self.params, "qnet", 0.5)
        self.soft_reset_freq = 40000
        self.optimizer = self._make_optimizer(self.learning_rate)
        self.opt_state = self.optimizer.init(self.params)
        self.delta_bar = (self.categorial_max - self.categorial_min) / (self.categorial_bar_n - 1)

        # Use common JIT compilation
        self._compile_common_functions()

    @property
    def _reset_period(self):
        """BBF always shrinks-and-perturbs on this period."""
        return self.soft_reset_freq

    def get_behavior_params(self):
        """BBF uses target_params for behavior (training-time actions)."""
        return self.target_params

    @property
    def _cuts_off_policy(self):
        """BBF anneals its return length instead and ignores ``off_policy_fix``."""
        return False

    def _return_schedule(self, steps):
        ratio = (
            jnp.minimum((steps % self.soft_reset_freq) / self.soft_reset_freq, 1 / 4) * 4
        )  # 0 ~ 1 increasing at 1/4
        n_steps = 10 - jnp.round(7 * ratio)  # 10 ~ 3 decreasing at 1/4
        start_horizon = 1 / (1 - 0.97)
        end_horizon = 1 / (1 - 0.997)
        horizon = (
            start_horizon + (end_horizon - start_horizon) * ratio
        )  # 0.97 ~ 0.997 increasing at 1/4
        gamma = 1 - 1 / horizon
        return n_steps, gamma

    def _compile_common_functions(self):
        super()._compile_common_functions()
        # The n-step length only shrinks within a reset period, so the number of updates
        # whose return outgrows the prediction depth is also the first update that fits.
        n_steps, _ = self._return_schedule(jnp.arange(self.soft_reset_freq))
        self._short_horizon_start = int(jnp.sum(n_steps > self.prediction_depth))

    def _return_horizon(self, first_update):
        """Two buckets, so the annealed n-step length compiles at most two executables."""
        if first_update % self.soft_reset_freq < self._short_horizon_start:
            return self.n_step
        return self.prediction_depth

    def run_name_update(self, run_name):
        if self.munchausen:
            run_name = "M-" + run_name
        if self.param_noise:
            run_name = "Noisy_" + run_name
        return run_name
