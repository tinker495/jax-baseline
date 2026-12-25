import jax.numpy as jnp

from jaxbl.math.param_updates import tree_random_normal_like
from jaxbl.SPR.spr import SPR


class BBF(SPR):
    _run_name = "BBF"
    _reset_share = 0.5

    def __init__(
        self,
        env_builder: callable,
        model_builder_maker,
        off_policy_fix=False,
        spr_weight=5.0,
        categorial_bar_n=51,
        categorial_max=250,
        categorial_min=-250,
        hl_gauss: bool = False,
        **kwargs,
    ):
        if off_policy_fix:
            raise ValueError(
                "BBF does not support off_policy_fix: it anneals its return length "
                "instead of cutting returns at the first off-policy action"
            )

        # Set BBF-specific defaults. spr_weight/categorial_* (and
        # shift_size/prediction_depth/intensity_scale) are owned by SPR.__init__;
        # setting them on self here would be clobbered when super() reapplies SPR's
        # defaults.
        bbf_kwargs = {
            "spr_weight": spr_weight,
            "categorial_bar_n": categorial_bar_n,
            "categorial_max": categorial_max,
            "categorial_min": categorial_min,
            "hl_gauss": hl_gauss,
            "double_q": True,
            "dueling_model": True,
            "n_step": 10,
            # SPR always explores with NoisyNet and zeroes its epsilon schedule. BBF can run
            # without NoisyNet, so it restores the schedule of Q_Network_Family.
            "exploration_initial_eps": 1.0,
            "exploration_final_eps": 0.02,
            "exploration_fraction": 0.3,
            "prioritized_replay": True,
            "target_network_update_freq": 0,
            **kwargs,
        }

        super().__init__(env_builder, model_builder_maker, **bbf_kwargs)

    def _initial_target_params(self):
        """BBF starts from random target weights with either value representation."""
        return tree_random_normal_like(next(self.key_seq), self.params)

    @property
    def _resets(self):
        """BBF always shrinks-and-perturbs."""
        return True

    def _return_schedule(self, steps):
        ratio = (
            jnp.minimum((steps % self.soft_reset_freq) / self.soft_reset_freq, 1 / 4) * 4
        )  # 0 ~ 1 increasing at 1/4
        n_steps = 10 - jnp.round(7 * ratio)  # 10 ~ 3 decreasing at 1/4
        if self.hl_gauss:
            # HL-Gauss BBF has always kept the configured discount instead of annealing it.
            return n_steps, self.gamma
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
