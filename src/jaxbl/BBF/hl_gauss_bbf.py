import jax
import jax.numpy as jnp

from jaxbl.BBF.bbf import BBF
from jaxbl.math.distributional import (
    DistributionalBackend,
    HLGaussBackend,
    HLGaussTransform,
)
from jaxbl.math.param_updates import reset_tau_tree, tree_random_normal_like


class HL_GAUSS_BBF(BBF):
    _run_name = "HL_GAUSS_BBF"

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
        # Set HL_GAUSS_BBF-specific defaults. off_policy_fix/spr_weight/categorial_*
        # (and shift_size/prediction_depth/intensity_scale) are owned by SPR.__init__
        # (see BBF).
        hl_gauss_bbf_kwargs = {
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

        super().__init__(env_builder, model_builder_maker, **hl_gauss_bbf_kwargs)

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

        self.hl_gauss = HLGaussTransform.build(
            self.categorial_min, self.categorial_max, self.categorial_bar_n
        )

        # Use common JIT compilation
        self._compile_common_functions()

    @property
    def _backend(self) -> DistributionalBackend:
        return HLGaussBackend(self.hl_gauss)

    def _value_support(self) -> jax.Array:
        return self.hl_gauss.centers

    def _return_schedule(self, steps, xp=jnp):
        n_steps, _ = super()._return_schedule(steps, xp)
        return n_steps, self.gamma
