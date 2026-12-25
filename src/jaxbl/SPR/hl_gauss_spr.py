from copy import deepcopy

import jax

from jaxbl.math.distributional import (
    DistributionalBackend,
    HLGaussBackend,
    HLGaussTransform,
)
from jaxbl.math.param_updates import reset_tau_tree
from jaxbl.SPR.spr import SPR


class HL_GAUSS_SPR(SPR):
    _run_name = "HL_GAUSS_SPR"

    def __init__(
        self,
        env_builder: callable,
        model_builder_maker,
        off_policy_fix=False,
        spr_weight=5.0,
        scaled_by_reset=False,
        categorial_bar_n=51,
        categorial_max=250,
        categorial_min=-250,
        **kwargs,
    ):
        # Set HL_GAUSS_SPR-specific defaults. off_policy_fix/spr_weight/scaled_by_reset/
        # categorial_* (and shift_size/prediction_depth/intensity_scale) are owned by
        # SPR.__init__; setting them on self here would be clobbered when super()
        # reapplies SPR's defaults.
        hl_gauss_spr_kwargs = {
            "off_policy_fix": off_policy_fix,
            "spr_weight": spr_weight,
            "scaled_by_reset": scaled_by_reset,
            "categorial_bar_n": categorial_bar_n,
            "categorial_max": categorial_max,
            "categorial_min": categorial_min,
            "exploration_fraction": 0,
            "exploration_final_eps": 0,
            "exploration_initial_eps": 0,
            "train_freq": 1,
            "double_q": True,
            "dueling_model": True,
            # NOTE: diverges from the SPR parent default (n_step=3, tuned "better than
            # 10 in breakout"). Kept at 10 as the HL-Gauss variant's own default; not yet
            # re-tuned. Align to 3 only with experimental confirmation.
            "n_step": 10,
            "prioritized_replay": True,
            "param_noise": True,
            "target_network_update_freq": 0,
            **kwargs,
        }

        super().__init__(env_builder, model_builder_maker, **hl_gauss_spr_kwargs)

    @property
    def _backend(self) -> DistributionalBackend:
        return HLGaussBackend(self.hl_gauss)

    def _value_support(self) -> jax.Array:
        return self.hl_gauss.centers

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
        # NOTE: diverges from the SPR parent, which seeds the target net with
        # tree_random_normal_like (random re-init). This variant uses a plain copy of
        # the online params. Both are valid target-init regimes; difference is intentional.
        self.target_params = deepcopy(self.params)
        if self.scaled_by_reset:
            self.reset_taus = reset_tau_tree(self.params, "qnet", 0.2)
            self.soft_reset_freq = 40000

        self.opt_state = self.optimizer.init(self.params)

        self.hl_gauss = HLGaussTransform.build(
            self.categorial_min, self.categorial_max, self.categorial_bar_n
        )

        # Use common JIT compilation
        self._compile_common_functions()
