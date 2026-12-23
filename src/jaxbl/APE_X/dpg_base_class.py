from collections.abc import Callable

import jax

from jaxbl.APE_X.exploration import ActionNoise
from jaxbl.APE_X.learner import ApexLearner
from jaxbl.math.jax_utils import convert_normalized_obs


class Ape_X_Deterministic_Policy_Gradient_Family(ApexLearner):
    _run_name = "APE_X_DPG"
    actor: Callable[..., jax.Array]
    # Exploration noise of one worker's next action from `(noise, key, start)`.
    _noise_step: Callable[..., jax.Array]

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        num_workers=1,
        *,
        target_network_update_tau=5e-4,
        param_broadcast_freq=20,
        **kwargs,
    ):
        self.target_network_update_tau = target_network_update_tau
        self.param_broadcast_freq = self._publish_freq = param_broadcast_freq
        self.policy_params = None
        self.critic_params = None
        self.target_policy_params = None
        self.target_critic_params = None
        super().__init__(env_builder, model_builder_maker, num_workers, **kwargs)

    @property
    def _train_state(self):
        return (
            self.policy_params,
            self.critic_params,
            self.target_policy_params,
            self.target_critic_params,
            self.opt_policy_state,
            self.opt_critic_state,
        )

    @_train_state.setter
    def _train_state(self, state):
        (
            self.policy_params,
            self.critic_params,
            self.target_policy_params,
            self.target_critic_params,
            self.opt_policy_state,
            self.opt_critic_state,
        ) = state

    def _acting_params(self):
        return self.policy_params

    def _get_actions(self, policy_params, obses):
        return self.actor(policy_params, None, convert_normalized_obs(obses))

    def _make_policy(self):
        return ActionNoise(
            self._get_actions,
            self._noise_step,
            self.action_size[0],
            self.epsilons,
            next(self.key_seq),
            self.seed,
        )

    def save_params(self, path):
        self.checkpoint_store.save(
            path,
            {
                "policy": self.policy_params,
                "critic": self.critic_params,
                "target_policy": self.target_policy_params,
                "target_critic": self.target_critic_params,
            },
        )

    def load_params(self, path):
        params = jax.device_put(self.checkpoint_store.restore(path))
        self.policy_params = params["policy"]
        self.critic_params = params["critic"]
        self.target_policy_params = params["target_policy"]
        self.target_critic_params = params["target_critic"]
        self.opt_policy_state = self.optimizer.init(self.policy_params)
        self.opt_critic_state = self.optimizer.init(self.critic_params)
