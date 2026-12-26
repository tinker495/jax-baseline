import jax
import jax.numpy as jnp
import optax

from jaxbl.core.update_schedule import SCAN_UNROLL
from jaxbl.IMPALA.base_class import IMPALA_Family
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.param_updates import add_shared_critic_grad


class SurrogateIMPALA(IMPALA_Family):
    """Shared V-trace + minibatch/epoch surrogate machinery for IMPALA_PPO/IMPALA_SPO.

    Both share identical model setup, V-trace preprocessing, and the
    minibatch/epoch optimization loop; they differ only in the per-sample actor
    loss supplied through ``_actor_loss_discrete``/``_actor_loss_continuous``. Subclasses
    keep those plus their own ``learn``.
    """

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        num_workers=1,
        *,
        ppo_eps=0.2,
        epoch_num=3,
        **kwargs,
    ):
        self.minibatch_size = 256
        self.epoch_num = epoch_num
        self.ppo_eps = ppo_eps
        super().__init__(env_builder, model_builder_maker, num_workers, **kwargs)

    def _optimizer_updates_per_train_step(self):
        return self.epoch_num * (self.batch_size * self.sample_size // self.minibatch_size)

    def setup_model(self):
        model_builder = self.model_builder_maker(
            self.observation_space, self.action_size, self.action_type, self.policy_kwargs
        )
        self.actor, self.critic, self.actor_params, self.critic_params = model_builder(
            next(self.key_seq), print_model=True
        )
        self.actor_opt_state = self.optimizer.init(self.actor_params)
        self.critic_opt_state = self.optimizer.init(self.critic_params)

        self._train_step = jax.jit(self._train_step)
        self.preprocess = jax.jit(self.preprocess)
        self._actor_loss = (
            jax.jit(self._actor_loss_discrete)
            if self.action_type == "discrete"
            else jax.jit(self._actor_loss_continuous)
        )

    def preprocess(
        self,
        actor_params,
        critic_params,
        key,
        obses,
        actions,
        mu_log_prob,
        rewards,
        nxtobses,
        terminateds,
        truncateds,
    ):
        # Every array starts with (rollout, step).
        obses = convert_normalized_obs(obses)
        nxtobses = convert_normalized_obs(nxtobses)
        value = jax.vmap(self.critic, in_axes=(None, None, None, 0))(
            critic_params, actor_params, key, obses
        )
        next_value = jax.vmap(self.critic, in_axes=(None, None, None, 0))(
            critic_params, actor_params, key, nxtobses
        )
        pi_prob = jax.vmap(self.get_logprob, in_axes=(0, 0, None))(
            jax.vmap(self.actor, in_axes=(None, None, 0))(actor_params, key, obses),
            actions,
            key,
        )
        vs, rho, adv = self._compute_vtrace(
            pi_prob, mu_log_prob, rewards, terminateds, truncateds, value, next_value
        )
        obses = {key: jnp.vstack(value) for key, value in obses.items()}
        actions = jnp.vstack(actions)
        vs = jnp.vstack(vs)
        mu_prob = jnp.vstack(mu_log_prob)
        pi_prob = jnp.vstack(pi_prob)
        rho = jnp.vstack(rho)
        adv = jnp.vstack(adv)
        return obses, actions, vs, mu_prob, pi_prob, rho, adv

    def _train_step(
        self,
        actor_params,
        critic_params,
        actor_opt_state,
        critic_opt_state,
        key,
        obses,
        actions,
        mu_log_prob,
        rewards,
        nxtobses,
        terminateds,
        truncateds,
    ):
        obses, actions, vs, mu_prob, pi_prob, rho, adv = self.preprocess(
            actor_params,
            critic_params,
            key,
            obses,
            actions,
            mu_log_prob,
            rewards,
            nxtobses,
            terminateds,
            truncateds,
        )

        def i_f(idx, vals):
            (
                actor_params,
                critic_params,
                actor_opt_state,
                critic_opt_state,
                key,
                critic_loss,
                actor_loss,
                entropy_loss,
            ) = vals
            use_key, key = jax.random.split(key)
            batch_idxes = jax.random.permutation(use_key, jnp.arange(vs.shape[0])).reshape(
                -1, self.minibatch_size
            )
            obses_batch = {key: value[batch_idxes] for key, value in obses.items()}
            actions_batch = actions[batch_idxes]
            vs_batch = vs[batch_idxes]
            mu_prob_batch = mu_prob[batch_idxes]
            pi_prob_batch = pi_prob[batch_idxes]
            adv_batch = adv[batch_idxes]

            def f(updates, input):
                actor_params, critic_params, actor_opt_state, critic_opt_state, key = updates
                obs, act, vs, mu_prob, pi_prob, adv = input
                use_key, key = jax.random.split(key)
                (_, (actor_loss, entropy_loss)), actor_grad = jax.value_and_grad(
                    self._actor_loss, has_aux=True
                )(actor_params, obs, act, mu_prob, pi_prob, adv, use_key)
                critic_loss, (critic_grad, shared_grad) = jax.value_and_grad(
                    self._critic_loss, argnums=(0, 1)
                )(critic_params, actor_params, obs, vs, use_key)
                actor_grad = add_shared_critic_grad(actor_grad, shared_grad, self.val_coef)
                # IMPALA never logs optimizer norms, so updates skip those reductions.
                actor_updates, actor_opt_state = self.optimizer.update(
                    actor_grad, actor_opt_state, params=actor_params, diagnostics=False
                )
                critic_updates, critic_opt_state = self.optimizer.update(
                    critic_grad, critic_opt_state, params=critic_params, diagnostics=False
                )
                actor_params = optax.apply_updates(actor_params, actor_updates)
                critic_params = optax.apply_updates(critic_params, critic_updates)
                return (actor_params, critic_params, actor_opt_state, critic_opt_state, key), (
                    critic_loss,
                    actor_loss,
                    entropy_loss,
                )

            updates, losses = jax.lax.scan(
                f,
                (actor_params, critic_params, actor_opt_state, critic_opt_state, key),
                (
                    obses_batch,
                    actions_batch,
                    vs_batch,
                    mu_prob_batch,
                    pi_prob_batch,
                    adv_batch,
                ),
                unroll=SCAN_UNROLL,
            )
            actor_params, critic_params, actor_opt_state, critic_opt_state, key = updates
            cl, al, el = losses
            critic_loss += jnp.mean(cl)
            actor_loss += jnp.mean(al)
            entropy_loss += jnp.mean(el)
            return (
                actor_params,
                critic_params,
                actor_opt_state,
                critic_opt_state,
                key,
                critic_loss,
                actor_loss,
                entropy_loss,
            )

        val = jax.lax.fori_loop(
            0,
            self.epoch_num,
            i_f,
            (actor_params, critic_params, actor_opt_state, critic_opt_state, key, 0.0, 0.0, 0.0),
        )
        (
            actor_params,
            critic_params,
            actor_opt_state,
            critic_opt_state,
            key,
            critic_loss,
            actor_loss,
            entropy_loss,
        ) = val
        return (
            actor_params,
            critic_params,
            actor_opt_state,
            critic_opt_state,
            key,
            critic_loss / self.epoch_num,
            actor_loss / self.epoch_num,
            entropy_loss / self.epoch_num,
            jnp.mean(rho),
            jnp.mean(vs),
        )
