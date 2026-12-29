import jax
import jax.numpy as jnp
import optax

from jaxbl.core.timeseries import rollout_minibatches
from jaxbl.core.update_schedule import SCAN_UNROLL
from jaxbl.IMPALA.base_class import IMPALA_Family
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.param_updates import actor_critic_grads


class MinibatchIMPALA(IMPALA_Family):
    """Shared epoch and minibatch updates for PPO, SPO and TPPO."""

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        num_workers=1,
        *,
        epoch_num=3,
        **kwargs,
    ):
        self.minibatch_size = 256
        self.epoch_num = epoch_num
        super().__init__(env_builder, model_builder_maker, num_workers, **kwargs)

    def _optimizer_updates_per_train_step(self):
        return self.epoch_num * (self.batch_size * self.sample_size // self.minibatch_size)

    def _policy_reference(self, prob, mu_log_prob, pi_prob):
        """The two fixed policy inputs for the variant's actor loss."""
        raise NotImplementedError

    def _train_step(
        self,
        actor_params,
        critic_params,
        actor_opt_state,
        critic_opt_state,
        key,
        obs_series,
        actions,
        mu_log_prob,
        rewards,
        terminateds,
        truncateds,
        episode_starts=None,
    ):
        obses, actions, vs, prob, pi_prob, rho, adv = self.preprocess(
            actor_params,
            critic_params,
            key,
            obs_series,
            actions,
            mu_log_prob,
            rewards,
            terminateds,
            truncateds,
            episode_starts,
        )

        reference = self._policy_reference(prob, mu_log_prob.reshape(-1, 1), pi_prob)

        shuffle_obs, read_obs = rollout_minibatches(
            obses, obs_series, self._series_spec, episode_starts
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
            batches = jax.tree.map(lambda x: x[batch_idxes], (actions, vs, reference, adv))
            batches = (shuffle_obs(batch_idxes), *batches)

            def f(updates, input):
                actor_params, critic_params, actor_opt_state, critic_opt_state, key = updates
                obs, act, vs, reference, adv = input
                obs = convert_normalized_obs(read_obs(obs))
                use_key, key = jax.random.split(key)
                aux, (actor_grad, critic_grad) = actor_critic_grads(
                    self.actor,
                    lambda actor, x: self._actor_loss(actor, x, act, *reference, adv, use_key),
                    lambda critic, actor, x: self._critic_loss(critic, actor, x, vs, use_key),
                    (actor_params, critic_params),
                    obs,
                    use_key,
                    self.val_coef,
                )
                _, critic_loss, (actor_loss, entropy_loss) = aux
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
                batches,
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


class SurrogateIMPALA(MinibatchIMPALA):
    """PPO and SPO use the behavior and pre-update action log-probabilities."""

    def __init__(
        self, env_builder, model_builder_maker, num_workers=1, *, ppo_eps=0.2, epoch_num=3, **kwargs
    ):
        self.ppo_eps = ppo_eps
        super().__init__(
            env_builder, model_builder_maker, num_workers, epoch_num=epoch_num, **kwargs
        )

    def _policy_reference(self, prob, mu_log_prob, pi_prob):
        return mu_log_prob, pi_prob
