"""Pure-NumPy Continuous Multi-Agent PPO (Actor-Critic + GAE + Adam).

Designed for shared-parameter multi-agent football control where every
outfield player observes canonical team-relative spatial features (26D)
and outputs continuous movement & kick-intent vectors (6D).
"""

from __future__ import annotations

import numpy as np

OBS_DIM_MAPPO = 28
ACT_DIM_MAPPO = 6
_LOG_2PI = float(np.log(2.0 * np.pi))


def _tanh_grad(y: np.ndarray) -> np.ndarray:
    return 1.0 - y * y


def compute_gae(rewards, values, dones, last_value=0.0, gamma=0.99, lam=0.95):
    """Compute Generalized Advantage Estimation (GAE-lambda) and returns."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float64)
    gae = 0.0
    next_val = float(last_value)
    for t in range(n - 1, -1, -1):
        non_term = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_val * non_term - values[t]
        gae = delta + gamma * lam * non_term * gae
        advantages[t] = gae
        next_val = values[t]
    returns = advantages + np.asarray(values, dtype=np.float64)
    return advantages, returns


class ContinuousPPO:
    """Shared-policy continuous Gaussian PPO with separate Actor/Critic MLPs."""

    def __init__(self, obs_dim=OBS_DIM_MAPPO, act_dim=ACT_DIM_MAPPO,
                 lr=3e-4, gamma=0.99, gae_lambda=0.95, clip_eps=0.2,
                 entropy_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, seed=0):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

        rng = np.random.default_rng(seed)

        def ortho_layer(fan_in, fan_out, gain=np.sqrt(2.0)):
            w = rng.normal(0.0, gain / np.sqrt(fan_in), (fan_in, fan_out))
            b = np.zeros(fan_out, dtype=np.float64)
            return w, b

        # Actor MLP
        self.Wa1, self.ba1 = ortho_layer(obs_dim, 64, 1.0)
        self.Wa2, self.ba2 = ortho_layer(64, 64, 1.0)
        self.Wmu, self.bmu = ortho_layer(64, act_dim, 0.1)
        self.log_std = np.full(act_dim, -0.5, dtype=np.float64)

        # Critic MLP
        self.Wc1, self.bc1 = ortho_layer(obs_dim, 64, 1.0)
        self.Wc2, self.bc2 = ortho_layer(64, 64, 1.0)
        self.Wv, self.bv = ortho_layer(64, 1, 1.0)

        # Adam state
        self._adam_t = 0
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}

    def _params(self):
        return {
            "Wa1": self.Wa1, "ba1": self.ba1,
            "Wa2": self.Wa2, "ba2": self.ba2,
            "Wmu": self.Wmu, "bmu": self.bmu,
            "log_std": self.log_std,
            "Wc1": self.Wc1, "bc1": self.bc1,
            "Wc2": self.Wc2, "bc2": self.bc2,
            "Wv": self.Wv, "bv": self.bv,
        }

    # ------------------------------------------------------------------ #
    # forward / act
    # ------------------------------------------------------------------ #
    def forward_batch(self, obs_batch: np.ndarray):
        """Vectorized forward pass for (B, obs_dim) batch."""
        x = np.atleast_2d(np.asarray(obs_batch, dtype=np.float64))
        ha1 = np.tanh(x @ self.Wa1 + self.ba1)
        ha2 = np.tanh(ha1 @ self.Wa2 + self.ba2)
        mu = np.tanh(ha2 @ self.Wmu + self.bmu)

        hc1 = np.tanh(x @ self.Wc1 + self.bc1)
        hc2 = np.tanh(hc1 @ self.Wc2 + self.bc2)
        val = (hc2 @ self.Wv + self.bv)[:, 0]

        ls = np.clip(self.log_std, -2.5, 0.5)
        std = np.exp(ls)
        cache = (x, ha1, ha2, mu, hc1, hc2, val, ls, std)
        return mu, std, val, cache

    def act_batch(self, obs_batch: np.ndarray, deterministic: bool = False):
        """Sample (or take mean) actions for a batch of agent observations."""
        mu, std, val, _ = self.forward_batch(obs_batch)
        if deterministic:
            actions = mu.copy()
        else:
            noise = np.random.normal(0.0, 1.0, size=mu.shape)
            actions = np.clip(mu + std * noise, -1.5, 1.5)
        log_probs = -0.5 * (
            ((actions - mu) / std) ** 2 + 2.0 * np.log(std) + _LOG_2PI
        ).sum(axis=1)
        return actions, log_probs, val

    def forward_single(self, obs: np.ndarray):
        mu, std, val, _ = self.forward_batch(obs[None, :])
        return mu[0], std[0], float(val[0])

    # ------------------------------------------------------------------ #
    # PPO gradient & update
    # ------------------------------------------------------------------ #
    def compute_loss_and_grads(self, obs, actions, old_log_probs,
                               advantages, returns):
        """Compute scalar PPO+value+entropy loss and exact parameter gradients."""
        b = obs.shape[0]
        mu, std, val, cache = self.forward_batch(obs)
        x, ha1, ha2, _, hc1, hc2, _, ls, std = cache

        diff = actions - mu
        inv_var = 1.0 / (std * std)
        log_probs = -0.5 * ((diff * diff) * inv_var + 2.0 * ls + _LOG_2PI).sum(axis=1)
        ratios = np.exp(np.clip(log_probs - old_log_probs, -15.0, 15.0))

        surr1 = ratios * advantages
        clipped = np.clip(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
        surr2 = clipped * advantages
        policy_loss = -float(np.minimum(surr1, surr2).mean())

        # Unclipped indicator: gradient flows only when surrogate isn't clipped
        use_unclipped = (
            ((advantages >= 0.0) & (ratios <= 1.0 + self.clip_eps))
            | ((advantages < 0.0) & (ratios >= 1.0 - self.clip_eps))
        ).astype(np.float64)
        d_logp = -(ratios * advantages * use_unclipped) / b

        # Entropy bonus: H = sum(0.5*log(2*pi*e) + ls)
        entropy = float((0.5 * np.log(2.0 * np.pi * np.e) + ls).sum())
        value_loss = float(((val - returns) ** 2).mean())
        total_loss = policy_loss + self.vf_coef * value_loss - self.entropy_coef * entropy

        # Backprop actor
        d_mu = d_logp[:, None] * (diff * inv_var)
        d_zmu = d_mu * _tanh_grad(mu)
        g_Wmu = ha2.T @ d_zmu
        g_bmu = d_zmu.sum(axis=0)
        d_ha2 = d_zmu @ self.Wmu.T
        d_za2 = d_ha2 * _tanh_grad(ha2)
        g_Wa2 = ha1.T @ d_za2
        g_ba2 = d_za2.sum(axis=0)
        d_ha1 = d_za2 @ self.Wa2.T
        d_za1 = d_ha1 * _tanh_grad(ha1)
        g_Wa1 = x.T @ d_za1
        g_ba1 = d_za1.sum(axis=0)

        # log_std gradient from policy + entropy
        d_ls_policy = (d_logp[:, None] * ((diff * diff) * inv_var - 1.0)).sum(axis=0)
        active_ls = ((self.log_std >= -2.5) & (self.log_std <= 0.5)).astype(np.float64)
        g_log_std = (d_ls_policy - self.entropy_coef) * active_ls

        # Backprop critic
        d_val = (2.0 * self.vf_coef / b) * (val - returns)[:, None]
        g_Wv = hc2.T @ d_val
        g_bv = d_val.sum(axis=0)
        d_hc2 = d_val @ self.Wv.T
        d_zc2 = d_hc2 * _tanh_grad(hc2)
        g_Wc2 = hc1.T @ d_zc2
        g_bc2 = d_zc2.sum(axis=0)
        d_hc1 = d_zc2 @ self.Wc2.T
        d_zc1 = d_hc1 * _tanh_grad(hc1)
        g_Wc1 = x.T @ d_zc1
        g_bc1 = d_zc1.sum(axis=0)

        grads = {
            "Wa1": g_Wa1, "ba1": g_ba1,
            "Wa2": g_Wa2, "ba2": g_ba2,
            "Wmu": g_Wmu, "bmu": g_bmu,
            "log_std": g_log_std,
            "Wc1": g_Wc1, "bc1": g_bc1,
            "Wc2": g_Wc2, "bc2": g_bc2,
            "Wv": g_Wv, "bv": g_bv,
        }
        info = {
            "loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
        }
        return total_loss, grads, info

    def _adam_step(self, grads: dict):
        # Global gradient norm clipping
        total_sq = sum(float((g * g).sum()) for g in grads.values())
        norm = float(np.sqrt(total_sq))
        scale = min(1.0, self.max_grad_norm / (norm + 1e-8))

        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_corr = 1.0 - b1 ** self._adam_t
        b2_corr = 1.0 - b2 ** self._adam_t

        for name, param in self._params().items():
            g = grads[name] * scale
            m = b1 * self._m[name] + (1.0 - b1) * g
            v = b2 * self._v[name] + (1.0 - b2) * (g * g)
            self._m[name] = m
            self._v[name] = v
            m_hat = m / b1_corr
            v_hat = v / b2_corr
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

        self.log_std[:] = np.clip(self.log_std, -2.5, 0.5)

    def update(self, obs, actions, old_log_probs, advantages, returns,
               epochs=4, batch_size=256):
        """Run PPO epochs over flattened multi-agent rollout batch."""
        obs = np.asarray(obs, dtype=np.float64)
        actions = np.asarray(actions, dtype=np.float64)
        old_log_probs = np.asarray(old_log_probs, dtype=np.float64)
        advantages = np.asarray(advantages, dtype=np.float64)
        returns = np.asarray(returns, dtype=np.float64)

        n = obs.shape[0]
        if n == 0:
            return {}

        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        last_info = {}
        for _ in range(epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                _, grads, last_info = self.compute_loss_and_grads(
                    obs[idx], actions[idx], old_log_probs[idx],
                    advantages[idx], returns[idx],
                )
                self._adam_step(grads)
        return last_info

    def imitate_batch(self, obs, target_actions, epochs=12, batch_size=256, lr=1.5e-3):
        """Supervised behavioral-cloning warm-start for actor mean network.

        Balances kick frames and movement frames so rare kick decisions are
        learned cleanly alongside 10-player off-ball positioning.
        """
        obs = np.asarray(obs, dtype=np.float64)
        targets = np.clip(np.asarray(target_actions, dtype=np.float64), -0.95, 0.95)
        n = obs.shape[0]
        if n == 0:
            return 0.0

        shot_idx = np.where(targets[:, 2] >= 0.74)[0]
        pass_idx = np.where((targets[:, 2] > 0.0) & (targets[:, 2] < 0.74))[0]
        kick_idx = np.where(targets[:, 2] > 0.0)[0]
        move_idx = np.where(targets[:, 2] <= 0.0)[0]

        saved_lr = self.lr
        self.lr = lr
        last_loss = 0.0
        try:
            steps_per_epoch = max(1, n // batch_size)
            for _ in range(epochs):
                for _ in range(steps_per_epoch):
                    if len(shot_idx) > 0 and len(pass_idx) > 0 and len(move_idx) > 0:
                        q = batch_size // 4
                        s_sel = np.random.choice(shot_idx, size=q, replace=True)
                        p_sel = np.random.choice(pass_idx, size=q, replace=True)
                        m_sel = np.random.choice(move_idx, size=batch_size - 2 * q, replace=True)
                        idx = np.concatenate([s_sel, p_sel, m_sel])
                    elif len(kick_idx) > 0 and len(move_idx) > 0:
                        half = batch_size // 2
                        k_sel = np.random.choice(kick_idx, size=half, replace=True)
                        m_sel = np.random.choice(move_idx, size=batch_size - half, replace=True)
                        idx = np.concatenate([k_sel, m_sel])
                    else:
                        idx = np.random.choice(n, size=min(batch_size, n), replace=False)

                    xb = obs[idx]
                    yb = targets[idx]
                    b = xb.shape[0]

                    mu, _, _, cache = self.forward_batch(xb)
                    x, ha1, ha2, _, _, _, _, _, _ = cache

                    is_kick = (yb[:, 2] > 0.0).astype(np.float64)
                    weights = np.ones_like(yb)
                    weights[:, 2] = 2.0
                    weights[:, 3:] = 0.25 + 2.75 * is_kick[:, None]

                    diff = (mu - yb) * weights
                    last_loss = float((diff * (mu - yb)).mean())
                    d_mu = (2.0 / (b * self.act_dim)) * diff
                    d_zmu = d_mu * _tanh_grad(mu)

                    g_Wmu = ha2.T @ d_zmu
                    g_bmu = d_zmu.sum(axis=0)
                    d_ha2 = d_zmu @ self.Wmu.T
                    d_za2 = d_ha2 * _tanh_grad(ha2)
                    g_Wa2 = ha1.T @ d_za2
                    g_ba2 = d_za2.sum(axis=0)
                    d_ha1 = d_za2 @ self.Wa2.T
                    d_za1 = d_ha1 * _tanh_grad(ha1)
                    g_Wa1 = x.T @ d_za1
                    g_ba1 = d_za1.sum(axis=0)

                    grads = {name: np.zeros_like(p) for name, p in self._params().items()}
                    grads.update({
                        "Wa1": g_Wa1, "ba1": g_ba1,
                        "Wa2": g_Wa2, "ba2": g_ba2,
                        "Wmu": g_Wmu, "bmu": g_bmu,
                    })
                    self._adam_step(grads)
        finally:
            self.lr = saved_lr
        return last_loss

    def update_critic(self, obs, returns, epochs=5, batch_size=256):
        """Calibrate critic value network before PPO policy updates."""
        obs = np.asarray(obs, dtype=np.float64)
        returns = np.asarray(returns, dtype=np.float64)
        n = obs.shape[0]
        if n == 0:
            return 0.0
        last_vloss = 0.0
        for _ in range(epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                xb = obs[idx]
                rb = returns[idx]
                b = xb.shape[0]
                _, _, val, cache = self.forward_batch(xb)
                x, _, _, _, hc1, hc2, _, _, _ = cache
                last_vloss = float(((val - rb) ** 2).mean())
                d_val = (2.0 / b) * (val - rb)[:, None]
                g_Wv = hc2.T @ d_val
                g_bv = d_val.sum(axis=0)
                d_hc2 = d_val @ self.Wv.T
                d_zc2 = d_hc2 * _tanh_grad(hc2)
                g_Wc2 = hc1.T @ d_zc2
                g_bc2 = d_zc2.sum(axis=0)
                d_hc1 = d_zc2 @ self.Wc2.T
                d_zc1 = d_hc1 * _tanh_grad(hc1)
                g_Wc1 = x.T @ d_zc1
                g_bc1 = d_zc1.sum(axis=0)

                grads = {name: np.zeros_like(p) for name, p in self._params().items()}
                grads.update({
                    "Wc1": g_Wc1, "bc1": g_bc1,
                    "Wc2": g_Wc2, "bc2": g_bc2,
                    "Wv": g_Wv, "bv": g_bv,
                })
                self._adam_step(grads)
        return last_vloss

    # ------------------------------------------------------------------ #
    # save / load
    # ------------------------------------------------------------------ #
    def save(self, path: str):
        np.savez(path, model_type=np.array("continuous_ppo"), **self._params())

    def load(self, path: str):
        data = np.load(path, allow_pickle=False)
        for name in self._params():
            getattr(self, name)[:] = data[name]
