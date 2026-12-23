"""Reinforcement-learning agent for the football match.

A small fully-connected actor-critic network implemented purely with
numpy (no torch / gym required). The actor outputs a probability
distribution over the discrete match actions; the critic estimates the
state value. Training uses REINFORCE with a baseline (Monte Carlo
policy gradient) plus an entropy bonus for exploration.

Actions (see match_sim.ACTION_*):
    0 shoot, 1 pass forward, 2 pass midfield, 3 pass back,
    4 dribble, 5 hold
"""

import numpy as np


def _relu(x):
    return np.maximum(0.0, x)


def _d_relu(x):
    return (x > 0).astype(np.float64)


class ActorCritic:
    def __init__(self, obs_dim, n_actions, lr=1e-3, gamma=0.99,
                 entropy_coef=0.01, seed=0):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        rng = np.random.default_rng(seed)

        # Shared trunk (He init)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / obs_dim), (obs_dim, 64))
        self.b1 = np.zeros(64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / 64), (64, 64))
        self.b2 = np.zeros(64)
        # Actor head: logits over actions
        self.Wa = rng.normal(0.0, np.sqrt(2.0 / 64), (64, n_actions))
        self.ba = np.zeros(n_actions)
        # Critic head: state value
        self.Wc = rng.normal(0.0, np.sqrt(2.0 / 64), (64, 1))
        self.bc = np.zeros(1)

        # Episode storage (cleared after each learn())
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.entropies = []

    # ------------------------------------------------------------------ #
    # forward pass
    # ------------------------------------------------------------------ #
    def forward(self, obs):
        obs = np.asarray(obs, dtype=np.float64)
        z1 = obs @ self.W1 + self.b1
        h1 = _relu(z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = _relu(z2)
        logits = h2 @ self.Wa + self.ba
        logits = logits - logits.max()  # numerical stability
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum()
        value = float((h2 @ self.Wc + self.bc)[0])
        return probs, value, h1, h2, z1, z2, logits

    # ------------------------------------------------------------------ #
    # act
    # ------------------------------------------------------------------ #
    def act(self, obs):
        probs, value, h1, h2, z1, z2, logits = self.forward(obs)
        action = int(np.random.choice(self.n_actions, p=probs))
        self.states.append(obs.copy())
        self.actions.append(action)
        self.values.append(value)
        self.log_probs.append(float(np.log(probs[action] + 1e-12)))
        self.entropies.append(float(-(probs * np.log(probs + 1e-12)).sum()))
        return action

    def clear_episode(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.entropies.clear()

    # ------------------------------------------------------------------ #
    # learn (Monte Carlo REINFORCE + baseline)
    # ------------------------------------------------------------------ #
    def learn(self, next_value=0.0):
        n = len(self.rewards)
        if n == 0:
            self.clear_episode()
            return 0.0

        rewards = np.asarray(self.rewards, dtype=np.float64)

        # Discounted returns
        returns = np.zeros(n, dtype=np.float64)
        running = float(next_value)
        for t in range(n - 1, -1, -1):
            running = rewards[t] + self.gamma * running
            returns[t] = running

        values = np.asarray(self.values, dtype=np.float64)
        advantages = returns - values
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Accumulate gradients over the episode
        grads = {name: np.zeros_like(param)
                 for name, param in self._params().items()}

        for t in range(n):
            obs = self.states[t]
            action = self.actions[t]
            adv = float(advantages[t])
            ret = float(returns[t])

            probs, value, h1, h2, z1, z2, logits = self.forward(obs)

            # --- Critic: MSE loss; d/dvalue = 2 * (value - ret) ---
            d_value = 2.0 * (value - ret)

            # --- Actor: d log pi(a|s) / d logits = (onehot - probs) ---
            d_logits = np.zeros(self.n_actions, dtype=np.float64)
            d_logits[action] = 1.0
            d_logits = (d_logits - probs) * adv

            # --- Entropy bonus gradient wrt logits ---
            if self.entropy_coef > 0.0:
                logp = np.log(probs + 1e-12)
                # d/dlogits of -sum(p * log p) = -(logp + 1) + p * sum(p * (logp + 1))
                sum_p_logp_plus_1 = float((probs * (logp + 1.0)).sum())
                d_entropy = -(logp + 1.0) + probs * sum_p_logp_plus_1
                d_logits = d_logits + self.entropy_coef * d_entropy

            # Backprop actor + critic into shared trunk via h2
            d_h2 = d_logits @ self.Wa.T + d_value * self.Wc[:, 0]
            d_z2 = d_h2 * _d_relu(z2)
            d_W2 = np.outer(h1, d_z2)
            d_b2 = d_z2
            d_h1 = d_z2 @ self.W2.T
            d_z1 = d_h1 * _d_relu(z1)
            d_W1 = np.outer(obs, d_z1)
            d_b1 = d_z1

            d_Wa = np.outer(h2, d_logits)
            d_ba = d_logits
            d_Wc = np.outer(h2, np.array([d_value]))
            d_bc = np.array([d_value])

            grads["W1"] += d_W1
            grads["b1"] += d_b1
            grads["W2"] += d_W2
            grads["b2"] += d_b2
            grads["Wa"] += d_Wa
            grads["ba"] += d_ba
            grads["Wc"] += d_Wc
            grads["bc"] += d_bc

        # Apply mean gradient (SGD)
        for name, g in grads.items():
            param = getattr(self, name)
            setattr(self, name, param - self.lr * (g / n))

        episode_return = float(returns[0]) if n else 0.0
        self.clear_episode()
        return episode_return

    # ------------------------------------------------------------------ #
    # params / save / load
    # ------------------------------------------------------------------ #
    def _params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                "Wa": self.Wa, "ba": self.ba, "Wc": self.Wc, "bc": self.bc}

    def save(self, path):
        np.savez(path, **self._params())

    def load(self, path):
        data = np.load(path)
        for name in self._params():
            setattr(self, name, data[name])
