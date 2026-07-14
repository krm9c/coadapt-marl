"""Action spaces and their probability distributions.

Each space knows three things so that a solver never has to special-case the action type:

    param_size          how many numbers a policy must output per agent (the head width)
    sample(params,key)  draw an action from the distribution described by `params`
    log_prob(params,a)  log-probability of action `a`
    entropy(params)     entropy of the distribution (used to encourage exploration)

`params` is always a *flat* float vector (the raw output of a per-agent MLP head). Each
space reshapes it internally, so the policy network is just `Linear(hidden -> param_size)`
regardless of the action type. All methods work with arbitrary leading batch dimensions
(e.g. [N, param_size] for N agents, or [S, T, N, param_size] for a batched rollout).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp


# --------------------------------------------------------------------------- Discrete
@dataclass(frozen=True)
class Discrete:
    """One categorical choice in {0, ..., n-1}. params = logits of length n."""
    n: int

    @property
    def param_size(self) -> int:
        return self.n

    def sample(self, params, key):
        # params: [..., n] logits -> action: [...] int
        return jax.random.categorical(key, params, axis=-1)

    def mode(self, params):
        # greedy action = argmax logits (used for deterministic evaluation)
        return jnp.argmax(params, axis=-1)

    def log_prob(self, params, action):
        # log softmax then pick the taken action's entry
        logp = jax.nn.log_softmax(params, axis=-1)              # [..., n]
        return jnp.take_along_axis(logp, action[..., None], axis=-1)[..., 0]

    def entropy(self, params):
        p = jax.nn.softmax(params, axis=-1)                    # [..., n]
        logp = jax.nn.log_softmax(params, axis=-1)
        return -jnp.sum(p * logp, axis=-1)                     # [...]

    # feature() = a normalized encoding of a *realized* action, in [0,1]. This is the
    # "state" an agent broadcasts to neighbours (what a relay policy copies).
    @property
    def feature_size(self) -> int:
        return 1

    def feature(self, action):
        return (action / max(self.n - 1, 1)).astype(jnp.float32)[..., None]   # [..., 1]


# ---------------------------------------------------------------------- MultiDiscrete
@dataclass(frozen=True)
class MultiDiscrete:
    """F independent categorical choices, each in {0, ..., K-1}.

    We only need the *rectangular* case (every factor has the same number of options K),
    which keeps the parameters a single [..., F, K] array — required for JAX. `nvec` is
    kept for readability/introspection but must be uniform.
    """
    nvec: tuple                       # e.g. (K, K, K, K, K, K) for F=6 factors of K options

    def __post_init__(self):
        assert len(set(self.nvec)) == 1, "MultiDiscrete here assumes a uniform K per factor"

    @property
    def F(self) -> int:               # number of factors (e.g. checklist length)
        return len(self.nvec)

    @property
    def K(self) -> int:               # options per factor
        return self.nvec[0]

    @property
    def param_size(self) -> int:
        return self.F * self.K        # flat head width; reshaped to [F, K] internally

    def _logits(self, params):
        # flat [..., F*K] -> [..., F, K]
        return params.reshape(params.shape[:-1] + (self.F, self.K))

    def sample(self, params, key):
        logits = self._logits(params)                          # [..., F, K]
        return jax.random.categorical(key, logits, axis=-1)    # [..., F] int

    def mode(self, params):
        # greedy: argmax per factor -> [..., F]
        return jnp.argmax(self._logits(params), axis=-1)

    def log_prob(self, params, action):
        logits = self._logits(params)                          # [..., F, K]
        logp = jax.nn.log_softmax(logits, axis=-1)             # [..., F, K]
        picked = jnp.take_along_axis(logp, action[..., None], axis=-1)[..., 0]  # [..., F]
        return jnp.sum(picked, axis=-1)                        # factors independent -> sum

    def entropy(self, params):
        logits = self._logits(params)
        p = jax.nn.softmax(logits, axis=-1)
        logp = jax.nn.log_softmax(logits, axis=-1)
        return jnp.sum(-jnp.sum(p * logp, axis=-1), axis=-1)   # sum over the F factors

    # feature() = the F normalized slot values in [0,1] (the checklist an agent shows others)
    @property
    def feature_size(self) -> int:
        return self.F

    def feature(self, action):
        return (action / max(self.K - 1, 1)).astype(jnp.float32)   # [..., F]


# --------------------------------------------------------------------------------- Box
@dataclass(frozen=True)
class Box:
    """Continuous action, diagonal Gaussian. params = [mean(D), log_std(D)] flattened.

    Actions are squashed into [low, high] with a tanh so the policy cannot run off to
    infinity; log_prob includes the tanh change-of-variables correction.
    """
    shape: tuple
    low: float
    high: float

    @property
    def _D(self) -> int:              # number of continuous dims per agent
        out = 1
        for s in self.shape:
            out *= s
        return out

    @property
    def param_size(self) -> int:
        return 2 * self._D            # mean and log_std

    def _mean_std(self, params):
        mean, log_std = jnp.split(params, 2, axis=-1)          # each [..., D]
        log_std = jnp.clip(log_std, -5.0, 2.0)                 # keep std in a sane range
        return mean, jnp.exp(log_std)

    def _squash(self, raw):
        # map raw real number -> (low, high) via tanh
        mid = 0.5 * (self.high + self.low)
        half = 0.5 * (self.high - self.low)
        return mid + half * jnp.tanh(raw)

    def sample(self, params, key):
        mean, std = self._mean_std(params)
        raw = mean + std * jax.random.normal(key, mean.shape)  # [..., D]
        return self._squash(raw)                               # [..., D] in [low, high]

    def mode(self, params):
        # greedy: squashed mean (no exploration noise)
        mean, _ = self._mean_std(params)
        return self._squash(mean)

    def log_prob(self, params, action):
        mean, std = self._mean_std(params)
        half = 0.5 * (self.high - self.low)
        mid = 0.5 * (self.high + self.low)
        # invert the squash to recover the pre-tanh value
        y = jnp.clip((action - mid) / half, -0.999999, 0.999999)
        raw = jnp.arctanh(y)
        # Gaussian log-density on the raw value
        var = std ** 2
        gauss = -0.5 * (((raw - mean) ** 2) / var + jnp.log(2 * jnp.pi * var))
        # tanh change of variables: d(action)/d(raw) = half * (1 - tanh(raw)^2)
        correction = jnp.log(half * (1 - jnp.tanh(raw) ** 2) + 1e-6)
        return jnp.sum(gauss - correction, axis=-1)            # [...]

    def entropy(self, params):
        _, std = self._mean_std(params)
        # entropy of the underlying Gaussian (ignores the tanh; fine as an exploration term)
        return jnp.sum(0.5 * jnp.log(2 * jnp.pi * jnp.e * std ** 2), axis=-1)

    # feature() = the continuous action itself, rescaled to [0,1] (the position an agent shows)
    @property
    def feature_size(self) -> int:
        return self._D

    def feature(self, action):
        half = 0.5 * (self.high - self.low)
        return ((action - self.low) / (2 * half + 1e-9)).astype(jnp.float32)   # [..., D]
