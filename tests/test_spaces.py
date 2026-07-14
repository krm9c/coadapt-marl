"""Spaces: sample/log_prob/entropy/feature have the right shapes and are finite."""

import jax
import jax.numpy as jnp

from coadapt.spaces import Discrete, MultiDiscrete, Box

KEY = jax.random.PRNGKey(0)
N = 5


def _check(space):
    params = jax.random.normal(KEY, (N, space.param_size))
    a = space.sample(params, KEY)
    lp = space.log_prob(params, a)
    ent = space.entropy(params)
    assert lp.shape == (N,)
    assert ent.shape == (N,)
    assert bool(jnp.all(jnp.isfinite(lp)))
    assert bool(jnp.all(jnp.isfinite(ent)))
    feat = space.feature(a)
    assert feat.shape[0] == N and feat.shape[-1] == space.feature_size


def test_discrete():
    _check(Discrete(5))


def test_multidiscrete():
    _check(MultiDiscrete((5,) * 6))


def test_box():
    _check(Box((1,), -1.0, 1.0))


def test_box_actions_in_range():
    space = Box((1,), -1.0, 1.0)
    params = jax.random.normal(KEY, (N, space.param_size)) * 5.0   # large -> test squashing
    a = space.sample(params, KEY)
    assert bool(jnp.all(a >= -1.0 - 1e-4)) and bool(jnp.all(a <= 1.0 + 1e-4))
