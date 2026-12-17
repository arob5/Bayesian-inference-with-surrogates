import jax.random as jr

from uncprop.utils.types import PRNGKey


def _numpy_rng_seed_from_jax_key(key: PRNGKey) -> int:
    return int(jr.randint(key, (), 0, 2**31 - 1))