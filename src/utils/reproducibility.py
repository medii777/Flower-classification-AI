"""Reproducibility utilities for deterministic seeding."""

import os
import random

import numpy as np


def set_global_seed(seed: int = 42, configure_tensorflow: bool = True) -> None:
    """Fix Python, NumPy, and optionally TensorFlow random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if configure_tensorflow:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            # Some CPU ops may not support strict op determinism; seed remains set.
            pass
