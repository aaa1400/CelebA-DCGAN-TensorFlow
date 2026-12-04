
# ============================================================
# 08_inspect_batchnorm.py
# Inspect Generator BatchNormalization Statistics
# ============================================================

from pathlib import Path
import importlib.util

import numpy as np
import tensorflow as tf


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = (
    PROJECT_DIR / "outputs" / "checkpoints" / "training_bn_fix"
)

LATENT_DIM = 100


# ------------------------------------------------------------
# 2. Load Model Builder
# ------------------------------------------------------------

model_script = PROJECT_DIR / "03_build_model.py"

spec = importlib.util.spec_from_file_location(
    "model_builder",
    model_script
)

model_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_builder)


# ------------------------------------------------------------
# 3. Build Generator
# ------------------------------------------------------------

generator = model_builder.build_generator()

dummy_noise = tf.zeros([1, LATENT_DIM])

_ = generator(
    dummy_noise,
    training=False
)


# ------------------------------------------------------------
# 4. Restore Checkpoint
# ------------------------------------------------------------

checkpoint_path = tf.train.latest_checkpoint(
    str(CHECKPOINT_DIR)
)

if checkpoint_path is None:
    raise FileNotFoundError(
        "Training checkpoint not found!"
    )

checkpoint = tf.train.Checkpoint(
    generator=generator
)

status = checkpoint.restore(checkpoint_path)

status.assert_existing_objects_matched()
status.expect_partial()

print("=" * 65)
print("Generator BatchNormalization Inspection")
print("=" * 65)

print(f"\nCheckpoint: {checkpoint_path}")


# ------------------------------------------------------------
# 5. Inspect BatchNormalization Layers
# ------------------------------------------------------------

bn_layers = [
    layer
    for layer in generator.layers
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    )
]

print(f"\nTotal BatchNormalization layers: {len(bn_layers)}")


for index, layer in enumerate(bn_layers, start=1):

    moving_mean = layer.moving_mean.numpy()
    moving_variance = layer.moving_variance.numpy()

    gamma = layer.gamma.numpy()
    beta = layer.beta.numpy()

    print("\n" + "-" * 65)
    print(f"Layer {index}: {layer.name}")
    print("-" * 65)

    print(
        f"Moving Mean: "
        f"mean={np.mean(moving_mean):.6f}, "
        f"std={np.std(moving_mean):.6f}, "
        f"min={np.min(moving_mean):.6f}, "
        f"max={np.max(moving_mean):.6f}"
    )

    print(
        f"Moving Variance: "
        f"mean={np.mean(moving_variance):.6f}, "
        f"std={np.std(moving_variance):.6f}, "
        f"min={np.min(moving_variance):.6f}, "
        f"max={np.max(moving_variance):.6f}"
    )

    print(
        f"Gamma: "
        f"mean={np.mean(gamma):.6f}, "
        f"std={np.std(gamma):.6f}"
    )

    print(
        f"Beta: "
        f"mean={np.mean(beta):.6f}, "
        f"std={np.std(beta):.6f}"
    )


# ------------------------------------------------------------
# 6. Final Summary
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("BATCH NORMALIZATION INSPECTION COMPLETED")
print("=" * 65)

print("No training was performed.")
print("No checkpoint was modified.")
