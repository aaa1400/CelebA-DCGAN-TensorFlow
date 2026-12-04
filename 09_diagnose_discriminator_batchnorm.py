
# ============================================================
# 09_diagnose_discriminator_batchnorm.py
# Diagnose Discriminator BatchNormalization Behavior
# ============================================================

from pathlib import Path
import importlib.util

import numpy as np
import tensorflow as tf


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_DIR / "outputs"

CHECKPOINT_DIR = (
    OUTPUT_DIR / "checkpoints" / "training_200steps"
)

LATENT_DIM = 100
BATCH_SIZE = 25


tf.random.set_seed(SEED)
np.random.seed(SEED)


print("=" * 65)
print("DCGAN - Discriminator BatchNormalization Diagnostic")
print("=" * 65)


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
# 3. Build Models
# ------------------------------------------------------------

generator = model_builder.build_generator()
discriminator = model_builder.build_discriminator()

dummy_noise = tf.zeros([1, LATENT_DIM])

dummy_images = generator(
    dummy_noise,
    training=False
)

_ = discriminator(
    dummy_images,
    training=False
)

print("\nModels built successfully!")


# ------------------------------------------------------------
# 4. Restore Checkpoint
# ------------------------------------------------------------

checkpoint_path = tf.train.latest_checkpoint(
    str(CHECKPOINT_DIR)
)

if checkpoint_path is None:
    raise FileNotFoundError(
        f"No checkpoint found in: {CHECKPOINT_DIR}"
    )

print(f"\nCheckpoint found: {checkpoint_path}")

checkpoint = tf.train.Checkpoint(
    generator=generator,
    discriminator=discriminator
)

status = checkpoint.restore(checkpoint_path)

status.assert_existing_objects_matched()
status.expect_partial()

print("Model weights restored successfully!")


# ------------------------------------------------------------
# 5. Generate One Fixed Batch
# ------------------------------------------------------------

noise = tf.random.normal(
    [BATCH_SIZE, LATENT_DIM],
    seed=SEED
)

fake_images = generator(
    noise,
    training=True
)

print("\nFake images generated successfully!")

print(
    "Fake images shape:",
    fake_images.shape
)

print(
    "Fake images range:",
    float(tf.reduce_min(fake_images)),
    "to",
    float(tf.reduce_max(fake_images))
)


# ------------------------------------------------------------
# 6. Save Original Discriminator BN Statistics
# ------------------------------------------------------------

bn_layers = [
    layer
    for layer in discriminator.layers
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    )
]

print(
    f"\nDiscriminator BatchNormalization layers: "
    f"{len(bn_layers)}"
)

original_statistics = []

for layer in bn_layers:

    original_statistics.append(
        (
            layer.moving_mean.numpy().copy(),
            layer.moving_variance.numpy().copy()
        )
    )


# ------------------------------------------------------------
# 7. Evaluate Discriminator - Training Mode
# ------------------------------------------------------------

print("\nEvaluating Discriminator with training=True...")

output_training = discriminator(
    fake_images,
    training=True
)

output_training = tf.identity(output_training)

# Restore moving statistics so the second evaluation
# uses the exact original checkpoint statistics.

for layer, statistics in zip(
    bn_layers,
    original_statistics
):

    moving_mean, moving_variance = statistics

    layer.moving_mean.assign(moving_mean)
    layer.moving_variance.assign(moving_variance)


# ------------------------------------------------------------
# 8. Evaluate Discriminator - Inference Mode
# ------------------------------------------------------------

print("Evaluating Discriminator with training=False...")

output_inference = discriminator(
    fake_images,
    training=False
)


# ------------------------------------------------------------
# 9. Calculate Generator Loss in Both Modes
# ------------------------------------------------------------

cross_entropy = tf.keras.losses.BinaryCrossentropy(
    from_logits=False
)

misleading_labels = tf.ones(
    [BATCH_SIZE, 1]
)

loss_training = cross_entropy(
    misleading_labels,
    output_training
)

loss_inference = cross_entropy(
    misleading_labels,
    output_inference
)


# ------------------------------------------------------------
# 10. Display Statistics
# ------------------------------------------------------------

def print_statistics(name, values):

    values = values.numpy().flatten()

    print(f"\n{name}")
    print("-" * 50)

    print(f"Minimum: {np.min(values):.6f}")
    print(f"Maximum: {np.max(values):.6f}")
    print(f"Mean: {np.mean(values):.6f}")
    print(f"Standard Deviation: {np.std(values):.6f}")

    print(
        f"Predictions > 0.5: "
        f"{np.mean(values > 0.5) * 100:.2f}%"
    )


print_statistics(
    "Discriminator Output - training=True",
    output_training
)

print_statistics(
    "Discriminator Output - training=False",
    output_inference
)


# ------------------------------------------------------------
# 11. Compare Generator Loss
# ------------------------------------------------------------

print("\nGenerator Loss Comparison")
print("-" * 50)

print(
    f"Loss with training=True: "
    f"{float(loss_training):.6f}"
)

print(
    f"Loss with training=False: "
    f"{float(loss_inference):.6f}"
)

print(
    f"Absolute Loss Difference: "
    f"{abs(float(loss_training) - float(loss_inference)):.6f}"
)


# ------------------------------------------------------------
# 12. Final Message
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DISCRIMINATOR BATCHNORMALIZATION DIAGNOSTIC COMPLETED")
print("=" * 65)

print("No training was performed.")
print("Checkpoint files were not modified.")