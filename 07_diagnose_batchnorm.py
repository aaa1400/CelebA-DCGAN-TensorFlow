# ============================================================
# 07_diagnose_batchnorm.py
# Diagnose BatchNormalization Behavior in Trained Generator
# ============================================================

from pathlib import Path
import importlib.util

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42
LATENT_DIM = 100

PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_DIR / "outputs"

CHECKPOINT_DIR = (
    OUTPUT_DIR / "checkpoints" / "training_bn_fix"
)

DIAGNOSTIC_DIR = (
    OUTPUT_DIR / "diagnostics" / "batchnorm_bn_fix"
)

DIAGNOSTIC_DIR.mkdir(
    parents=True,
    exist_ok=True
)

tf.random.set_seed(SEED)
np.random.seed(SEED)


# ------------------------------------------------------------
# 2. Load Model Builder
# ------------------------------------------------------------

print("=" * 65)
print("DCGAN - BatchNormalization Diagnostic")
print("=" * 65)

model_script = PROJECT_DIR / "03_build_model.py"

spec = importlib.util.spec_from_file_location(
    "model_builder",
    model_script
)

model_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_builder)


# ------------------------------------------------------------
# 3. Find Latest Checkpoint
# ------------------------------------------------------------

checkpoint_path = tf.train.latest_checkpoint(
    str(CHECKPOINT_DIR)
)

if checkpoint_path is None:
    raise FileNotFoundError(
        "No checkpoint found in the training directory!"
    )

print(f"\nCheckpoint found: {checkpoint_path}")


# ------------------------------------------------------------
# 4. Build Two Independent Generators
# ------------------------------------------------------------

generator_inference = model_builder.build_generator()
generator_training = model_builder.build_generator()

dummy_noise = tf.zeros([1, LATENT_DIM])

# Build both models before restoring weights.
_ = generator_inference(
    dummy_noise,
    training=False
)

_ = generator_training(
    dummy_noise,
    training=False
)


# ------------------------------------------------------------
# 5. Restore the Same Generator Weights
# ------------------------------------------------------------

checkpoint_inference = tf.train.Checkpoint(
    generator=generator_inference
)

checkpoint_training = tf.train.Checkpoint(
    generator=generator_training
)

status_1 = checkpoint_inference.restore(
    checkpoint_path
)

status_1.assert_existing_objects_matched()
status_1.expect_partial()

status_2 = checkpoint_training.restore(
    checkpoint_path
)

status_2.assert_existing_objects_matched()
status_2.expect_partial()

print("\nGenerator weights restored successfully!")


# ------------------------------------------------------------
# 6. Generate the Same Noise Batch
# ------------------------------------------------------------

fixed_noise = tf.random.normal(
    [25, LATENT_DIM],
    seed=SEED
)


# ------------------------------------------------------------
# 7. Generate Images in Inference Mode
# ------------------------------------------------------------

print("\nGenerating images with training=False...")

images_inference = generator_inference(
    fixed_noise,
    training=False
)


# ------------------------------------------------------------
# 8. Generate Images in Training Mode
# ------------------------------------------------------------

print("Generating images with training=True...")

images_training = generator_training(
    fixed_noise,
    training=True
)


# ------------------------------------------------------------
# 9. Numerical Comparison
# ------------------------------------------------------------

def print_statistics(name, images):

    images = images.numpy()

    print(f"\n{name}")
    print("-" * 45)

    print(f"Shape: {images.shape}")
    print(f"Minimum: {images.min():.6f}")
    print(f"Maximum: {images.max():.6f}")
    print(f"Mean: {images.mean():.6f}")
    print(f"Standard Deviation: {images.std():.6f}")


print_statistics(
    "Inference Mode (training=False)",
    images_inference
)

print_statistics(
    "Training Mode (training=True)",
    images_training
)


# ------------------------------------------------------------
# 10. Compare Image Differences
# ------------------------------------------------------------

difference = tf.reduce_mean(
    tf.abs(images_inference - images_training)
)

print("\nMean Absolute Difference:")
print(f"{difference.numpy():.6f}")


# ------------------------------------------------------------
# 11. Save Comparison Images
# ------------------------------------------------------------

def save_image_grid(images, filename, title):

    images = (images.numpy() + 1.0) / 2.0

    images = np.clip(
        images,
        0.0,
        1.0
    )

    fig, axes = plt.subplots(
        5,
        5,
        figsize=(10, 10)
    )

    for index, ax in enumerate(axes.flat):

        ax.imshow(images[index])
        ax.axis("off")

    fig.suptitle(
        title,
        fontsize=14
    )

    plt.tight_layout()

    output_path = DIAGNOSTIC_DIR / filename

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nImage saved: {output_path}")


save_image_grid(
    images_inference,
    "inference_mode.png",
    "Generator - training=False"
)

save_image_grid(
    images_training,
    "training_mode.png",
    "Generator - training=True"
)


# ------------------------------------------------------------
# 12. Final Summary
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("BATCH NORMALIZATION DIAGNOSTIC COMPLETED")
print("=" * 65)

print(f"Diagnostic directory: {DIAGNOSTIC_DIR}")

print("\nNo training was performed.")
print("No checkpoint was modified.")