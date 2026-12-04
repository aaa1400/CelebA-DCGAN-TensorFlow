# ============================================================
# 14_evaluate_diversity.py
# Evaluate Generator Diversity - Checkpoint 11
# ============================================================

from pathlib import Path
import random
import importlib.util

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42
LATENT_DIM = 100
IMAGE_SIZE = 64
NUM_SAMPLES = 25

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_DIR / "dataset" / "img_align_celeba"

CHECKPOINT_DIR = (
    PROJECT_DIR / "outputs" / "checkpoints" / "training_combined_batch"
)

OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "diagnostics" / "diversity_epoch11"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_PATH = str(CHECKPOINT_DIR / "ckpt-11")

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ------------------------------------------------------------
# 2. Load Generator Architecture
# ------------------------------------------------------------

print("=" * 65)
print("DCGAN - Diversity Evaluation")
print("=" * 65)

model_script = PROJECT_DIR / "03_build_model.py"

spec = importlib.util.spec_from_file_location(
    "model_builder",
    model_script
)

model_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_builder)

generator = model_builder.build_generator()

# Build generator before restoring checkpoint.
dummy_noise = tf.zeros([1, LATENT_DIM])

_ = generator(
    dummy_noise,
    training=False
)

print("\nGenerator built successfully!")


# ------------------------------------------------------------
# 3. Restore Checkpoint 11
# ------------------------------------------------------------

checkpoint_index = Path(CHECKPOINT_PATH + ".index")

if not checkpoint_index.exists():
    raise FileNotFoundError(
        f"Checkpoint 11 not found: {CHECKPOINT_PATH}"
    )

checkpoint = tf.train.Checkpoint(
    generator=generator
)

status = checkpoint.restore(CHECKPOINT_PATH)

status.assert_existing_objects_matched()
status.expect_partial()

print("\nGenerator weights restored successfully!")
print(f"Checkpoint: {CHECKPOINT_PATH}")


# ------------------------------------------------------------
# 4. Generate 25 Fake Images
# ------------------------------------------------------------

print("\nGenerating fake images...")

fixed_noise = tf.random.normal(
    [NUM_SAMPLES, LATENT_DIM],
    seed=SEED
)

generated_images = generator(
    fixed_noise,
    training=False
)

# Convert values from [-1, 1] to [0, 1].
generated_images = (
    generated_images + 1.0
) / 2.0

generated_images = tf.clip_by_value(
    generated_images,
    0.0,
    1.0
)

generated_images = generated_images.numpy()

print(f"Generated images shape: {generated_images.shape}")


# ------------------------------------------------------------
# 5. Save Generated Image Grid
# ------------------------------------------------------------

fig, axes = plt.subplots(
    5,
    5,
    figsize=(10, 10)
)

for index, ax in enumerate(axes.flat):

    ax.imshow(generated_images[index])
    ax.axis("off")

fig.suptitle(
    "DCGAN Generated Faces - Checkpoint 11",
    fontsize=14
)

plt.tight_layout()

generated_grid_path = OUTPUT_DIR / "generated_epoch11.png"

plt.savefig(
    generated_grid_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print(f"\nGenerated image grid saved: {generated_grid_path}")


# ------------------------------------------------------------
# 6. Load 25 Real CelebA Images
# ------------------------------------------------------------

print("\nLoading real CelebA images...")

image_paths = sorted(
    DATASET_DIR.glob("*.jpg")
)

if len(image_paths) < NUM_SAMPLES:
    raise ValueError(
        "Not enough real images found in the dataset!"
    )

random_generator = random.Random(SEED)

selected_paths = random_generator.sample(
    image_paths,
    NUM_SAMPLES
)


def preprocess_real_image(image_path):

    image = tf.io.read_file(
        str(image_path)
    )

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.crop_to_bounding_box(
        image,
        offset_height=20,
        offset_width=0,
        target_height=178,
        target_width=178
    )

    image = tf.image.resize(
        image,
        [IMAGE_SIZE, IMAGE_SIZE]
    )

    image = tf.cast(
        image,
        tf.float32
    )

    image = image / 255.0

    return image


real_images = []

for image_path in selected_paths:

    image = preprocess_real_image(
        image_path
    )

    real_images.append(
        image.numpy()
    )

real_images = np.array(
    real_images,
    dtype=np.float32
)

print(f"Real images shape: {real_images.shape}")

# Save real CelebA image grid

fig, axes = plt.subplots(
    5,
    5,
    figsize=(10, 10)
)

for index, ax in enumerate(axes.flat):

    ax.imshow(real_images[index])
    ax.axis("off")

fig.suptitle(
    "Real CelebA Faces - Comparison",
    fontsize=14
)

plt.tight_layout()

real_grid_path = OUTPUT_DIR / "real_celeba_comparison.png"

plt.savefig(
    real_grid_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Real image grid saved: {real_grid_path}")

# ------------------------------------------------------------
# 7. Resize Images to 8x8
# ------------------------------------------------------------

generated_small = tf.image.resize(
    generated_images,
    [8, 8]
).numpy()

real_small = tf.image.resize(
    real_images,
    [8, 8]
).numpy()


# ------------------------------------------------------------
# 8. Calculate Mean Pairwise Pixel Distance
# ------------------------------------------------------------

def calculate_pairwise_diversity(images):

    distances = []

    for i in range(len(images)):

        for j in range(i + 1, len(images)):

            distance = np.mean(
                np.abs(
                    images[i] - images[j]
                )
            )

            distances.append(distance)

    distances = np.array(distances)

    return {
        "mean": float(np.mean(distances)),
        "minimum": float(np.min(distances)),
        "maximum": float(np.max(distances))
    }


generated_stats = calculate_pairwise_diversity(
    generated_small
)

real_stats = calculate_pairwise_diversity(
    real_small
)


# ------------------------------------------------------------
# 9. Print Results
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DIVERSITY EVALUATION RESULTS")
print("=" * 65)

print("\nGenerated Images:")
print(f"Mean Pairwise Distance: {generated_stats['mean']:.6f}")
print(f"Minimum Distance:       {generated_stats['minimum']:.6f}")
print(f"Maximum Distance:       {generated_stats['maximum']:.6f}")

print("\nReal CelebA Images:")
print(f"Mean Pairwise Distance: {real_stats['mean']:.6f}")
print(f"Minimum Distance:       {real_stats['minimum']:.6f}")
print(f"Maximum Distance:       {real_stats['maximum']:.6f}")

if real_stats["mean"] > 0:

    diversity_ratio = (
        generated_stats["mean"] /
        real_stats["mean"]
    )

    print("\nDiversity Ratio:")
    print(f"{diversity_ratio:.4f}")
    print(f"{diversity_ratio * 100:.2f}%")

print("\n" + "=" * 65)
print("DIVERSITY EVALUATION COMPLETED")
print("=" * 65)

print("\nNo training was performed.")
print("No checkpoint was modified.")