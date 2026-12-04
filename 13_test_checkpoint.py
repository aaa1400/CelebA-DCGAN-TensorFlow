
from pathlib import Path
import importlib.util
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "checkpoints"
    / "training_combined_batch"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "generated_samples"
    / "checkpoint_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LATENT_DIM = 100


# --------------------------------------------------
# 2. Load Generator
# --------------------------------------------------

model_script = PROJECT_DIR / "03_build_model.py"

spec = importlib.util.spec_from_file_location(
    "model_builder",
    model_script
)

model_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_builder)

generator = model_builder.build_generator()

# Build model variables
_ = generator(
    tf.zeros([1, LATENT_DIM]),
    training=False
)


# --------------------------------------------------
# 3. Restore Checkpoint
# --------------------------------------------------

checkpoint_path = tf.train.latest_checkpoint(
    str(CHECKPOINT_DIR)
)

if checkpoint_path is None:
    raise FileNotFoundError(
        "No checkpoint found!"
    )

checkpoint = tf.train.Checkpoint(
    generator=generator
)

status = checkpoint.restore(checkpoint_path)

status.assert_existing_objects_matched()
status.expect_partial()

print("Checkpoint restored successfully:")
print(checkpoint_path)


# --------------------------------------------------
# 4. Generate New Random Samples
# --------------------------------------------------

tf.random.set_seed(123)

random_noise = tf.random.normal(
    [25, LATENT_DIM]
)

generated_images = generator(
    random_noise,
    training=False
)

generated_images = (
    generated_images + 1.0
) / 2.0

generated_images = tf.clip_by_value(
    generated_images,
    0.0,
    1.0
).numpy()

# Measure diversity between generated images

small_images = tf.image.resize(
    generated_images,
    [8, 8]
).numpy()

distances = []

for i in range(len(small_images)):
    for j in range(i + 1, len(small_images)):

        distance = np.mean(
            np.abs(
                small_images[i] - small_images[j]
            )
        )

        distances.append(distance)

print("\nGenerator Diversity Test")
print("------------------------")
print(f"Mean distance: {np.mean(distances):.6f}")
print(f"Minimum distance: {np.min(distances):.6f}")
print(f"Maximum distance: {np.max(distances):.6f}")

# --------------------------------------------------
# Compare Generated Diversity with Real Images
# --------------------------------------------------

import random

random.seed(123)

real_paths = random.sample(
    list((PROJECT_DIR / "dataset" / "img_align_celeba").glob("*.jpg")),
    25
)

real_images = []

for path in real_paths:

    image = tf.io.read_file(str(path))

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.crop_to_bounding_box(
        image,
        20,
        0,
        178,
        178
    )

    image = tf.image.resize(
        image,
        [8, 8]
    )

    image = image / 255.0

    real_images.append(image.numpy())


real_images = np.array(real_images)

def calculate_mean_distance(images):

    distances = []

    for i in range(len(images)):
        for j in range(i + 1, len(images)):

            distance = np.mean(
                np.abs(images[i] - images[j])
            )

            distances.append(distance)

    return np.mean(distances)


generated_small = tf.image.resize(
    generated_images,
    [8, 8]
).numpy()

real_distance = calculate_mean_distance(
    real_images
)

generated_distance = calculate_mean_distance(
    generated_small
)

print("\nDiversity Comparison")
print("--------------------")
print(f"Real images mean distance: {real_distance:.6f}")
print(f"Generated images mean distance: {generated_distance:.6f}")
print(
    f"Diversity ratio: "
    f"{generated_distance / real_distance:.4f}"
)

# --------------------------------------------------
# 5. Display and Save Results
# --------------------------------------------------

fig, axes = plt.subplots(
    5,
    5,
    figsize=(10, 10)
)

for index, ax in enumerate(axes.flat):
    ax.imshow(generated_images[index])
    ax.axis("off")

fig.suptitle(
    "Checkpoint Test - Random Noise",
    fontsize=14
)

plt.tight_layout()

output_path = (
    OUTPUT_DIR / "random_noise_epoch001.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print("\nGenerated images saved:")
print(output_path)