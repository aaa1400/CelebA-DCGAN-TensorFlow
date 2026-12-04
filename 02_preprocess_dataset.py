
# ============================================================
# 02_preprocess_dataset.py
# CelebA Dataset Preprocessing for DCGAN
# ============================================================

from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1. Project Paths and Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "img_align_celeba"

OUTPUT_DIR = BASE_DIR / "outputs" / "preprocessing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 64
BATCH_SIZE = 25
SHUFFLE_BUFFER = 10000
RANDOM_SEED = 42


# ------------------------------------------------------------
# 2. Load and Preprocess One Image
# ------------------------------------------------------------

def preprocess_image(image_path):
    """
    Read one JPEG image, crop it to a square,
    resize it to 64x64, and normalize pixels to [-1, 1].
    """

    image = tf.io.read_file(image_path)

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    # Center crop: 218x178 -> 178x178
    image = tf.image.resize_with_crop_or_pad(
        image,
        target_height=178,
        target_width=178
    )

    # Resize: 178x178 -> 64x64
    image = tf.image.resize(
        image,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        method="bilinear"
    )

    # Convert pixel values from [0, 255] to [0, 1]
    image = tf.image.convert_image_dtype(
        image,
        dtype=tf.float32
    )

    # Normalize pixel values from [0, 255] to [-1, 1]
    image = (image / 127.5) - 1.0

    return image


# ------------------------------------------------------------
# 3. Create TensorFlow Dataset Pipeline
# ------------------------------------------------------------

def create_dataset(
    batch_size=128,
    shuffle=True,
    shuffle_buffer=SHUFFLE_BUFFER
):
    """
    Build a memory-efficient tf.data pipeline.
    Images are loaded and processed in batches.
    """

    image_paths = sorted(
        str(path)
        for path in DATASET_DIR.glob("*.jpg")
    )

    if not image_paths:
        raise FileNotFoundError(
            f"No JPG images found in: {DATASET_DIR}"
        )

    dataset = tf.data.Dataset.from_tensor_slices(
        image_paths
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=min(shuffle_buffer, len(image_paths)),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(
        batch_size,
        drop_remainder=False
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset, len(image_paths)


# ------------------------------------------------------------
# 4. Save a Preview of Preprocessed Images
# ------------------------------------------------------------

def save_sample_images(images):
    """
    Convert normalized images back to [0, 1]
    and save a 5x5 preview grid.
    """

    images = (images + 1.0) / 2.0
    images = np.clip(images, 0.0, 1.0)

    fig, axes = plt.subplots(
        5, 5,
        figsize=(10, 10)
    )

    for index, ax in enumerate(axes.flat):
        ax.imshow(images[index])
        ax.axis("off")

    plt.suptitle(
        "CelebA - Preprocessed Images (64x64)",
        fontsize=16
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / "preprocessed_samples.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    return output_path


# ------------------------------------------------------------
# 5. Main Execution
# ------------------------------------------------------------

def main():

    print("=" * 60)
    print("CelebA Dataset Preprocessing")
    print("=" * 60)

    print("\nCreating TensorFlow Dataset Pipeline...")

    dataset, total_images = create_dataset(
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    print(f"Total images: {total_images:,}")

    print("\nLoading the first batch...")

    first_batch = next(iter(dataset))

    print("\nBatch Information:")
    print("-" * 40)
    print(f"Batch shape: {first_batch.shape}")
    print(f"Data type: {first_batch.dtype}")
    print(f"Minimum pixel value: {tf.reduce_min(first_batch).numpy():.4f}")
    print(f"Maximum pixel value: {tf.reduce_max(first_batch).numpy():.4f}")

    # Verify preprocessing results
    assert first_batch.shape == (
        BATCH_SIZE,
        IMAGE_SIZE,
        IMAGE_SIZE,
        3
    )

    assert tf.reduce_min(first_batch).numpy() >= -1.0
    assert tf.reduce_max(first_batch).numpy() <= 1.0

    print("\nPreprocessing validation passed!")

    # Save visual preview
    preview_path = save_sample_images(
        first_batch.numpy()
    )

    print(f"\nSample preview saved to:\n{preview_path}")

    # Save preprocessing report
    report_path = OUTPUT_DIR / "preprocessing_summary.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("CelebA Preprocessing Summary\n")
        file.write("=" * 40 + "\n\n")
        file.write(f"Total images: {total_images}\n")
        file.write(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}\n")
        file.write("Channels: 3 (RGB)\n")
        file.write("Center crop: 178x178\n")
        file.write("Resize method: Bilinear\n")
        file.write("Normalization range: [-1, 1]\n")
        file.write(f"Batch size: {BATCH_SIZE}\n")
        file.write(f"First batch shape: {first_batch.shape}\n")
        file.write("Validation: PASSED\n")

    print(f"Preprocessing report saved to:\n{report_path}")

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()