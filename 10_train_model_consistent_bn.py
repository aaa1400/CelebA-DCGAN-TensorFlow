
# ============================================================
# 10_train_model_consistent_bn.py
# DCGAN Training - Consistent BatchNormalization Experiment
# ============================================================

from pathlib import Path
import random
import csv
import time
import importlib.util

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tqdm import tqdm


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_DIR / "dataset" / "img_align_celeba"

OUTPUT_DIR = PROJECT_DIR / "outputs"

CHECKPOINT_DIR = (
    OUTPUT_DIR / "checkpoints" / "training_combined_batch"
)

SAMPLE_DIR = (
    OUTPUT_DIR / "generated_samples" / "training_epoch_7_to_10"
)

LOG_DIR = OUTPUT_DIR / "training_logs"


for directory in [
    SAMPLE_DIR,
    CHECKPOINT_DIR,
    LOG_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


IMAGE_SIZE = 64
LATENT_DIM = 100

NUM_IMAGES = 5000
BATCH_SIZE = 25

EPOCHS = 4
STEPS_PER_EPOCH = 200

LEARNING_RATE = 0.0002
BETA_1 = 0.5

AUTOTUNE = tf.data.AUTOTUNE


random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ------------------------------------------------------------
# 2. Load Model Builder
# ------------------------------------------------------------

print("=" * 65)
print("CelebA DCGAN - Consistent BatchNormalization Experiment")
print("=" * 65)

model_script = PROJECT_DIR / "03_build_model.py"

spec = importlib.util.spec_from_file_location(
    "model_builder",
    model_script
)

model_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_builder)

generator = model_builder.build_generator()
discriminator = model_builder.build_discriminator()

print("\nGenerator and Discriminator loaded successfully!")


# ------------------------------------------------------------
# 3. Build Models
# ------------------------------------------------------------

dummy_noise = tf.zeros([1, LATENT_DIM])

dummy_images = generator(
    dummy_noise,
    training=False
)

_ = discriminator(
    dummy_images,
    training=False
)

print("Both models built successfully!")


# ------------------------------------------------------------
# 4. Dataset Preparation
# ------------------------------------------------------------

print("\nPreparing training dataset...")

image_paths = sorted(
    DATASET_DIR.glob("*.jpg")
)

if len(image_paths) < NUM_IMAGES:
    raise ValueError(
        f"Not enough images! Found: {len(image_paths)}"
    )

random_generator = random.Random(SEED)

selected_paths = random_generator.sample(
    image_paths,
    NUM_IMAGES
)

selected_paths = [
    str(path) for path in selected_paths
]

print(f"Available images: {len(image_paths):,}")
print(f"Selected images: {len(selected_paths):,}")


# ------------------------------------------------------------
# 5. Image Preprocessing
# ------------------------------------------------------------

def preprocess_image(image_path):

    image = tf.io.read_file(image_path)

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

    image = (image / 127.5) - 1.0

    return image


dataset = tf.data.Dataset.from_tensor_slices(
    selected_paths
)

dataset = dataset.shuffle(
    buffer_size=NUM_IMAGES,
    seed=SEED,
    reshuffle_each_iteration=True
)

dataset = dataset.map(
    preprocess_image,
    num_parallel_calls=AUTOTUNE
)

dataset = dataset.batch(
    BATCH_SIZE,
    drop_remainder=True
)

dataset = dataset.prefetch(
    AUTOTUNE
)


# ------------------------------------------------------------
# 6. Verify Dataset
# ------------------------------------------------------------

dataset_cardinality = int(
    tf.data.experimental.cardinality(dataset).numpy()
)

if dataset_cardinality != STEPS_PER_EPOCH:
    raise RuntimeError(
        f"Dataset contains {dataset_cardinality} batches, "
        f"but expected {STEPS_PER_EPOCH}."
    )

print(
    f"Dataset cardinality verified: "
    f"{dataset_cardinality} batches"
)

steps_per_epoch = STEPS_PER_EPOCH

print(f"Batch size: {BATCH_SIZE}")
print(f"Steps per epoch: {steps_per_epoch}")
print(f"Total training steps: {steps_per_epoch * EPOCHS}")


# ------------------------------------------------------------
# 7. Loss Functions and Optimizers
# ------------------------------------------------------------

cross_entropy = tf.keras.losses.BinaryCrossentropy(
    from_logits=False
)

generator_optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE,
    beta_1=BETA_1
)

discriminator_optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE,
    beta_1=BETA_1
)


# ------------------------------------------------------------
# 8. Training Step
# ------------------------------------------------------------

@tf.function
def train_step(real_images):

    batch_size = tf.shape(real_images)[0]

    # --------------------------------------------------------
    # Train Discriminator
    # --------------------------------------------------------

    noise = tf.random.normal(
        [batch_size, LATENT_DIM]
    )

    with tf.GradientTape() as discriminator_tape:

        fake_images = generator(
            noise,
            training=True
        )

        fake_images = tf.stop_gradient(
            fake_images
        )

        # Combine real and fake images
        combined_images = tf.concat(
            [real_images, fake_images],
            axis=0
        )

        # One Discriminator forward pass
        combined_output = discriminator(
            combined_images,
            training=True
        )

        # Separate predictions
        real_output = combined_output[:batch_size]
        fake_output = combined_output[batch_size:]

        real_labels = tf.ones_like(
            real_output
        ) * 0.9

        fake_labels = tf.zeros_like(
            fake_output
        )

        real_loss = cross_entropy(
            real_labels,
            real_output
        )

        fake_loss = cross_entropy(
            fake_labels,
            fake_output
        )

        discriminator_loss = (
            real_loss + fake_loss
        )

    discriminator_gradients = (
        discriminator_tape.gradient(
            discriminator_loss,
            discriminator.trainable_variables
        )
    )

    if any(
        gradient is None
        for gradient in discriminator_gradients
    ):
        raise RuntimeError(
            "Missing Discriminator gradient!"
        )

    discriminator_optimizer.apply_gradients(
        zip(
            discriminator_gradients,
            discriminator.trainable_variables
        )
    )

    # --------------------------------------------------------
    # Train Generator
    # --------------------------------------------------------

    noise = tf.random.normal(
        [batch_size, LATENT_DIM]
    )

    with tf.GradientTape() as generator_tape:

        generated_images = generator(
            noise,
            training=True
        )

        # Inference mode:
        # Discriminator weights and BN moving statistics
        # are not updated during Generator training.
        generated_output = discriminator(
            generated_images,
            training=False
        )

        misleading_labels = tf.ones_like(
            generated_output
        )

        generator_loss = cross_entropy(
            misleading_labels,
            generated_output
        )

    generator_gradients = generator_tape.gradient(
        generator_loss,
        generator.trainable_variables
    )

    if any(
        gradient is None
        for gradient in generator_gradients
    ):
        raise RuntimeError(
            "Missing Generator gradient!"
        )

    generator_optimizer.apply_gradients(
        zip(
            generator_gradients,
            generator.trainable_variables
        )
    )

    # --------------------------------------------------------
    # Numerical checks
    # --------------------------------------------------------

    tf.debugging.assert_all_finite(
        discriminator_loss,
        "Discriminator loss contains NaN or Inf"
    )

    tf.debugging.assert_all_finite(
        generator_loss,
        "Generator loss contains NaN or Inf"
    )

    return discriminator_loss, generator_loss

# ------------------------------------------------------------
# 9. Fixed Noise
# ------------------------------------------------------------

fixed_noise = tf.random.normal(
    [25, LATENT_DIM],
    seed=SEED
)


# ------------------------------------------------------------
# 10. Save Generated Images
# ------------------------------------------------------------

def save_generated_images(epoch):

    predictions = generator(
        fixed_noise,
        training=False
    )

    predictions = (predictions + 1.0) / 2.0

    predictions = tf.clip_by_value(
        predictions,
        0.0,
        1.0
    )

    predictions = predictions.numpy()

    fig, axes = plt.subplots(
        5,
        5,
        figsize=(10, 10)
    )

    for index, ax in enumerate(axes.flat):

        ax.imshow(predictions[index])
        ax.axis("off")

    fig.suptitle(
        f"DCGAN Generated Faces - Epoch {epoch}",
        fontsize=14
    )

    plt.tight_layout()

    output_path = (
        SAMPLE_DIR / f"epoch_{epoch:03d}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nGenerated samples saved: {output_path}")


# ------------------------------------------------------------
# 11. Checkpoint Configuration
# ------------------------------------------------------------

checkpoint = tf.train.Checkpoint(
    generator=generator,
    discriminator=discriminator,
    generator_optimizer=generator_optimizer,
    discriminator_optimizer=discriminator_optimizer
)

checkpoint_manager = tf.train.CheckpointManager(
    checkpoint,
    str(CHECKPOINT_DIR),
    max_to_keep=5
)

# --------------------------------------------------
# Restore Previous Training State
# --------------------------------------------------

latest_checkpoint = tf.train.latest_checkpoint(
    str(CHECKPOINT_DIR)
)

if latest_checkpoint is None:
    raise FileNotFoundError(
        "No previous checkpoint found!"
    )

status = checkpoint.restore(latest_checkpoint)

status.assert_existing_objects_matched()

START_EPOCH = (
    int(Path(latest_checkpoint).name.split("-")[-1]) + 1
)

print("\nPrevious training state restored!")
print(f"Restored checkpoint: {latest_checkpoint}")
print(f"Starting from Epoch: {START_EPOCH}")
print(f"Additional epochs: {EPOCHS}")

# ------------------------------------------------------------
# 12. Training Log
# ------------------------------------------------------------

log_path = (
    LOG_DIR / "training_log_epoch_7_to_10.csv"
)

total_start_time = time.time()

with open(
    log_path,
    mode="w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "epoch",
        "step",
        "discriminator_loss",
        "generator_loss",
        "elapsed_seconds"
    ])

    # --------------------------------------------------------
    # 13. Main Training Loop
    # --------------------------------------------------------

    print("\nStarting training...\n")

    for epoch in range(
        START_EPOCH,
        START_EPOCH + EPOCHS
    ):

        epoch_start_time = time.time()

        discriminator_losses = []
        generator_losses = []

        progress_bar = tqdm(
            dataset,
            total=steps_per_epoch,
            desc=f"Epoch {epoch}/{EPOCHS}"
        )

        for step, real_images in enumerate(
            progress_bar,
            start=1
        ):

            if step > STEPS_PER_EPOCH:
                break

            discriminator_loss, generator_loss = train_step(
                real_images
            )

            d_loss = float(discriminator_loss.numpy())
            g_loss = float(generator_loss.numpy())

            discriminator_losses.append(d_loss)
            generator_losses.append(g_loss)

            elapsed = time.time() - total_start_time

            writer.writerow([
                epoch,
                step,
                d_loss,
                g_loss,
                round(elapsed, 2)
            ])

            progress_bar.set_postfix({
                "D Loss": f"{d_loss:.4f}",
                "G Loss": f"{g_loss:.4f}"
            })

        if len(discriminator_losses) != STEPS_PER_EPOCH:
            raise RuntimeError(
                f"Expected {STEPS_PER_EPOCH} steps, "
                f"but completed {len(discriminator_losses)}."
            )

        epoch_time = time.time() - epoch_start_time

        avg_d_loss = float(
            np.mean(discriminator_losses)
        )

        avg_g_loss = float(
            np.mean(generator_losses)
        )

        print("\n" + "=" * 55)

        print(f"Epoch: {epoch}/{EPOCHS}")
        print(f"Average Discriminator Loss: {avg_d_loss:.6f}")
        print(f"Average Generator Loss: {avg_g_loss:.6f}")
        print(f"Epoch Time: {epoch_time:.2f} seconds")

        print("=" * 55)

        writer.writerow([
            epoch,
            "AVERAGE",
            avg_d_loss,
            avg_g_loss,
            round(epoch_time, 2)
        ])

        csv_file.flush()

        save_generated_images(epoch)

        checkpoint_path = checkpoint_manager.save(
            checkpoint_number=epoch
        )

        print(f"Checkpoint saved: {checkpoint_path}")

    csv_file.flush()


# ------------------------------------------------------------
# 14. Final Summary
# ------------------------------------------------------------

total_time = time.time() - total_start_time

print("\n" + "=" * 65)
print("CONSISTENT BATCHNORMALIZATION TRAINING COMPLETED")
print("=" * 65)

print(f"Total training time: {total_time:.2f} seconds")
print(f"Training log: {log_path}")
print(f"Generated samples: {SAMPLE_DIR}")
print(f"Checkpoints: {CHECKPOINT_DIR}")
