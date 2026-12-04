
# ============================================================
# 05_train_model.py
# Pilot Training of DCGAN on CelebA Dataset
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

SAMPLE_DIR = OUTPUT_DIR / "generated_samples" / "pilot"

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints" / "pilot"

LOG_DIR = OUTPUT_DIR / "training_logs"

for directory in [SAMPLE_DIR, CHECKPOINT_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


IMAGE_SIZE = 64
CHANNELS = 3
LATENT_DIM = 100

BATCH_SIZE = 25
PILOT_IMAGE_COUNT = 500
EPOCHS = 1

LEARNING_RATE = 0.0002
BETA_1 = 0.5

AUTOTUNE = tf.data.AUTOTUNE


# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ------------------------------------------------------------
# 2. Load Model Builder
# ------------------------------------------------------------

print("=" * 65)
print("CelebA DCGAN - Pilot Training")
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
# 3. Dataset Preparation
# ------------------------------------------------------------

print("\nPreparing dataset...")

image_paths = sorted(DATASET_DIR.glob("*.jpg"))

if len(image_paths) < PILOT_IMAGE_COUNT:
    raise ValueError(
        f"Not enough images! Found: {len(image_paths)}"
    )

random_generator = random.Random(SEED)

selected_paths = random_generator.sample(
    image_paths,
    PILOT_IMAGE_COUNT
)

selected_paths = [str(path) for path in selected_paths]

print(f"Total available images: {len(image_paths):,}")
print(f"Selected pilot images: {len(selected_paths):,}")


# ------------------------------------------------------------
# 4. Image Preprocessing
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

    image = tf.cast(image, tf.float32)

    image = (image / 127.5) - 1.0

    return image


dataset = tf.data.Dataset.from_tensor_slices(
    selected_paths
)

dataset = dataset.shuffle(
    buffer_size=PILOT_IMAGE_COUNT,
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

dataset = dataset.prefetch(AUTOTUNE)

steps_per_epoch = PILOT_IMAGE_COUNT // BATCH_SIZE

print(f"Batch size: {BATCH_SIZE}")
print(f"Steps per epoch: {steps_per_epoch}")


# ------------------------------------------------------------
# 5. Loss Functions and Optimizers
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
# 6. Training Step
# ------------------------------------------------------------

@tf.function
def train_step(real_images):

    batch_size = tf.shape(real_images)[0]

    noise = tf.random.normal(
        [batch_size, LATENT_DIM]
    )

    # --------------------------------------------------------
    # Train Discriminator
    # --------------------------------------------------------

    with tf.GradientTape() as discriminator_tape:

        fake_images = generator(
            noise,
            training=False
        )

        fake_images = tf.stop_gradient(fake_images)

        real_output = discriminator(
            real_images,
            training=True
        )

        fake_output = discriminator(
            fake_images,
            training=True
        )

        real_labels = tf.ones_like(real_output) * 0.9

        fake_labels = tf.zeros_like(fake_output)

        real_loss = cross_entropy(
            real_labels,
            real_output
        )

        fake_loss = cross_entropy(
            fake_labels,
            fake_output
        )

        discriminator_loss = real_loss + fake_loss

    discriminator_gradients = discriminator_tape.gradient(
        discriminator_loss,
        discriminator.trainable_variables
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

    misleading_labels = tf.ones(
        [batch_size, 1]
    )

    with tf.GradientTape() as generator_tape:

        generated_images = generator(
            noise,
            training=True
        )

        generated_output = discriminator(
            generated_images,
            training=False
        )

        generator_loss = cross_entropy(
            misleading_labels,
            generated_output
        )

    generator_gradients = generator_tape.gradient(
        generator_loss,
        generator.trainable_variables
    )

    generator_optimizer.apply_gradients(
        zip(
            generator_gradients,
            generator.trainable_variables
        )
    )

    return discriminator_loss, generator_loss


# ------------------------------------------------------------
# 7. Fixed Noise for Generated Samples
# ------------------------------------------------------------

fixed_noise = tf.random.normal(
    [25, LATENT_DIM],
    seed=SEED
)


# ------------------------------------------------------------
# 8. Save Generated Images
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

    output_path = SAMPLE_DIR / f"epoch_{epoch:03d}.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nGenerated samples saved: {output_path}")


# ------------------------------------------------------------
# 9. Checkpoint Configuration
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
    max_to_keep=3
)


# ------------------------------------------------------------
# 10. Training Log
# ------------------------------------------------------------

log_path = LOG_DIR / "pilot_training_log.csv"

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
    # 11. Training Loop
    # --------------------------------------------------------

    print("\nStarting pilot training...\n")

    total_start_time = time.time()

    for epoch in range(1, EPOCHS + 1):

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

        epoch_time = time.time() - epoch_start_time

        avg_d_loss = np.mean(discriminator_losses)
        avg_g_loss = np.mean(generator_losses)

        print("\n" + "-" * 55)

        print(f"Epoch: {epoch}/{EPOCHS}")

        print(f"Average Discriminator Loss: {avg_d_loss:.6f}")

        print(f"Average Generator Loss: {avg_g_loss:.6f}")

        print(f"Epoch Time: {epoch_time:.2f} seconds")

        print("-" * 55)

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


# ------------------------------------------------------------
# 12. Final Summary
# ------------------------------------------------------------

total_time = time.time() - total_start_time

print("\n" + "=" * 65)
print("PILOT TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)

print(f"Total training time: {total_time:.2f} seconds")

print(f"Training log: {log_path}")

print(f"Generated samples: {SAMPLE_DIR}")

print(f"Checkpoints: {CHECKPOINT_DIR}")

print("\nNext step: Evaluate the pilot training results.")