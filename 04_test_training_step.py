
# ============================================================
# 04_test_training_step.py
# DCGAN Training Step Test
# CelebA Dataset - TensorFlow / Keras
# ============================================================

from pathlib import Path
import importlib.util

import tensorflow as tf


# ------------------------------------------------------------
# 1. Project Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "img_align_celeba"

LATENT_DIM = 100
IMAGE_SIZE = 64
IMAGE_CHANNELS = 3

BATCH_SIZE = 25

LEARNING_RATE = 0.0002
BETA_1 = 0.5

SEED = 42

tf.random.set_seed(SEED)


# ------------------------------------------------------------
# 2. Load Generator and Discriminator
# ------------------------------------------------------------

def load_model_builders():

    """
    Load the model-building functions
    from 03_build_model.py.
    """

    model_file = BASE_DIR / "03_build_model.py"

    spec = importlib.util.spec_from_file_location(
        "dcgan_architecture",
        model_file
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Could not load 03_build_model.py"
        )

    architecture = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(architecture)

    return (
        architecture.build_generator,
        architecture.build_discriminator
    )


# ------------------------------------------------------------
# 3. Create Dataset
# ------------------------------------------------------------

def preprocess_image(image_path):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize_with_crop_or_pad(
        image,
        target_height=178,
        target_width=178
    )

    image = tf.image.resize(
        image,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        method="bilinear"
    )

    image = (image / 127.5) - 1.0

    return image


def create_test_dataset():

    image_paths = sorted(
        str(path)
        for path in DATASET_DIR.glob("*.jpg")
    )

    if len(image_paths) < BATCH_SIZE:
        raise ValueError(
            "Not enough images available for testing."
        )

    dataset = tf.data.Dataset.from_tensor_slices(
        image_paths
    )

    dataset = dataset.shuffle(
        buffer_size=min(10000, len(image_paths)),
        seed=SEED
    )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=True
    )

    dataset = dataset.prefetch(1)

    return dataset


# ------------------------------------------------------------
# 4. Define Loss Function
# ------------------------------------------------------------

cross_entropy = tf.keras.losses.BinaryCrossentropy(
    from_logits=False
)


def discriminator_loss(real_output, fake_output):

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

    total_loss = real_loss + fake_loss

    return total_loss


def generator_loss(fake_output):

    misleading_labels = tf.ones_like(fake_output)

    return cross_entropy(
        misleading_labels,
        fake_output
    )


# ------------------------------------------------------------
# 5. Training Step
# ------------------------------------------------------------

def train_step(
    real_images,
    generator,
    discriminator,
    generator_optimizer,
    discriminator_optimizer
):

    current_batch_size = tf.shape(real_images)[0]

    # Generate random noise
    noise = tf.random.normal(
        shape=(current_batch_size, LATENT_DIM)
    )

    # Generate fake images
    generated_images = generator(
        noise,
        training=True
    )

    # --------------------------------------------------------
    # Train Discriminator
    # --------------------------------------------------------

    with tf.GradientTape() as discriminator_tape:

        real_output = discriminator(
            real_images,
            training=True
        )

        fake_output = discriminator(
            tf.stop_gradient(generated_images),
            training=True
        )

        d_loss = discriminator_loss(
            real_output,
            fake_output
        )

    discriminator_gradients = discriminator_tape.gradient(
        d_loss,
        discriminator.trainable_variables
    )

    if any(g is None for g in discriminator_gradients):
        raise RuntimeError(
            "A Discriminator gradient is None."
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

    new_noise = tf.random.normal(
        shape=(current_batch_size, LATENT_DIM)
    )

    with tf.GradientTape() as generator_tape:

        generated_images = generator(
            new_noise,
            training=True
        )

        fake_output = discriminator(
            generated_images,
            training=True
        )

        g_loss = generator_loss(
            fake_output
        )

    generator_gradients = generator_tape.gradient(
        g_loss,
        generator.trainable_variables
    )

    if any(g is None for g in generator_gradients):
        raise RuntimeError(
            "A Generator gradient is None."
        )

    generator_optimizer.apply_gradients(
        zip(
            generator_gradients,
            generator.trainable_variables
        )
    )

    # Verify numerical stability
    tf.debugging.assert_all_finite(
        d_loss,
        "Discriminator loss contains NaN or Inf."
    )

    tf.debugging.assert_all_finite(
        g_loss,
        "Generator loss contains NaN or Inf."
    )

    return d_loss, g_loss


# ------------------------------------------------------------
# 6. Main Execution
# ------------------------------------------------------------

def main():

    print("=" * 60)
    print("DCGAN Training Step Test")
    print("=" * 60)

    # Load model builders
    build_generator, build_discriminator = load_model_builders()

    print("\nBuilding models...")

    generator = build_generator()

    discriminator = build_discriminator()

    # Create independent optimizers
    generator_optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        beta_1=BETA_1
    )

    discriminator_optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        beta_1=BETA_1
    )

    print("Models and optimizers initialized successfully!")

    # Load one real image batch
    print("\nLoading one batch of real images...")

    dataset = create_test_dataset()

    real_images = next(iter(dataset))

    print("Real images shape:", real_images.shape)

    print(
        "Real images range:",
        tf.reduce_min(real_images).numpy(),
        "to",
        tf.reduce_max(real_images).numpy()
    )

    # Perform one training step
    print("\nExecuting one training step...")

    d_loss, g_loss = train_step(
        real_images,
        generator,
        discriminator,
        generator_optimizer,
        discriminator_optimizer
    )

    print("\nTraining Step Results")
    print("-" * 40)

    print(
        "Discriminator Loss:",
        f"{d_loss.numpy():.6f}"
    )

    print(
        "Generator Loss:",
        f"{g_loss.numpy():.6f}"
    )

    print("\nBoth networks updated successfully!")

    print("\n" + "=" * 60)
    print("TRAINING STEP TEST COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()