
# ============================================================
# 03_build_model.py
# DCGAN Generator and Discriminator Architecture
# CelebA Dataset - TensorFlow / Keras
# ============================================================

from pathlib import Path

import tensorflow as tf


# ------------------------------------------------------------
# 1. Project Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs" / "model_architecture"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 64
IMAGE_CHANNELS = 3

LATENT_DIM = 100

BATCH_SIZE = 25

SEED = 42

tf.random.set_seed(SEED)


# ------------------------------------------------------------
# 2. Weight Initialization
# ------------------------------------------------------------

def get_weight_initializer():

    return tf.keras.initializers.RandomNormal(
        mean=0.0,
        stddev=0.02
    )


def get_gamma_initializer():

    return tf.keras.initializers.RandomNormal(
        mean=1.0,
        stddev=0.02
    )

# ------------------------------------------------------------
# 3. Build Generator
# ------------------------------------------------------------

def build_generator():

    """
    Generator transforms a random noise vector
    into a 64x64 RGB face image.
    """

    model = tf.keras.Sequential(
        name="Generator"
    )

    # Input: Random noise vector
    model.add(
        tf.keras.layers.Input(
            shape=(LATENT_DIM,),
            name="noise_input"
        )
    )

    # Project and reshape noise into 4x4x512
    model.add(
        tf.keras.layers.Dense(
            4 * 4 * 512,
            use_bias=False,
            kernel_initializer=get_weight_initializer()
        )
    )

    model.add(
        tf.keras.layers.Reshape(
            (4, 4, 512)
        )
    )

    model.add(
        tf.keras.layers.BatchNormalization(
            gamma_initializer=get_gamma_initializer()
        )
    )

    model.add(
        tf.keras.layers.ReLU()
    )

    # 4x4 -> 8x8
    model.add(
        tf.keras.layers.Conv2DTranspose(
            filters=256,
            kernel_size=4,
            strides=2,
            padding="same",
            use_bias=False,
            kernel_initializer=get_weight_initializer()
        )
    )

    model.add(
        tf.keras.layers.BatchNormalization(
            gamma_initializer=get_gamma_initializer()
        )
    )

    model.add(
        tf.keras.layers.ReLU()
    )

    # 8x8 -> 16x16
    model.add(
        tf.keras.layers.Conv2DTranspose(
            filters=128,
            kernel_size=4,
            strides=2,
            padding="same",
            use_bias=False,
            kernel_initializer=get_weight_initializer()
        )
    )

    model.add(
        tf.keras.layers.BatchNormalization(
            gamma_initializer=get_gamma_initializer()
        )
    )

    model.add(
        tf.keras.layers.ReLU()
    )

    # 16x16 -> 32x32
    model.add(
        tf.keras.layers.Conv2DTranspose(
            filters=64,
            kernel_size=4,
            strides=2,
            padding="same",
            use_bias=False,
            kernel_initializer=get_weight_initializer()
        )
    )

    model.add(
        tf.keras.layers.BatchNormalization(
            gamma_initializer=get_gamma_initializer()
        )
    )

    model.add(
        tf.keras.layers.ReLU()
    )

    # 32x32 -> 64x64
    # Output: RGB image in range [-1, 1]
    model.add(
        tf.keras.layers.Conv2DTranspose(
            filters=IMAGE_CHANNELS,
            kernel_size=4,
            strides=2,
            padding="same",
            activation="tanh",
            kernel_initializer=get_weight_initializer(),
            name="generated_image"
        )
    )

    return model


# ------------------------------------------------------------
# 4. Build Discriminator
# ------------------------------------------------------------

def build_discriminator():

    """
    Discriminator receives a 64x64 RGB image
    and predicts whether it is real or generated.
    """

    model = tf.keras.Sequential(
        name="Discriminator"
    )

    # Input: RGB image
    model.add(
        tf.keras.layers.Input(
            shape=(IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS),
            name="image_input"
        )
    )

    # 64x64 -> 32x32
    model.add(
        tf.keras.layers.Conv2D(
            filters=64,
            kernel_size=4,
            strides=2,
            padding="same",
            kernel_initializer=get_weight_initializer()
        )
    )

    model.add(
        tf.keras.layers.LeakyReLU(
            alpha=0.2
        )
    )

    # 32x32 -> 16x16
    model.add(
        tf.keras.layers.Conv2D(
            filters=128,
            kernel_size=4,
            strides=2,
            padding="same",
            use_bias=False,
            kernel_initializer=get_weight_initializer()
        )
    )

    model.add(
        tf.keras.layers.BatchNormalization(
            gamma_initializer=get_gamma_initializer()
        )
    )

    model.add(
        tf.keras.layers.LeakyReLU(
            alpha=0.2
        )
    )

    # 16x16 -> 8x8
    model.add(
        tf.keras.layers.Conv2D(
            filters=256,
            kernel_size=4,
            strides=2,
            padding="same",
            use_bias=False,
            kernel_initializer=get_weight_initializer()
        )
    )

    model.add(
        tf.keras.layers.BatchNormalization(
            gamma_initializer=get_gamma_initializer()
        )
    )

    model.add(
        tf.keras.layers.LeakyReLU(
            alpha=0.2
        )
    )

    # 8x8 -> 4x4
    model.add(
        tf.keras.layers.Conv2D(
            filters=512,
            kernel_size=4,
            strides=2,
            padding="same",
            use_bias=False,
            kernel_initializer=get_weight_initializer()
        )
    )

    model.add(
        tf.keras.layers.BatchNormalization(
            gamma_initializer=get_gamma_initializer()
        )
    )

    model.add(
        tf.keras.layers.LeakyReLU(
            alpha=0.2
        )
    )

    # Classification
    model.add(
        tf.keras.layers.Flatten()
    )

    model.add(
        tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            kernel_initializer=get_weight_initializer(),
            name="real_or_fake"
        )
    )

    return model


# ------------------------------------------------------------
# 5. Print and Save Model Summary
# ------------------------------------------------------------

def save_model_summary(model, filename):

    summary_lines = []

    model.summary(
        print_fn=lambda line: summary_lines.append(line)
    )

    summary_text = "\n".join(summary_lines)

    print(summary_text)

    output_path = OUTPUT_DIR / filename

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(summary_text)

    print(f"\nModel summary saved to: {output_path}")


# ------------------------------------------------------------
# 6. Test Both Models
# ------------------------------------------------------------

def test_models(generator, discriminator):

    print("\n" + "=" * 60)
    print("Testing Generator and Discriminator")
    print("=" * 60)

    # Create random noise
    noise = tf.random.normal(
        shape=(BATCH_SIZE, LATENT_DIM)
    )

    print("\nRandom noise shape:")
    print(noise.shape)

    # Generate fake images
    generated_images = generator(
        noise,
        training=False
    )

    print("\nGenerated images shape:")
    print(generated_images.shape)

    print("\nGenerated images data type:")
    print(generated_images.dtype)

    print("\nGenerated images value range:")
    print(
        "Minimum:",
        tf.reduce_min(generated_images).numpy()
    )

    print(
        "Maximum:",
        tf.reduce_max(generated_images).numpy()
    )

    # Discriminator prediction
    predictions = discriminator(
        generated_images,
        training=False
    )

    print("\nDiscriminator output shape:")
    print(predictions.shape)

    # Validate output dimensions
    assert generated_images.shape == (
        BATCH_SIZE,
        IMAGE_SIZE,
        IMAGE_SIZE,
        IMAGE_CHANNELS
    )

    assert predictions.shape == (
        BATCH_SIZE,
        1
    )

    print("\nModel validation passed!")


# ------------------------------------------------------------
# 7. Main Execution
# ------------------------------------------------------------

def main():

    print("=" * 60)
    print("DCGAN Model Architecture")
    print("=" * 60)

    print("\nBuilding Generator...")

    generator = build_generator()

    print("\nBuilding Discriminator...")

    discriminator = build_discriminator()

    # Display and save Generator summary
    print("\n" + "=" * 60)
    print("GENERATOR SUMMARY")
    print("=" * 60)

    save_model_summary(
        generator,
        "generator_summary.txt"
    )

    # Display and save Discriminator summary
    print("\n" + "=" * 60)
    print("DISCRIMINATOR SUMMARY")
    print("=" * 60)

    save_model_summary(
        discriminator,
        "discriminator_summary.txt"
    )

    # Test model connections and output shapes
    test_models(
        generator,
        discriminator
    )

    # Parameter counts
    print("\n" + "=" * 60)
    print("MODEL PARAMETERS")
    print("=" * 60)

    print(
        "Generator parameters:",
        f"{generator.count_params():,}"
    )

    print(
        "Discriminator parameters:",
        f"{discriminator.count_params():,}"
    )

    print(
        "Total parameters:",
        f"{generator.count_params() + discriminator.count_params():,}"
    )

    print("\n" + "=" * 60)
    print("DCGAN ARCHITECTURE COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()