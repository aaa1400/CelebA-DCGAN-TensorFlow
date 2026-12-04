
import os
import importlib.util
import numpy as np
import tensorflow as tf

print("=" * 65)
print("DCGAN - Discriminator Evaluation")
print("=" * 65)

# --------------------------------------------------
# 1. Load model builder
# --------------------------------------------------

spec = importlib.util.spec_from_file_location(
    "model_builder",
    "03_build_model.py"
)

builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

generator = builder.build_generator()
discriminator = builder.build_discriminator()

print("\nModels created successfully.")

# --------------------------------------------------
# 2. Restore checkpoint
# --------------------------------------------------

checkpoint_dir = os.path.join(
    "outputs",
    "checkpoints",
    "training_consistent_bn"
)

checkpoint = tf.train.Checkpoint(
    generator=generator,
    discriminator=discriminator
)

manager = tf.train.CheckpointManager(
    checkpoint,
    checkpoint_dir,
    max_to_keep=1
)

if manager.latest_checkpoint is None:
    raise FileNotFoundError(
        "No checkpoint found in: " + checkpoint_dir
    )

checkpoint.restore(manager.latest_checkpoint).expect_partial()

print("\nCheckpoint restored:")
print(manager.latest_checkpoint)

# --------------------------------------------------
# 3. Load one batch of real images
# --------------------------------------------------

IMAGE_DIR = os.path.join(
    "dataset",
    "img_align_celeba"
)

image_paths = sorted([
    os.path.join(IMAGE_DIR, name)
    for name in os.listdir(IMAGE_DIR)
    if name.lower().endswith(".jpg")
])

BATCH_SIZE = 25
IMAGE_SIZE = 64
LATENT_DIM = 100

if len(image_paths) < BATCH_SIZE:
    raise ValueError("Not enough real images.")

def preprocess_image(path):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)

    image = tf.image.central_crop(
        image,
        central_fraction=178 / 218
    )

    image = tf.image.resize(
        image,
        [IMAGE_SIZE, IMAGE_SIZE]
    )

    image = (image / 127.5) - 1.0

    return image

real_images = tf.stack([
    preprocess_image(path)
    for path in image_paths[:BATCH_SIZE]
])

print("\nReal images loaded:", real_images.shape)

# --------------------------------------------------
# 4. Generate fake images
# --------------------------------------------------

tf.random.set_seed(42)

noise = tf.random.normal(
    [BATCH_SIZE, LATENT_DIM]
)

fake_images = generator(
    noise,
    training=False
)

print("Fake images generated:", fake_images.shape)

# --------------------------------------------------
# 5. Evaluate Discriminator
# --------------------------------------------------

real_predictions = discriminator(
    real_images,
    training=False
)

fake_predictions = discriminator(
    fake_images,
    training=False
)

real_values = real_predictions.numpy().flatten()
fake_values = fake_predictions.numpy().flatten()

# --------------------------------------------------
# 6. Report statistics
# --------------------------------------------------

def report_results(name, values):
    print(f"\n{name}")
    print("-" * 45)

    print(f"Mean:   {np.mean(values):.6f}")
    print(f"Std:    {np.std(values):.6f}")
    print(f"Min:    {np.min(values):.6f}")
    print(f"Max:    {np.max(values):.6f}")

    print(f"Below 0.5: {np.mean(values < 0.5) * 100:.2f}%")
    print(f"Above 0.5: {np.mean(values >= 0.5) * 100:.2f}%")

report_results("REAL IMAGE PREDICTIONS", real_values)
report_results("FAKE IMAGE PREDICTIONS", fake_values)

print("\n" + "=" * 65)
print("DISCRIMINATOR EVALUATION COMPLETED")
print("=" * 65)
