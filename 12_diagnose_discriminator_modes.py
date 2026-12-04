
import os
import importlib.util
import numpy as np
import tensorflow as tf

print("=" * 65)
print("DCGAN - Discriminator BatchNormalization Mode Diagnosis")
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
        "Checkpoint not found: " + checkpoint_dir
    )

checkpoint.restore(manager.latest_checkpoint).expect_partial()

print("\nCheckpoint restored:")
print(manager.latest_checkpoint)

# --------------------------------------------------
# 3. Load real images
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

    return (image / 127.5) - 1.0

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
# 5. Save original BatchNormalization statistics
# --------------------------------------------------

bn_layers = [
    layer
    for layer in discriminator.layers
    if isinstance(layer, tf.keras.layers.BatchNormalization)
]

print("\nDiscriminator BatchNormalization layers:", len(bn_layers))

original_stats = []

for layer in bn_layers:
    original_stats.append((
        layer.moving_mean.numpy().copy(),
        layer.moving_variance.numpy().copy()
    ))

def restore_bn_statistics():
    for layer, (mean, variance) in zip(
        bn_layers,
        original_stats
    ):
        layer.moving_mean.assign(mean)
        layer.moving_variance.assign(variance)

# --------------------------------------------------
# 6. Evaluate in training mode
# --------------------------------------------------

print("\nEvaluating with training=True...")

real_train = discriminator(
    real_images,
    training=True
).numpy().flatten()

restore_bn_statistics()

fake_train = discriminator(
    fake_images,
    training=True
).numpy().flatten()

restore_bn_statistics()

# --------------------------------------------------
# 7. Evaluate in inference mode
# --------------------------------------------------

print("Evaluating with training=False...")

real_inference = discriminator(
    real_images,
    training=False
).numpy().flatten()

fake_inference = discriminator(
    fake_images,
    training=False
).numpy().flatten()

# --------------------------------------------------
# 8. Report results
# --------------------------------------------------

def report(name, values):
    print(f"\n{name}")
    print("-" * 50)

    print(f"Mean: {np.mean(values):.6f}")
    print(f"Std:  {np.std(values):.6f}")
    print(f"Min:  {np.min(values):.6f}")
    print(f"Max:  {np.max(values):.6f}")

    print(
        f"Below 0.5: {np.mean(values < 0.5) * 100:.2f}%"
    )

    print(
        f"Above 0.5: {np.mean(values >= 0.5) * 100:.2f}%"
    )

report("REAL - TRAINING MODE", real_train)
report("FAKE - TRAINING MODE", fake_train)

report("REAL - INFERENCE MODE", real_inference)
report("FAKE - INFERENCE MODE", fake_inference)

# --------------------------------------------------
# 9. Compare modes
# --------------------------------------------------

print("\nMODE COMPARISON")
print("-" * 50)

print(
    "Real mean absolute difference:",
    f"{np.mean(np.abs(real_train - real_inference)):.6f}"
)

print(
    "Fake mean absolute difference:",
    f"{np.mean(np.abs(fake_train - fake_inference)):.6f}"
)

# --------------------------------------------------
# 10. Verify BN statistics unchanged
# --------------------------------------------------

unchanged = True

for layer, (mean, variance) in zip(
    bn_layers,
    original_stats
):
    if not np.array_equal(
        layer.moving_mean.numpy(),
        mean
    ):
        unchanged = False

    if not np.array_equal(
        layer.moving_variance.numpy(),
        variance
    ):
        unchanged = False

print("\nBatchNormalization statistics unchanged:", unchanged)

print("\n" + "=" * 65)
print("DIAGNOSIS COMPLETED")
print("=" * 65)