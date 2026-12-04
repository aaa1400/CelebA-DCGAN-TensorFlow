
from pathlib import Path
from PIL import Image

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_DIR / "outputs"

GIF_DIR = OUTPUT_DIR / "gifs"
GIF_DIR.mkdir(parents=True, exist_ok=True)

GIF_PATH = GIF_DIR / "dcgan_training_progress.gif"


# --------------------------------------------------
# 2. Training sample images
# --------------------------------------------------

image_paths = [
    OUTPUT_DIR / "generated_samples" / "training_combined_batch" / "epoch_001.png",

    OUTPUT_DIR / "generated_samples" / "training_continued" / "epoch_002.png",
    OUTPUT_DIR / "generated_samples" / "training_continued" / "epoch_003.png",
    OUTPUT_DIR / "generated_samples" / "training_continued" / "epoch_004.png",
    OUTPUT_DIR / "generated_samples" / "training_continued" / "epoch_005.png",
    OUTPUT_DIR / "generated_samples" / "training_continued" / "epoch_006.png",

    OUTPUT_DIR / "generated_samples" / "training_epoch_7_to_10" / "epoch_008.png",
    OUTPUT_DIR / "generated_samples" / "training_epoch_7_to_10" / "epoch_009.png",
    OUTPUT_DIR / "generated_samples" / "training_epoch_7_to_10" / "epoch_010.png",
    OUTPUT_DIR / "generated_samples" / "training_epoch_7_to_10" / "epoch_011.png",
]


# --------------------------------------------------
# 3. Validate input files
# --------------------------------------------------

print("=" * 60)
print("DCGAN Training Progress GIF")
print("=" * 60)

missing_files = [
    path for path in image_paths
    if not path.exists()
]

if missing_files:
    print("\nMissing image files:")

    for path in missing_files:
        print(path)

    raise FileNotFoundError(
        "Some training sample images are missing."
    )

print(f"\nImages found: {len(image_paths)}")


# --------------------------------------------------
# 4. Load and resize images
# --------------------------------------------------

frames = []

target_size = None

for path in image_paths:

    print(f"Loading: {path.name}")

    image = Image.open(path).convert("RGB")

    if target_size is None:
        target_size = image.size

    image = image.resize(
        target_size,
        Image.Resampling.LANCZOS
    )

    frames.append(image)


# --------------------------------------------------
# 5. Create animated GIF
# --------------------------------------------------

frames[0].save(
    GIF_PATH,
    save_all=True,
    append_images=frames[1:],
    duration=1200,
    loop=0,
    optimize=False
)


# --------------------------------------------------
# 6. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("GIF CREATED SUCCESSFULLY")
print("=" * 60)

print(f"Total frames: {len(frames)}")
print(f"GIF location: {GIF_PATH}")
print(f"GIF size: {GIF_PATH.stat().st_size / (1024 * 1024):.2f} MB")