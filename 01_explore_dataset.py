
# ============================================================
# 01_explore_dataset.py
# CelebA Dataset Exploration and Validation
# ============================================================

from pathlib import Path
from collections import Counter
import random

import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm


# ------------------------------------------------------------
# 1. Project Paths
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "img_align_celeba"

OUTPUT_DIR = BASE_DIR / "outputs" / "dataset_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. Configuration
# ------------------------------------------------------------

EXPECTED_SIZE = (178, 218)

NUM_SAMPLE_IMAGES = 25

RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ------------------------------------------------------------
# 3. Check Dataset Directory
# ------------------------------------------------------------

print("=" * 65)
print("CelebA Dataset Exploration and Validation")
print("=" * 65)

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_DIR}"
    )

image_files = sorted(DATASET_DIR.glob("*.jpg"))

total_images = len(image_files)

if total_images == 0:
    raise RuntimeError("No JPG images found in dataset!")


print(f"\nDataset directory: {DATASET_DIR}")
print(f"Total images found: {total_images:,}")


# ------------------------------------------------------------
# 4. Validate All Images
# ------------------------------------------------------------

valid_images = []
corrupted_images = []
unexpected_images = []

dimension_counter = Counter()
mode_counter = Counter()

print("\nStarting image validation...")

for image_path in tqdm(image_files, desc="Validating Images"):

    try:
        with Image.open(image_path) as img:

            image_size = img.size
            image_mode = img.mode

            # Verify image integrity
            img.verify()

        valid_images.append(image_path)

        dimension_counter[image_size] += 1
        mode_counter[image_mode] += 1

        if image_size != EXPECTED_SIZE:
            unexpected_images.append(
                (image_path.name, image_size)
            )

    except Exception as error:

        corrupted_images.append(
            (image_path.name, str(error))
        )


# ------------------------------------------------------------
# 5. Print Validation Results
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DATASET VALIDATION RESULTS")
print("=" * 65)

print(f"Total images:       {total_images:,}")
print(f"Valid images:       {len(valid_images):,}")
print(f"Corrupted images:   {len(corrupted_images):,}")
print(f"Unexpected sizes:   {len(unexpected_images):,}")


print("\nImage Dimensions:")

for size, count in dimension_counter.items():
    print(f"{size}: {count:,} images")


print("\nImage Color Modes:")

for mode, count in mode_counter.items():
    print(f"{mode}: {count:,} images")


# ------------------------------------------------------------
# 6. Save Dataset Summary
# ------------------------------------------------------------

summary_path = OUTPUT_DIR / "dataset_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("CelebA Dataset Summary\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Total images: {total_images}\n")
    file.write(f"Valid images: {len(valid_images)}\n")
    file.write(f"Corrupted images: {len(corrupted_images)}\n")
    file.write(f"Unexpected sizes: {len(unexpected_images)}\n")

    file.write("\nImage Dimensions:\n")

    for size, count in dimension_counter.items():
        file.write(f"{size}: {count}\n")

    file.write("\nImage Color Modes:\n")

    for mode, count in mode_counter.items():
        file.write(f"{mode}: {count}\n")


# ------------------------------------------------------------
# 7. Save Validation Issues
# ------------------------------------------------------------

issues_path = OUTPUT_DIR / "validation_issues.txt"

with open(issues_path, "w", encoding="utf-8") as file:

    file.write("CelebA Validation Issues\n")
    file.write("=" * 50 + "\n\n")

    file.write("Corrupted Images:\n")

    if not corrupted_images:
        file.write("None\n")

    for name, error in corrupted_images:
        file.write(f"{name}: {error}\n")

    file.write("\nUnexpected Image Dimensions:\n")

    if not unexpected_images:
        file.write("None\n")

    for name, size in unexpected_images:
        file.write(f"{name}: {size}\n")


# ------------------------------------------------------------
# 8. Select Random Sample Images
# ------------------------------------------------------------

sample_count = min(NUM_SAMPLE_IMAGES, len(valid_images))

sample_images = random.sample(
    valid_images,
    sample_count
)


# ------------------------------------------------------------
# 9. Display and Save Sample Images
# ------------------------------------------------------------

fig, axes = plt.subplots(
    5,
    5,
    figsize=(12, 12)
)

fig.suptitle(
    "CelebA Dataset - Random Sample Images",
    fontsize=16,
    fontweight="bold"
)

for ax, image_path in zip(axes.flat, sample_images):

    with Image.open(image_path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(image_path.name, fontsize=8)
    ax.axis("off")


# Hide unused axes
for ax in axes.flat[sample_count:]:
    ax.axis("off")


plt.tight_layout()

sample_output_path = OUTPUT_DIR / "sample_images.png"

plt.savefig(
    sample_output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# 10. Final Report
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DATASET EXPLORATION COMPLETED")
print("=" * 65)

print(f"Summary report: {summary_path}")
print(f"Validation issues: {issues_path}")
print(f"Sample images: {sample_output_path}")

print("\nAll operations completed successfully!")
