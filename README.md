# CelebA Face Generation using DCGAN (TensorFlow)

## Project Overview

This project implements a Deep Convolutional Generative Adversarial Network (DCGAN) using TensorFlow and Keras to generate face images based on the CelebA dataset.

The project explores the complete DCGAN workflow, including dataset inspection, image preprocessing, model construction, adversarial training, checkpoint restoration, and evaluation of generated image diversity.

**Important:** The generated images are still blurry and do not yet achieve realistic face quality. This project documents the implementation and experiments, including their limitations.

## Dataset

- **Dataset:** CelebA (Large-scale CelebFaces Attributes Dataset)
- **Source:** [Kaggle – CelebA Dataset](https://www.kaggle.com/datasets/zuozhaorui/celeba)
- **Original images:** 202,599
- **Original image dimensions:** 178 × 218
- **Image format:** RGB JPEG

The dataset is not included in this repository. Download it separately and place the extracted images in:

```text
dataset/img_align_celeba/
```

## Data Preprocessing

The preprocessing pipeline includes:

1. Loading RGB images.
2. Center cropping to obtain square images.
3. Resizing images to 64 × 64 pixels.
4. Normalizing pixel values to the range [-1, 1].
5. Preparing batches using TensorFlow's `tf.data` pipeline.

## Model Architecture

The project uses two neural networks:

### Generator

The Generator receives a 100-dimensional random noise vector and transforms it into a 64 × 64 RGB image.

Its architecture includes:
- Dense layer
- Reshape operation
- Batch Normalization
- ReLU activation
- Transposed convolution layers
- Tanh output activation

**Generator parameters:** 3,578,627

### Discriminator

The Discriminator receives a 64 × 64 RGB image and predicts whether it is real or generated.

Its architecture includes:
- Convolutional layers
- LeakyReLU activation
- Batch Normalization
- Flatten layer
- Dense output layer with sigmoid activation

**Discriminator parameters:** 2,767,425

## Training Configuration

| Parameter | Value |
|---|---:|
| Image size | 64 × 64 |
| Latent dimension | 100 |
| Batch size | 25 |
| Selected training images | 5,000 |
| Steps per epoch | 200 |
| Framework | TensorFlow / Keras |
| Training hardware | CPU |

Several training experiments were performed, including experiments with Batch Normalization behavior and combined real/fake batches for discriminator training.

The final training experiment was continued through epoch 11.

## Evaluation

A pixel-level diversity experiment compared 25 generated images with 25 real CelebA images.

| Metric | Generated images | Real images |
|---|---:|---:|
| Mean pairwise pixel distance (8 × 8) | 0.290199 | 0.278489 |

The generated-to-real distance ratio was approximately **104.20%**.

This result measures pixel-level variation only. It does not demonstrate semantic diversity, realistic facial structure, or the absence of mode collapse. Visual inspection shows that the generated