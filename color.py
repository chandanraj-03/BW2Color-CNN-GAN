# ***Hybrid Colorization (CNN & GAN)***

pip install opendatasets

import opendatasets as od
od.download("https://www.kaggle.com/datasets/aayush9753/image-colorization-dataset")

# Required Libraries
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Input
import cv2
from glob import glob

# Preprocessing
from sklearn.model_selection import train_test_split
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import time

# ========== CONFIG ==========
SAVE_AS = 'npy'
NUM_IMAGES = 500
IMG_SIZE = 256
OUT_DIR = "/content/output"
os.makedirs(f"{OUT_DIR}/train_black", exist_ok=True)
os.makedirs(f"{OUT_DIR}/train_color", exist_ok=True)

# 1. Load dataset paths
base_path = "/content/image-colorization-dataset"
train_gray_paths = sorted(glob(os.path.join(base_path, "data/train_black/*")))[:NUM_IMAGES]
train_color_paths = sorted(glob(os.path.join(base_path, "data/train_color/*")))[:NUM_IMAGES]

print(f"Loaded {len(train_gray_paths)} image pairs.")

# 2. Preprocessing functions
def load_and_resize(img_path, target_size=(IMG_SIZE, IMG_SIZE), color=True):
    img = cv2.imread(img_path)
    img = cv2.resize(img, target_size)
    if not color:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., np.newaxis]
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    return img

def create_masked_channels(gray):
    masked = gray.copy()
    mask = np.ones_like(masked)

    h, w = gray.shape[:2]
    mask_h, mask_w = np.random.randint(32, 64, size=2)
    top = np.random.randint(0, h - mask_h)
    left = np.random.randint(0, w - mask_w)

    masked[top:top+mask_h, left:left+mask_w, :] = 0
    mask[top:top+mask_h, left:left+mask_w, :] = 0

    comp_mask = 1 - mask
    composite_input = np.concatenate([gray, masked, comp_mask], axis=-1)
    return composite_input

# 3. Preprocess and save
for i, (gray_path, color_path) in enumerate(zip(train_gray_paths, train_color_paths)):
    gray = load_and_resize(gray_path, color=False)
    color = load_and_resize(color_path, color=True)
    composite_input = create_masked_channels(gray)

    if SAVE_AS == 'npy':
        np.save(f"{OUT_DIR}/train_black/{i:04d}.npy", composite_input)
        np.save(f"{OUT_DIR}/train_color/{i:04d}.npy", color)
    else:
        gray_out = (composite_input[:, :, 1] * 255).astype(np.uint8)
        color_out = (color * 255).astype(np.uint8)

        cv2.imwrite(f"{OUT_DIR}/train_black/{i:04d}.png", gray_out)
        cv2.imwrite(f"{OUT_DIR}/train_color/{i:04d}.png", cv2.cvtColor(color_out, cv2.COLOR_RGB2BGR))

    if i % 200 == 0:
        print(f"Saved {i+1} / {NUM_IMAGES}")

print(" Done saving preprocessed dataset.")

# Visualization
x = np.load(f"{OUT_DIR}/train_black/0000.npy")
y = np.load(f"{OUT_DIR}/train_color/0000.npy")
fig, axs = plt.subplots(1, 4, figsize=(20, 5))
axs[0].imshow(x[:, :, 0], cmap='gray'); axs[0].set_title("Original Gray")
axs[1].imshow(x[:, :, 1], cmap='gray'); axs[1].set_title("Masked Gray")
axs[2].imshow(x[:, :, 2], cmap='gray'); axs[2].set_title("Complementary Mask")
axs[3].imshow(y); axs[3].set_title("Color Target")
plt.show()

# Generator
def build_generator():
    inputs = Input(shape=(256, 256, 3))

    # Encoder
    x1 = layers.Conv2D(64, 4, strides=2, padding='same')(inputs)
    x1 = layers.LeakyReLU()(x1)

    x2 = layers.Conv2D(128, 4, strides=2, padding='same')(x1)
    x2 = layers.BatchNormalization()(x2)
    x2 = layers.LeakyReLU()(x2)

    x3 = layers.Conv2D(256, 4, strides=2, padding='same')(x2)
    x3 = layers.BatchNormalization()(x3)
    x3 = layers.LeakyReLU()(x3)

    # Decoder
    x = layers.Conv2DTranspose(128, 4, strides=2, padding='same')(x3)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2DTranspose(64, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    outputs = layers.Conv2DTranspose(3, 4, strides=2, padding='same', activation='tanh')(x)
    return Model(inputs, outputs)

# Discriminator
def build_discriminator():
    input_masked = Input(shape=(256, 256, 3))
    input_color = Input(shape=(256, 256, 3))

    x = layers.Concatenate()([input_masked, input_color])

    x = layers.Conv2D(64, 4, strides=2, padding='same')(x)
    x = layers.LeakyReLU()(x)

    x = layers.Conv2D(128, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    x = layers.Conv2D(256, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    x = layers.Conv2D(1, 4, strides=1, padding='same')(x)
    return Model([input_masked, input_color], x)

generator = build_generator()
discriminator = build_discriminator()

# Training setup
x_paths = sorted(glob(os.path.join(OUT_DIR, 'train_black/*.npy')))
y_paths = sorted(glob(os.path.join(OUT_DIR, 'train_color/*.npy')))

X_train = np.array([np.load(p) for p in x_paths])
Y_train = np.array([np.load(p) for p in y_paths])

X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.1, random_state=42)

# Loss functions and optimizers
bce_loss_fn = keras.losses.BinaryCrossentropy(from_logits=True)
mae_loss_fn = keras.losses.MeanAbsoluteError()

gen_optimizer = keras.optimizers.Adam(2e-4, beta_1=0.5)
disc_optimizer = keras.optimizers.Adam(1e-5, beta_1=0.5)

# Training step
@tf.function
def train_step(input_img, target_img, generator, discriminator):
    def add_noise(x, stddev=0.01):
        noise = tf.random.normal(shape=tf.shape(x), mean=0.0, stddev=stddev, dtype=x.dtype)
        return x + noise

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        fake_img = generator(input_img, training=True)

        real_input = [add_noise(input_img), add_noise(target_img)]
        fake_input = [add_noise(input_img), add_noise(fake_img)]

        real_output = discriminator(real_input, training=True)
        fake_output = discriminator(fake_input, training=True)

        gan_loss = bce_loss_fn(tf.ones_like(fake_output), fake_output)
        l1 = mae_loss_fn(target_img, fake_img)
        total_gen_loss = gan_loss + (50 * l1)

        disc_loss = bce_loss_fn(tf.ones_like(real_output), real_output) + \
                   bce_loss_fn(tf.zeros_like(fake_output), fake_output)

    gen_grads = gen_tape.gradient(total_gen_loss, generator.trainable_variables)
    disc_grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

    gen_optimizer.apply_gradients(zip(gen_grads, generator.trainable_variables))
    disc_optimizer.apply_gradients(zip(disc_grads, discriminator.trainable_variables))

    return total_gen_loss, disc_loss, gan_loss, l1

# Visualization function
def generate_and_plot(generator, X, Y, idx=0):
    input_img = X[idx:idx+1]
    target_img = Y[idx]

    pred = generator.predict(input_img, verbose=0)[0]
    pred = np.clip(pred, 0, 1)

    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    axs[0].imshow(input_img[0][:, :, 0], cmap='gray'); axs[0].set_title("Original Gray")
    axs[1].imshow(input_img[0][:, :, 1], cmap='gray'); axs[1].set_title("Masked Gray")
    axs[2].imshow(pred); axs[2].set_title("Generated Color")
    axs[3].imshow(target_img); axs[3].set_title("Ground Truth")
    plt.tight_layout()
    plt.show()

# Training loop
EPOCHS = 40
BATCH_SIZE = 16
checkpoint_path = "/content/best_generator.keras"

gen_losses, disc_losses = [], []
gan_losses, l1_losses, val_l1_losses = [], [], []
best_val_loss = float('inf')

for epoch in range(EPOCHS):
    print(f"\n Epoch {epoch+1}/{EPOCHS}")
    start_time = time.time()

    total_gen_loss = 0.0
    total_disc_loss = 0.0
    total_gan_loss = 0.0
    total_l1_loss = 0.0
    steps = 0

    for i in range(0, len(X_train), BATCH_SIZE):
        x_batch = X_train[i:i+BATCH_SIZE]
        y_batch = Y_train[i:i+BATCH_SIZE]

        g_loss, d_loss, gan_l, l1_l = train_step(x_batch, y_batch, generator, discriminator)

        total_gen_loss += g_loss.numpy()
        total_disc_loss += d_loss.numpy()
        total_gan_loss += gan_l.numpy()
        total_l1_loss += l1_l.numpy()
        steps += 1

    # Calculate metrics
    avg_gen_loss = total_gen_loss / steps
    avg_disc_loss = total_disc_loss / steps
    avg_gan_loss = total_gan_loss / steps
    avg_l1_loss = total_l1_loss / steps

    val_pred = generator.predict(X_val, verbose=0)
    val_l1 = mae_loss_fn(Y_val, val_pred).numpy()

    # Store metrics
    gen_losses.append(avg_gen_loss)
    disc_losses.append(avg_disc_loss)
    gan_losses.append(avg_gan_loss)
    l1_losses.append(avg_l1_loss)
    val_l1_losses.append(val_l1)

    elapsed = time.time() - start_time
    print(f" Time: {elapsed:.2f}s | Gen: {avg_gen_loss:.4f} | Disc: {avg_disc_loss:.4f} | Val L1: {val_l1:.4f}")

    if val_l1 < best_val_loss:
        best_val_loss = val_l1
        generator.save(checkpoint_path)
        print(" Best generator saved")

    if (epoch + 1) % 5 == 0:
        generate_and_plot(generator, X_val, Y_val, idx=0)

# Evaluation
generator = keras.models.load_model(checkpoint_path)

# Plot training curves
plt.figure(figsize=(12, 6))
plt.plot(gen_losses, label='Generator Loss')
plt.plot(disc_losses, label='Discriminator Loss')
plt.plot(gan_losses, label='GAN Loss')
plt.plot(l1_losses, label='L1 Loss')
plt.plot(val_l1_losses, label='Validation L1 Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Calculate metrics
ssim_scores = []
psnr_scores = []

for i in range(min(50, len(X_val))):
    input_img = X_val[i:i+1]
    target_img = Y_val[i]
    pred_img = generator.predict(input_img, verbose=0)[0]

    pred_uint8 = (np.clip(pred_img, 0, 1) * 255).astype("uint8")
    target_uint8 = (np.clip(target_img, 0, 1) * 255).astype("uint8")

    ssim_val = ssim(target_uint8, pred_uint8, channel_axis=-1)
    psnr_val = psnr(target_uint8, pred_uint8, data_range=255)

    ssim_scores.append(ssim_val)
    psnr_scores.append(psnr_val)

print(f" Average SSIM: {np.mean(ssim_scores):.4f}")
print(f" Average PSNR: {np.mean(psnr_scores):.2f} dB")

# Test visualization
test_paths = sorted(glob("/content/image-colorization-dataset/data/test_black/*.*"))

def load_and_mask(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., np.newaxis] / 255.0

    masked = gray.copy()
    mask = np.ones_like(masked)
    h, w = gray.shape[:2]
    mh, mw = np.random.randint(32, 64, size=2)
    top = np.random.randint(0, h - mh)
    left = np.random.randint(0, w - mw)
    masked[top:top+mh, left:left+mw, :] = 0
    mask[top:top+mh, left:left+mw, :] = 0
    comp_mask = 1 - mask

    return np.concatenate([gray, masked, comp_mask], axis=-1)[np.newaxis, ...], gray, masked, comp_mask

# Plot predictions
num_samples = 5
fig, axs = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))

for i in range(num_samples):
    x_input, gray, masked, comp_mask = load_and_mask(test_paths[i])
    pred = generator.predict(x_input, verbose=0)[0]
    pred = np.clip(pred, 0, 1)

    axs[i, 0].imshow(gray[:, :, 0], cmap='gray'); axs[i, 0].set_title("Original Grayscale")
    axs[i, 1].imshow(masked[:, :, 0], cmap='gray'); axs[i, 1].set_title("Masked Grayscale")
    axs[i, 2].imshow(comp_mask[:, :, 0], cmap='gray'); axs[i, 2].set_title("Complementary Mask")
    axs[i, 3].imshow(pred); axs[i, 3].set_title("Generated Color")

    for j in range(4):
        axs[i, j].axis("off")

plt.tight_layout()
plt.show()

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, LeakyReLU, UpSampling2D, Concatenate, Layer
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import matplotlib.pyplot as plt
import cv2

# Load the pre-trained GAN generator
generator = load_model('/content/best_generator.keras', compile=False)
print("Pre-trained GAN generator loaded")

# Freeze the generator weights
generator.trainable = False

# Build the hybrid model
def build_hybrid_model(gan_generator):
    # Input is the 3-channel masked image
    input_img = Input(shape=(256, 256, 3))

    # Get GAN output
    colorized = gan_generator(input_img)

    return Model(input_img, colorized)

# Build and compile the models
hybrid_model = build_hybrid_model(generator)

# Compile the model
hybrid_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002),
                    loss='mae')

hybrid_model.summary()

# Image processing utilities
def preprocess_image_with_mask(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., np.newaxis] / 255.0

    masked = gray.copy()
    mask = np.ones_like(masked)
    h, w = gray.shape[:2]
    # Generate random mask parameters outside the model
    mask_h, mask_w = np.random.randint(32, 64, size=2)
    top = np.random.randint(0, h - mask_h)
    left = np.random.randint(0, w - mask_w)

    masked[top:top+mask_h, left:left+mask_w, :] = 0
    mask[top:top+mask_h, left:left+mask_w, :] = 0
    comp_mask = 1 - mask

    # Combine into 3-channel input for GAN
    composite_input = np.concatenate([gray, masked, comp_mask], axis=-1)
    return composite_input[np.newaxis, ...]


def postprocess_output(output):
    output = output[0]
    output = (output * 127.5 + 127.5).astype('uint8')
    return output

# Save the hybrid model
hybrid_model.save('/content/hybrid_colorization_model.keras')
print("Hybrid model saved successfully!")

from google.colab import files
import os

uploaded = files.upload()

for filename in uploaded.keys():
    print(f'User uploaded file "{filename}"')
    uploaded_file_path = os.path.join('/content', filename)
    colorize_image(uploaded_file_path)

