#!/usr/bin/env python
# coding: utf-8
# Companion Python code for "Artificial Intelligence: Principles and Applications"
# Produced by Prof. Tonghua Su's Team, Harbin Institute of Technology (HIT)
# 2025.03.03
##
# # Generating Cartoon Avatars with DCGAN
#
# This tutorial demonstrates how to define the DCGAN generator and discriminator networks,
# configure optimizers and loss functions, and initialize model weights.
# The anime avatar dataset contains 70,171 images of size 96x96.
#
# ---------------------------------------------------------------------------
# Ascend 910B4 (ModelArts, MindSpore 2.4.0 / CANN 8.0.RC3) Adaptation Notes
# Minimal environment adaptations compared to the original notebook (Lab4GAN_orig.py)
# without altering the algorithm:
#   1) Explicitly call set_context(device_target="Ascend", mode=GRAPH_MODE)
#   2) Headless server -> use matplotlib Agg backend and replace plt.show() with savefig
#   3) Skip re-downloading if the dataset has already been fetched via wget/unzip
#   4) Add per-epoch timing, loss CSV logging, and per-epoch image grids for inspection
# ---------------------------------------------------------------------------

import os
import time
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")           # Adaptation (2): headless environment
import matplotlib.pyplot as plt

import mindspore as ms
import mindspore.dataset as ds
import mindspore.dataset.vision as vision
from mindspore import nn, ops, Tensor
from mindspore.common.initializer import Normal

OUT = "./outputs"
os.makedirs(OUT, exist_ok=True)

# Adaptation (1): target Ascend NPU with GRAPH_MODE (significantly faster than PyNative on NPU)
ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
print("[env] mindspore=%s  device=%s  mode=%s" % (
    ms.__version__, ms.get_context("device_target"), ms.get_context("mode")),
    flush=True)

# ### Data Processing
batch_size = 128          # Batch size
image_size = 64           # Spatial size of training images
nc = 3                    # Number of color channels
nz = 100                  # Length of latent vector z
ngf = 64                  # Feature map size in generator
ndf = 64                  # Feature map size in discriminator
num_epochs = int(os.environ.get("LAB4_EPOCHS", 10))   # Number of training epochs
lr = 0.0002               # Learning rate
beta1 = 0.5               # beta1 hyperparameter for Adam optimizer

DATA_ROOT = "./faces"


def create_dataset_imagenet(dataset_path):
    """Data loading"""
    dataset = ds.ImageFolderDataset(dataset_path,
                                    num_parallel_workers=8,
                                    shuffle=True,
                                    decode=True)

    # Data augmentation and preprocessing transforms
    transforms = [
        vision.Resize(image_size),
        vision.CenterCrop(image_size),
        vision.HWC2CHW(),
        lambda x: ((x / 255).astype("float32"))
    ]

    # Map transforms over the image column
    dataset = dataset.project('image')
    dataset = dataset.map(transforms, 'image')

    # Batching
    dataset = dataset.batch(batch_size)
    return dataset


# Adaptation (3): reuse extracted dataset if present, otherwise download
if not os.path.isdir(os.path.join(DATA_ROOT, "faces")):
    from download import download
    url = "https://download.mindspore.cn/dataset/Faces/faces.zip"
    download(url, "./faces", kind="zip", replace=True)

dataset = create_dataset_imagenet(DATA_ROOT)
total = dataset.get_dataset_size()
print("[data] batches/epoch=%d  (batch_size=%d)" % (total, batch_size), flush=True)


# Convert the dataset to a tuple iterator and visualize sample training images using matplotlib.
def plot_data(data):
    # Visualize a subset of training images
    plt.figure(figsize=(10, 3), dpi=140)
    for i, image in enumerate(data[0][:30], 1):
        plt.subplot(3, 10, i)
        plt.axis("off")
        plt.imshow(image.transpose(1, 2, 0))
    plt.savefig(os.path.join(OUT, "samples.png"), bbox_inches="tight")   # Adaptation (2)
    plt.close()


sample_data = next(dataset.create_tuple_iterator(output_numpy=True))
print("[data] sample batch shape=%s dtype=%s  min=%.3f max=%.3f" % (
    sample_data[0].shape, sample_data[0].dtype,
    float(sample_data[0].min()), float(sample_data[0].max())), flush=True)
plot_data(sample_data)

# ## Build Networks
# Initialize all model weights from a normal distribution with mean=0 and sigma=0.02.
weight_init = Normal(mean=0, sigma=0.02)
gamma_init = Normal(mean=1, sigma=0.02)


class Generator(nn.Cell):
    """DCGAN Generator"""

    def __init__(self):
        super(Generator, self).__init__()
        self.generator = nn.SequentialCell(
            nn.Conv2dTranspose(nz, ngf * 8, 4, 1, 'valid', weight_init=weight_init),
            nn.BatchNorm2d(ngf * 8, gamma_init=gamma_init),
            nn.ReLU(),
            nn.Conv2dTranspose(ngf * 8, ngf * 4, 4, 2, 'pad', 1, weight_init=weight_init),
            nn.BatchNorm2d(ngf * 4, gamma_init=gamma_init),
            nn.ReLU(),
            nn.Conv2dTranspose(ngf * 4, ngf * 2, 4, 2, 'pad', 1, weight_init=weight_init),
            nn.BatchNorm2d(ngf * 2, gamma_init=gamma_init),
            nn.ReLU(),
            nn.Conv2dTranspose(ngf * 2, ngf, 4, 2, 'pad', 1, weight_init=weight_init),
            nn.BatchNorm2d(ngf, gamma_init=gamma_init),
            nn.ReLU(),
            nn.Conv2dTranspose(ngf, nc, 4, 2, 'pad', 1, weight_init=weight_init),
            nn.Tanh()
        )

    def construct(self, x):
        return self.generator(x)


generator = Generator()


# ### Discriminator
class Discriminator(nn.Cell):
    """DCGAN Discriminator"""

    def __init__(self):
        super(Discriminator, self).__init__()
        self.discriminator = nn.SequentialCell(
            nn.Conv2d(nc, ndf, 4, 2, 'pad', 1, weight_init=weight_init),
            nn.LeakyReLU(0.2),
            nn.Conv2d(ndf, ndf * 2, 4, 2, 'pad', 1, weight_init=weight_init),
            nn.BatchNorm2d(ngf * 2, gamma_init=gamma_init),
            nn.LeakyReLU(0.2),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 'pad', 1, weight_init=weight_init),
            nn.BatchNorm2d(ngf * 4, gamma_init=gamma_init),
            nn.LeakyReLU(0.2),
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 'pad', 1, weight_init=weight_init),
            nn.BatchNorm2d(ngf * 8, gamma_init=gamma_init),
            nn.LeakyReLU(0.2),
            nn.Conv2d(ndf * 8, 1, 4, 1, 'valid', weight_init=weight_init),
        )
        self.adv_layer = nn.Sigmoid()

    def construct(self, x):
        out = self.discriminator(x)
        out = out.reshape(out.shape[0], -1)
        return self.adv_layer(out)


discriminator = Discriminator()

nG = sum(int(np.prod(p.shape)) for p in generator.trainable_params())
nD = sum(int(np.prod(p.shape)) for p in discriminator.trainable_params())
print("[model] generator params=%d  discriminator params=%d" % (nG, nD), flush=True)

# ## Model Training
# Define loss function
adversarial_loss = nn.BCELoss(reduction='mean')

# Configure separate Adam optimizers for generator and discriminator
optimizer_D = nn.Adam(discriminator.trainable_params(), learning_rate=lr, beta1=beta1)
optimizer_G = nn.Adam(generator.trainable_params(), learning_rate=lr, beta1=beta1)
optimizer_G.update_parameters_name('optim_g.')
optimizer_D.update_parameters_name('optim_d.')


def generator_forward(real_imgs, valid):
    # Sample noise as input to the generator
    z = ops.standard_normal((real_imgs.shape[0], nz, 1, 1))

    # Generate a batch of images
    gen_imgs = generator(z)

    # Loss measures generator's ability to fool the discriminator
    g_loss = adversarial_loss(discriminator(gen_imgs), valid)

    return g_loss, gen_imgs


def discriminator_forward(real_imgs, gen_imgs, valid, fake):
    # Measure discriminator's ability to classify real vs. generated samples
    real_loss = adversarial_loss(discriminator(real_imgs), valid)
    fake_loss = adversarial_loss(discriminator(gen_imgs), fake)
    d_loss = (real_loss + fake_loss) / 2
    return d_loss


grad_generator_fn = ms.value_and_grad(generator_forward, None,
                                      optimizer_G.parameters,
                                      has_aux=True)
grad_discriminator_fn = ms.value_and_grad(discriminator_forward, None,
                                          optimizer_D.parameters)


@ms.jit
def train_step(imgs):
    valid = ops.ones((imgs.shape[0], 1), ms.float32)
    fake = ops.zeros((imgs.shape[0], 1), ms.float32)

    (g_loss, gen_imgs), g_grads = grad_generator_fn(imgs, valid)
    optimizer_G(g_grads)
    d_loss, d_grads = grad_discriminator_fn(imgs, gen_imgs, valid, fake)
    optimizer_D(d_grads)

    return g_loss, d_loss, gen_imgs


# Train the networks in a loop, printing losses every 100 iterations.
G_losses = []
D_losses = []
image_list = []

t_start = time.time()
iterator = dataset.create_tuple_iterator(num_epochs=num_epochs)
for epoch in range(num_epochs):
    generator.set_train()
    discriminator.set_train()
    t_ep = time.time()
    # Read batches for each training epoch
    for i, (imgs, ) in enumerate(iterator):
        g_loss, d_loss, gen_imgs = train_step(imgs)
        if i % 100 == 0 or i == total - 1:
            # Print training progress
            print('[%2d/%d][%3d/%d]   Loss_D:%7.4f  Loss_G:%7.4f  (%.0fs)' % (
                epoch + 1, num_epochs, i + 1, total,
                d_loss.asnumpy(), g_loss.asnumpy(), time.time() - t_ep), flush=True)
        D_losses.append(float(d_loss.asnumpy()))
        G_losses.append(float(g_loss.asnumpy()))

    # Generate a batch of images at the end of each epoch
    generator.set_train(False)
    fixed_noise = ops.standard_normal((batch_size, nz, 1, 1))
    img = generator(fixed_noise)
    arr = img.transpose(0, 2, 3, 1).asnumpy()
    image_list.append(arr)

    # Save network checkpoints
    ms.save_checkpoint(generator, "./generator.ckpt")
    ms.save_checkpoint(discriminator, "./discriminator.ckpt")

    ep_sec = time.time() - t_ep
    print("[epoch %2d/%d] done in %.1fs  D_loss(last)=%.4f  G_loss(last)=%.4f  "
          "gen_img[min=%.2f max=%.2f mean=%.2f]" % (
              epoch + 1, num_epochs, ep_sec, D_losses[-1], G_losses[-1],
              arr.min(), arr.max(), arr.mean()), flush=True)

    # Adaptation (4): save an 8x3 image grid per epoch to inspect convergence
    grid = np.clip(np.concatenate([np.concatenate(arr[j * 8:(j + 1) * 8], axis=1)
                                   for j in range(3)], axis=0), 0, 1)
    plt.imsave(os.path.join(OUT, "epoch_%02d.png" % (epoch + 1)), grid)

print("[time] total %.1f s for %d epochs (%d steps) -> %.1f ms/step" % (
    time.time() - t_start, num_epochs, len(D_losses),
    1000.0 * (time.time() - t_start) / max(1, len(D_losses))), flush=True)


# ## Results Visualization
# Plot D and G losses over training iterations
plt.figure(figsize=(10, 5))
plt.title("Generator and Discriminator Loss During Training")
plt.plot(G_losses, label="G", color='blue')
plt.plot(D_losses, label="D", color='orange')
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.savefig(os.path.join(OUT, "loss_curve.png"), bbox_inches="tight")   # Adaptation (2)
plt.close()

with open(os.path.join(OUT, "losses.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["iteration", "D_loss", "G_loss"])
    for k, (d, g) in enumerate(zip(D_losses, G_losses), 1):
        w.writerow([k, d, g])

# Visualize generated images across epochs as an animated GIF
import matplotlib.animation as animation


def showGif(image_list):
    show_list = []
    fig = plt.figure(figsize=(8, 3), dpi=120)
    for epoch in range(len(image_list)):
        images = []
        for i in range(3):
            row = np.concatenate((image_list[epoch][i * 8:(i + 1) * 8]), axis=1)
            images.append(row)
        img = np.clip(np.concatenate((images[:]), axis=0), 0, 1)
        plt.axis("off")
        show_list.append([plt.imshow(img)])

    ani = animation.ArtistAnimation(fig, show_list, interval=1000, repeat_delay=1000, blit=True)
    ani.save('./dcgan.gif', writer='pillow', fps=1)
    plt.close(fig)


showGif(image_list)
print("[out] gif saved:", os.path.abspath("./dcgan.gif"), flush=True)

# Load saved generator weights and generate a final image grid
ms.load_checkpoint("./generator.ckpt", generator)

fixed_noise = ops.standard_normal((batch_size, nz, 1, 1))
img64 = generator(fixed_noise).transpose(0, 2, 3, 1).asnumpy()

fig = plt.figure(figsize=(8, 3), dpi=120)
images = []
for i in range(3):
    images.append(np.concatenate((img64[i * 8:(i + 1) * 8]), axis=1))
img = np.clip(np.concatenate((images[:]), axis=0), 0, 1)
plt.axis("off")
plt.imshow(img)
plt.savefig(os.path.join(OUT, "final.png"), bbox_inches="tight")   # Adaptation (2)
plt.close()

print("[done] all artifacts in", os.path.abspath(OUT), flush=True)
