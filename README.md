# Timestep-Coupled Latent Noising and Chaotic Masking

**1st Ehsan Borhani Nia** · **2nd Amirhossein Zali**

This repository implements two experiments from *Timestep-Coupled Latent Noising and Chaotic Masking for Medical Image Transmission in the IoMT*. It also includes a convolutional VAE that trains from scratch on MNIST and an example showing how to apply the latent operations to the trained model.

## Install

Use Python 3.10 or later. The commands below use a POSIX shell. CPU is the default. Install matching PyTorch and torchvision builds for your platform when configuring a GPU environment.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
~~~

## Train the MNIST VAE, then run the method

~~~sh
iotm-latent train-mnist --download --epochs 6 --latent-dim 16 \
  --checkpoint checkpoints/mnist_vae.pt

iotm-latent demo-mnist --checkpoint checkpoints/mnist_vae.pt \
  --start-index 0 --examples 8 --output runs/mnist
~~~

Training uses the 60,000-image training split and a binary cross-entropy reconstruction loss plus a KL term. The encoder downsamples a single-channel 28 × 28 input and estimates a diagonal Gaussian posterior. Its default bottleneck has 16 values per image. Training samples the posterior, while the demo uses its mean to hold the latent fixed across comparisons. The demo uses consecutive images from the official test split. The initial download contains both splits.

The demo writes **reconstructions.png** and **metrics.json**. The image compares the input, direct VAE output, known-noise float reconstruction, and the output of unmasking, subtracting the recorded noise, and decoding the resulting latent. The JSON records PSNR, SSIM, MSE, latent errors, byte-mask statistics, and the sizes of the measured arrays. The defaults for the scaled MNIST byte path are a signed latent range of ±6 and a noise multiplier of 0.02. Use **--latent-bound** and **--noise-level** to test other settings.

A six-epoch CPU run on the first eight MNIST test images gave 21.11 dB PSNR and 0.9064 mean SSIM directly from the VAE. The scaled byte path gave 21.10 dB and 0.9051. Both compare the reconstructions with the input images. See the [reconstruction grid](examples/mnist/reconstructions.png) and [recorded metrics](examples/mnist/metrics.json) for this example.

The runs are seeded. Results can vary by platform and numerical precision. Add **--device cuda** to either command for training or VAE inference on a supported GPU. Logistic masking uses the CPU.

## Run the pretrained VAE on a local image

~~~sh
python -m pip install -e '.[medical]'
iotm-latent demo-image --image /path/to/image.png --output runs/image
~~~

The image command loads only the VAE subfolder of the notebook's **CompVis/stable-diffusion-v1-4** checkpoint. The first run requires access to its model files. To use a downloaded VAE directory containing its configuration and weights, pass **--vae-model /path/to/vae --vae-subfolder ""**. The input is converted to grayscale, duplicated across three channels, resized to 512 × 512, and scaled to [0, 1], following the notebook's preprocessing. Each decoded image uses the notebook's per-image min–max normalization.

The medical command evaluates one image with the selected terminal latent. The source notebook's exploratory multi-sample ranking, aggregation, and compression estimates are outside this single-image experiment. The float path saves each Gaussian draw and uses the cumulative PNDM-style alpha factor in each step. The byte path separately perturbs the selected latent, clips it into [0, 255], and masks the truncated values by modular addition. The same ordered time indices also initialize the logistic maps. Step selection excludes the endpoint that would produce a constant orbit and undefined min–max normalization.

## What the byte round trip means

The modular mask and inverse recover the exact uint8 sequence. In the MNIST adaptation a fixed affine transform maps signed latent values to byte coordinates before perturbation. After unmasking, the receiver uses the stored sum of Gaussian increments and reverses the affine transform. Quantization changes the values, and clipping can discard additional information. The raw notebook-style byte experiment has its own statistics and leaves image reconstruction to the floating-point path.

The demonstrations keep recovery information in memory and report its size separately. They use experiment seeds and parameters to reproduce the transforms. This is an experimental mask without a cryptographic confidentiality or integrity guarantee. Tensor and array sizes describe storage for the measured objects. NPCR and UACI compare the designated reference array to the masked array. Entropy comes from the pooled byte histogram of each run, and the finite sample size limits its interpretation.

## Tests

~~~sh
python -m unittest discover -s tests -v
~~~

The tests verify the float inverse, notebook mask arithmetic, exact byte recovery, expected quantization error, and the VAE training step.

## Add the project to GitHub

Create an empty repository and run these commands from the directory containing **pyproject.toml**.

~~~sh
git init -b main
git add .
git commit -m "Add VAE latent noising and masking experiments"
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
~~~

The project includes the Python source and a sample MNIST run. Input images, downloaded model weights, datasets, and checkpoints are kept outside version control.
