# Lab 4: Cartoon Avatar Generation Based on GAN

[Back to Repository Home](../../README.md) · [Day 2 Lab Guide](../docs/AI-Principles-and-Applications-Lab-Guide-Day2.docx)

Train a MindSpore DCGAN model to generate anime-style cartoon avatars. Prepare the Ascend environment according to the lab guide first; all commands below are executed from the `day2/lab4` directory of this repository.

## 1. Environment Check

```bash
npu-smi info
```
Purpose: Verify that the Ascend 910 NPU is visible.

```bash
curl -I --connect-timeout 10 https://download.mindspore.cn/dataset/Faces/faces.zip
```
Purpose: Verify connectivity to the dataset download URL.

## 2. Prepare Data

```bash
mkdir -p faces
wget -P faces https://download.mindspore.cn/dataset/Faces/faces.zip
```
Purpose: Download the anime avatar dataset (70,171 images of size 96×96).

```bash
unzip -q faces/faces.zip -d faces
ls faces/faces | wc -l
```
Purpose: Extract and verify the dataset; the image count should be 70171.

```bash
rm faces/faces.zip
```
Purpose: Remove the zip archive to save disk space.

## 3. Run the Lab

```bash
export LAB4_EPOCHS=10
```
Purpose: Set the number of training epochs (defaults to 10 if unset).

```bash
python run_lab4gan.py 2>&1 | tee lab4_train.log
```
Purpose: Start training while using `tee` to mirror logs into `lab4_train.log`.

## 4. Inspect Results

```bash
ls -lh outputs/ *.ckpt *.gif
```
Purpose: Check generated outputs (`samples.png`, `epoch_XX.png`, `loss_curve.png`, `losses.csv`, `final.png`, `generator.ckpt`, `discriminator.ckpt`, and `dcgan.gif`).
