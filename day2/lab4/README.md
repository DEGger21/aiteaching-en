# Lab 4 · Cartoon avatar generation with DCGAN

[Day 2 overview](../README.md) · [Course home](../../README.md)

Train a generator to create avatars and a discriminator to distinguish generated images from the training data. Use the default MindSpore environment on [ModelArts](../../modelarts-guide.md).

## 1. Open Lab 4 and prepare the data

```bash
cd /home/ma-user/work/aiteaching-en/day2/lab4
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python ../prepare_data.py
```

The first run downloads the [MindSpore Faces archive](https://download.mindspore.cn/dataset/Faces/faces.zip) and checks its SHA-256 digest before extraction. **READY** confirms 70,171 images in `faces/faces/`. Later runs reuse that folder.

## 2. Train for 10 epochs

```bash
python ../console.py run_lab4gan.py
```

The default is 10 epochs of 549 batches each. If you previously set `LAB4_EPOCHS`, run `unset LAB4_EPOCHS` to restore that default. The first step and the smaller last batch can each trigger graph compilation.

**TRAIN** shows the actual batch number and the two current losses. The script reports the first batch, every 100 batches thereafter and the final batch. **G** is the generator and **D** is the discriminator. **EPOCH** reports the last batch. After training, **MEANS** uses every batch in `outputs/losses.csv`.

## 3. Inspect the generated images

In a true-color terminal, each face takes **16 columns and 8 rows** by default. To try a smaller size on the saved images without training again, run this from `lab4/`.

```bash
python ../console.py --preview-only --preview-width 12
```

To use that size at the end of a new training run, put the option before the script name.

```bash
python ../console.py --preview-width 12 run_lab4gan.py
```

Use `--preview-width 0` to hide the thumbnails and keep the file paths. The console accepts 8 to 64 columns per face, rounds down to an even width and shrinks the previews to fit narrow terminals. The saved PNGs and GIF keep their original resolution.

Open the files in the ModelArts file browser to compare face structure, edge sharpness and diversity across the grids. Each grid uses fresh random noise. The two losses help explain how the networks interact, but neither directly measures image quality.

| Output | What it shows |
| --- | --- |
| `outputs/samples.png` | A batch of real training images |
| `outputs/epoch_01.png` through `outputs/epoch_10.png` | 24 generated faces after each epoch |
| `dcgan.gif` | The image grids in training order |
| `outputs/loss_curve.png` and `outputs/losses.csv` | Both losses for every training step |
| `generator.ckpt` and `discriminator.ckpt` | The latest saved network weights |
| `outputs/final.png` | A new grid generated after reloading the saved generator |

The next run writes to the same paths. Copy any results you want to keep before starting again.
