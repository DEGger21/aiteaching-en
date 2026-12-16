# Lab 3: Sentiment Classification Based on Recurrent Neural Networks

[Back to Repository Home](../../README.md)

Build a MindSpore RNN / LSTM model with pretrained GloVe word embeddings to classify the sentiment of IMDB movie reviews.

## 1. Get Code and Data

The complete lab code, IMDB dataset, and GloVe word embeddings are provided via OBS. Run the following command in the lab server terminal to download the resource bundle:

```bash
wget "https://day1-lab3.obs.cn-southwest-2.myhuaweicloud.com:443/LAB3.zip?AccessKeyId=HSTAHIMOFU0A73N3N2VM&Expires=1797455224&x-obs-security-token=hQpjbi1zb3V0aC0xAQAABb1IU1RBSElNT0ZVMEE3M04zTjJWTYhLSWGSvDbkQ_DaFr0B3oJr5t95MaRNhu_xFwTYA7_mRumgJ2jEc9EfBNgUBiXcGF9DDFRwU63mzzUzvNpr2GiqNQk-wu-bywmi-CyObmwch6n4TgoxKlie_oLXtOvGepTY5PF4XOv3XD381sqMd3Qsy2o9y57Y0ykEr2Sr2k8XSqM1Tz3rC2ncZJx6fJTOcUKYEH_oIsD_vfzlTbi2yZiYGB_vVVW6gNsNHv6G-Re4LxDY9jVJeLIQoRlctOHydOybXbBueyf4Z1IXfVb3Wnacft3xpmbXiuu520x9permN0fJB0tdhTBEMJIU7Gp3avYj_hNdlyUsZT5f1AcT_FXxGOr2nbC8Ww0QLRAkppGM2Iivv5fmPU6jRKRQ1Xek0sPTrjmjIoaUPgS2hjQWBZ_MD7byW9k15zzPHpu2pxQRChr7igs3t7oWERTaxcBccjV53x7-0xSUSkvQ9wteDugeggqeXENupeGFhcqFQHlkMn8yLHYf0CNR9kAFp6DUol-o9VmgGz8L4Y7MHTKH3DoDgDie749fdhcVqUsginNQgx1KbHneFo5bZqmBaOJf1C1olVBSid5XA12rQ4D1VBR4NjT89KMgw5QFcHUNwIWC&Signature=6IsD9KrZQsAibQAMDaAi5azQ5/4%3D" -O LAB3.zip
```

Unzip after downloading:

```bash
unzip LAB3.zip
```

This temporary signed link expires on **December 17, 2026, 05:07:04 (Beijing Time)**. If it has expired, ask the instructor for a new link.

## 2. Organize the Lab Directory

Rename the extracted folder containing `devide_dataset.py` and the dataset files to **`Rnn`** and place it under **`/home/ma-user/work/`** so that the final path is exactly:

```text
/home/ma-user/work/Rnn/
```

For historical reasons, data and cache paths in the script are hardcoded to `/home/ma-user/work/Rnn`. Keep the directory capitalization exact, and make sure `devide_dataset.py`, `aclImdb_v1.tar.gz`, and `glove.6B.zip` sit directly inside that directory without an extra nested folder.

## 3. Run the Lab

Configure the environment according to the [ModelArts NPU Rental Guide](../../modelarts-guide.md), then choose either of the following methods to run the experiment.

### Option 1: Fill in the Blanks Manually

`devide_dataset.py` in the downloaded archive is an exercise template containing `your code here` placeholders. Complete those sections by following the lab guide, then run:

```bash
cd /home/ma-user/work/Rnn
python devide_dataset.py
```

### Option 2: Use the Completed Reference Script

The reference script [devide_dataset_example.py](devide_dataset_example.py) in this repository is already complete and ready to run. Copy it or upload it via JupyterLab into `/home/ma-user/work/Rnn/`, then execute it.

If this repository is cloned at `/home/ma-user/work/aiteaching-en`, run:

```bash
cp /home/ma-user/work/aiteaching-en/day1/lab3/devide_dataset_example.py /home/ma-user/work/Rnn/
cd /home/ma-user/work/Rnn
python devide_dataset_example.py
```

Adjust the source path in the `cp` command if you cloned the repository elsewhere. Because the example script uses a separate filename, it can coexist alongside the template `devide_dataset.py` in the same directory.
