# Lab 3: Sentiment Classification Based on Recurrent Neural Networks

[Back to Repository Home](../../README.md)

Build a MindSpore RNN / LSTM model with pretrained GloVe word embeddings to classify the sentiment of IMDB movie reviews.

## 1. Get Code and Data

Use the complete [devide_dataset_example.py](devide_dataset_example.py) from this repository. It includes data loading, training, validation and prediction.

Start in the directory containing the `aiteaching-en` clone from [Lab 1](../lab1/README.md). Download the IMDB dataset and GloVe word embeddings from OBS.

```bash
wget "https://day1-lab3.obs.cn-southwest-2.myhuaweicloud.com:443/LAB3.zip?AccessKeyId=HSTAHIMOFU0A73N3N2VM&Expires=1797455224&x-obs-security-token=hQpjbi1zb3V0aC0xAQAABb1IU1RBSElNT0ZVMEE3M04zTjJWTYhLSWGSvDbkQ_DaFr0B3oJr5t95MaRNhu_xFwTYA7_mRumgJ2jEc9EfBNgUBiXcGF9DDFRwU63mzzUzvNpr2GiqNQk-wu-bywmi-CyObmwch6n4TgoxKlie_oLXtOvGepTY5PF4XOv3XD381sqMd3Qsy2o9y57Y0ykEr2Sr2k8XSqM1Tz3rC2ncZJx6fJTOcUKYEH_oIsD_vfzlTbi2yZiYGB_vVVW6gNsNHv6G-Re4LxDY9jVJeLIQoRlctOHydOybXbBueyf4Z1IXfVb3Wnacft3xpmbXiuu520x9permN0fJB0tdhTBEMJIU7Gp3avYj_hNdlyUsZT5f1AcT_FXxGOr2nbC8Ww0QLRAkppGM2Iivv5fmPU6jRKRQ1Xek0sPTrjmjIoaUPgS2hjQWBZ_MD7byW9k15zzPHpu2pxQRChr7igs3t7oWERTaxcBccjV53x7-0xSUSkvQ9wteDugeggqeXENupeGFhcqFQHlkMn8yLHYf0CNR9kAFp6DUol-o9VmgGz8L4Y7MHTKH3DoDgDie749fdhcVqUsginNQgx1KbHneFo5bZqmBaOJf1C1olVBSid5XA12rQ4D1VBR4NjT89KMgw5QFcHUNwIWC&Signature=6IsD9KrZQsAibQAMDaAi5azQ5/4%3D" -O LAB3.zip
```

Extract the resources and skip the older script bundled with the data.

```bash
unzip LAB3.zip -x '*/devide_dataset.py'
```

This temporary signed link expires on **December 17, 2026, 05:07:04 (Beijing Time)**. If it has expired, ask the instructor for a new link.

## 2. Run the Complete Script

Use the MindSpore environment from the [ModelArts NPU Rental Guide](../../modelarts-guide.md). Keep `aclImdb_v1.tar.gz` and `glove.6B.zip` compressed. Copy the complete script next to both files and launch it with the [Day 1 terminal display](../run.py).

```bash
DAY1="$PWD/aiteaching-en/day1"
cp "$DAY1/lab3/devide_dataset_example.py" LAB3/
python "$DAY1/run.py" LAB3/devide_dataset_example.py
```

The script finds both archives relative to its own location. You can use any folder name or location by adjusting `LAB3/` in both commands. The extracted word vectors and best checkpoint are stored in `.mindspore_examples/` inside that folder. To see the original output, run `python LAB3/devide_dataset_example.py`.

## 3. Check Results

Loading GloVe can take a few minutes. For each epoch, **TRAIN** shows training loss and **VALID** shows validation loss and accuracy. The script reloads the checkpoint with the lowest validation loss and prints the predicted sentiment for “This film is terrible” under **RESULT**.
