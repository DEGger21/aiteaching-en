# Lab 3: Sentiment Classification Based on Recurrent Neural Networks

[Day 1 Overview](../README.md) · [Repository Home](../../README.md)

Build a MindSpore RNN / LSTM model with pretrained GloVe word embeddings to classify the sentiment of IMDB movie reviews.

## 1. Open Lab 3

Run the commands in order in the same [ModelArts](../../modelarts-guide.md) terminal.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab3
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 2. Download the Data

Extract only the two data archives into the current folder. Keep both files compressed alongside the complete [devide_dataset_example.py](devide_dataset_example.py) script.

```bash
wget "https://day1-lab3.obs.cn-southwest-2.myhuaweicloud.com:443/LAB3.zip?AccessKeyId=HSTAHIMOFU0A73N3N2VM&Expires=1797455224&x-obs-security-token=hQpjbi1zb3V0aC0xAQAABb1IU1RBSElNT0ZVMEE3M04zTjJWTYhLSWGSvDbkQ_DaFr0B3oJr5t95MaRNhu_xFwTYA7_mRumgJ2jEc9EfBNgUBiXcGF9DDFRwU63mzzUzvNpr2GiqNQk-wu-bywmi-CyObmwch6n4TgoxKlie_oLXtOvGepTY5PF4XOv3XD381sqMd3Qsy2o9y57Y0ykEr2Sr2k8XSqM1Tz3rC2ncZJx6fJTOcUKYEH_oIsD_vfzlTbi2yZiYGB_vVVW6gNsNHv6G-Re4LxDY9jVJeLIQoRlctOHydOybXbBueyf4Z1IXfVb3Wnacft3xpmbXiuu520x9permN0fJB0tdhTBEMJIU7Gp3avYj_hNdlyUsZT5f1AcT_FXxGOr2nbC8Ww0QLRAkppGM2Iivv5fmPU6jRKRQ1Xek0sPTrjmjIoaUPgS2hjQWBZ_MD7byW9k15zzPHpu2pxQRChr7igs3t7oWERTaxcBccjV53x7-0xSUSkvQ9wteDugeggqeXENupeGFhcqFQHlkMn8yLHYf0CNR9kAFp6DUol-o9VmgGz8L4Y7MHTKH3DoDgDie749fdhcVqUsginNQgx1KbHneFo5bZqmBaOJf1C1olVBSid5XA12rQ4D1VBR4NjT89KMgw5QFcHUNwIWC&Signature=6IsD9KrZQsAibQAMDaAi5azQ5/4%3D" -O LAB3.zip
unzip -jn LAB3.zip '*/aclImdb_v1.tar.gz' '*/glove.6B.zip'
```

This temporary signed link expires on **December 17, 2026, 05:07:04 (Beijing Time)**. If it has expired, ask the instructor for a new link.

## 3. Train and Predict

Run the complete script directly from `lab3/`.

```bash
python ../console.py devide_dataset_example.py
```

The script loads both archives from its own folder and saves the word vectors and best checkpoint in `.mindspore_examples/`. Loading GloVe can take a few minutes.

## 4. Check Results

For each epoch, **TRAIN** shows training loss and **VALID** shows validation loss and accuracy. The script reloads the checkpoint with the lowest validation loss and prints the predicted sentiment for “This film is terrible” under **RESULT**.
