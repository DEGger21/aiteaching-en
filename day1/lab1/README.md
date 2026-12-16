# Lab 1: Oracle Bone Script Recognition Based on Convolutional Neural Networks

[Day 1 Overview](../README.md) · [Repository Home](../../README.md)

Train and evaluate a LeNet-based oracle bone script classifier on the Oracle-MNIST dataset using MindSpore.

## 1. Open Lab 1

Run the commands in order in the same [ModelArts](../../modelarts-guide.md) terminal.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
python -m pip install tqdm
```

## 2. Train and Evaluate

The `oracle-mnist-master` folder already contains the training script and the Oracle-MNIST dataset. Run the script from that folder so it can read `./oracle/`.

```bash
cd oracle-mnist-master
python ../../console.py train_mindspore.py
```

LeNet trains on Ascend device 0 for 15 epochs with a batch size of 64. The first step may take a while to compile.

## 3. Check Results

**TRAIN** shows the current epoch, step, batch loss and running mean loss. **EVAL** shows test accuracy and the change from the previous epoch in percentage points (pp). Watch how test accuracy changes as mean training loss falls.

After `model.fit completed`, the summary shows how many test images were classified correctly, how many were missed and which epoch had the highest test accuracy. **CHANGE** compares the first and last evaluated epochs. **DONE** shows elapsed time.

For a short demonstration, press **Ctrl+C** after an **EVAL** line. The summary uses completed evaluations only.

## ModelArts Environment

| Configuration | Specification |
| --- | --- |
| Region | CN Southwest-Guiyang1 (`西南-贵阳一`) |
| Image | `mindspore_2.4.0-cann_8.0.rc3-py_3.9-euler_2.10.10-aarch64-snt9b` |
| Instance Flavor | `Ascend: 1*ascend-snt9b1\|ARM: 24 vCPUs 192GB` |
| Storage | Minimum 5 GB |
