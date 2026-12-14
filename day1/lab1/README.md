# Lab 1: Oracle Bone Script Recognition Based on Convolutional Neural Networks

[Back to Repository Home](../../README.md) · [Day 1 Lab Guide](../docs/AI-Principles-and-Applications-Lab-Guide-Day1.docx)

Train and evaluate a LeNet-based oracle bone script classifier on the Oracle-MNIST dataset using MindSpore.

## 1. Environment Setup

Create a Huawei Cloud ModelArts Notebook following the Day 1 Lab Guide and use the preinstalled MindSpore Python environment:

| Configuration | Specification |
| --- | --- |
| Region | CN Southwest-Guiyang1 (`西南-贵阳一`) |
| Image | `mindspore_2.4.0-cann_8.0.rc3-py_3.9-euler_2.10.10-aarch64-snt9b` |
| Instance Flavor | `Ascend: 1*ascend-snt9b1\|ARM: 24 vCPUs 192GB` |
| Storage | Minimum 5 GB |

Open the JupyterLab Terminal, verify that the Ascend NPU is visible, and install missing dependencies:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
python -m pip install tqdm
```

## 2. Get Code and Data

```bash
cd /home/ma-user/work
git clone https://gitcode.com/HIT1920/aiteaching-en.git
cd /home/ma-user/work/aiteaching-en/day1/lab1/oracle-mnist-master
```

If you have already cloned the repository, navigate directly to the directory shown in the last command. Both `train_mindspore.py` and the `oracle/` dataset are already included in this repository—no separate download or extraction is required.

## 3. Run the Lab

Inside the `oracle-mnist-master` directory, run:

```bash
python train_mindspore.py
```

The script runs on Ascend device 0, trains for 15 epochs with a batch size of 64 by default, and evaluates on the test set. Keep your current working directory unchanged so the script can load data from `./oracle/`.

## 4. Check Results

The terminal prints data loading status, training progress, loss, and evaluation accuracy. Seeing `model.fit completed` indicates the run has finished. The first training run requires computation graph compilation, so please wait patiently for progress logs to appear.
