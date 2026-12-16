# Lab 1: Oracle Bone Script Recognition Based on Convolutional Neural Networks

[Back to Repository Home](../../README.md)

Train and evaluate a LeNet-based oracle bone script classifier on the Oracle-MNIST dataset using MindSpore.

## 1. Environment Setup

Create a Huawei Cloud ModelArts Notebook following the [ModelArts NPU Rental Guide](../../modelarts-guide.md) and use the preinstalled MindSpore Python environment:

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

From `oracle-mnist-master`, start the experiment with the [Day 1 terminal display](../run.py).

```bash
python ../../run.py train_mindspore.py
```

The script runs on Ascend device 0, trains for 15 epochs with a batch size of 64 by default, and evaluates on the test set. Keep your current working directory unchanged so the script can load data from `./oracle/`.

## 4. Check Results

The first step may take a while to compile. **TRAIN** shows the current epoch, step and batch loss. **EVAL** reports the accuracy for that epoch. Wait for `model.fit completed` and **DONE**.

The display uses only the Python standard library. Set `NO_COLOR=1` to disable colors or run `python train_mindspore.py` to see the original output.
