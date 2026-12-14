# Lab 5: Language Translation Application Based on Transformer

[Back to Repository Home](../../README.md) · [Day 2 Lab Guide](../docs/AI-Principles-and-Applications-Lab-Guide-Day2.docx)

> This version was verified end-to-end from scratch on 2026-10-24 on a Huawei Cloud ModelArts **CN Southwest-Guiyang1 (`西南-贵阳一`)** instance (image `mindspore_2.4.0-cann_8.0.rc3-py_3.9-euler_2.10.10-aarch64-snt9b`, Ascend 910B4), with training, validation, inference, and BLEU evaluation all passing.
>
> Sole difference from the original README: **Section 2.3 adds a `pyctcdecode` installation command** (the internal pip mirror lacks this package, which otherwise causes `No matching distribution found for pyctcdecode`). All other commands remain identical. Additions/notes are marked with `[Verified Note]`.

Build and train a MindSpore Transformer model on Ascend NPU for German-to-English machine translation on the Multi30K dataset. Follow the steps below to create the Notebook, configure the environment, and run training, validation, and translation inference.

## 1. Create a Huawei Cloud Notebook

Create a Notebook in the **CN Southwest-Guiyang1 (`西南-贵阳一`)** region on Huawei Cloud ModelArts. Sign in to the console, open the Notebook page, click **Create**, and apply the following settings:

| Configuration | Specification |
| --- | --- |
| Region | CN Southwest-Guiyang1 (`西南-贵阳一`) |
| Image | `mindspore_2.4.0-cann_8.0.rc3-py_3.9-euler_2.10.10-aarch64-snt9b` |
| Instance Flavor | `Ascend: 1*ascend-snt9b1\|ARM: 24 vCPUs 192GB` |
| Storage | Minimum 50 GB |

After the instance starts, open a JupyterLab Terminal or connect via SSH, and use the image's default **MindSpore Python environment**.

The image comes preinstalled with MindSpore 2.4.0; this lab uses the verified MindSpore 2.5.0 + MindNLP 0.4.1 combination, so upgrade first as shown below.

## 2. Configure MindSpore and MindNLP

### 2.1 Verify Python Interpreter, Architecture, and Ascend NPU

```bash
cd /home/ma-user/work
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python --version
which python
python -m pip --version
uname -m
npu-smi info
```

Verified output: Python 3.9.10, default Python path `/home/ma-user/anaconda3/envs/MindSpore/bin/python`, `aarch64`, and `npu-smi info` showing 910B4.

### 2.2 Download, Verify, and Install MindSpore 2.5.0

```bash
cd /home/ma-user/work
env -u no_proxy -u NO_PROXY wget --timeout=30 --tries=3 \
  https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.5.0/MindSpore/unified/aarch64/mindspore-2.5.0-cp39-cp39-linux_aarch64.whl \
  -O mindspore-2.5.0-cp39-cp39-linux_aarch64.whl
```

Verify the wheel SHA-256 checksum; `&&` ensures installation runs only if verification succeeds:

```bash
printf '%s\n' 'd484b1386289b4f4c05711da8edf2c438b0000f774e6bb3d1930f78d36a3a96e  mindspore-2.5.0-cp39-cp39-linux_aarch64.whl' | sha256sum -c - &&
python -m pip install --upgrade ./mindspore-2.5.0-cp39-cp39-linux_aarch64.whl
```

Run an Ascend computation self-check:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -c "import mindspore as ms; print('MindSpore:', ms.__version__); ms.set_device('Ascend'); ms.run_check()"
```

Confirm that the version is `2.5.0` and the output includes `MindSpore has been installed on platform [Ascend] successfully!` before proceeding. (The NumPy `smallest subnormal` UserWarning during self-check is harmless and can be ignored.)

### 2.3 Pin Key Dependencies and Install MindNLP from Source

```bash
python -m pip install \
  "numpy==1.23.0" \
  "datasets==2.18.0" \
  "evaluate==0.4.6" \
  "tokenizers==0.19.1"
```

[Verified Note] After the step above, pip may print dependency conflict warnings (`transformers 4.38.2 requires tokenizers<0.19`, `mindformers 1.3.0 requires tokenizers==0.15.0`). This is expected (only MindNLP is used in this lab) and does not affect subsequent steps.

[Verified Note] **Preinstall `pyctcdecode` from public PyPI before running the build script.** The ModelArts internal pip mirror (`pip.modelarts.private.com`) does not host `pyctcdecode`, which MindNLP 0.4.1 requires; otherwise `build_and_reinstall.sh` fails at the final step with `No matching distribution found for pyctcdecode`. Because the server has an HTTP proxy configured, pointing to public PyPI works directly:

```bash
python -m pip install -i https://pypi.org/simple pyctcdecode
```

Clone the specified repository under `work`, check out the verified commit, and install:

```bash
cd /home/ma-user/work
git clone https://gitee.com/wuzhenqing/mindnlp.git
cd mindnlp
git checkout dcb393b29c441c4ee04d5ec077b9cbd2531f98b3
bash scripts/build_and_reinstall.sh
cd /home/ma-user/work
python -m pip show mindspore mindnlp
```

Verify that MindSpore is `2.5.0` and MindNLP is `0.4.1`.

If `/home/ma-user/work/mindnlp` already exists and is installed at the commit above, simply verify the versions and continue without cloning again.

## 3. Get Code and Data

```bash
cd /home/ma-user/work
git clone https://gitcode.com/HIT1920/aiteaching-en.git
cd /home/ma-user/work/aiteaching-en/day2/lab5
```

Directory structure:

```text
day2/lab5/
├── README.md
├── .gitignore
├── mindspore_transformer.py
├── mindspore_transformer_application_npu.py
├── infer_transformer_npu.py
├── pytorch_transformer.py
└── Multi30K/
    ├── train/
    │   ├── train.de
    │   └── train.en
    ├── valid/
    │   ├── val.de
    │   └── val.en
    └── test/
        ├── test2016.de
        ├── test2016.en
        └── test2016.fr
```

**The Multi30K dataset is already included in this directory.** The NPU script uses paired German (`.de`) and English (`.en`) files. You must execute from `day2/lab5` so that the model definitions can be imported and `./Multi30K/` can be found.

Install NLTK and tqdm required by this lab:

```bash
python -m pip install "nltk==3.9.1" tqdm
python -m pip show mindspore numpy nltk tqdm
```

## 4. Run the Lab: Training, Validation, and Inference

Run in the configured default MindSpore environment:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /home/ma-user/work/aiteaching-en/day2/lab5
python mindspore_transformer_application_npu.py
```

This single entry point executes the full pipeline in order:

1. Loads Multi30K and builds source/target vocabularies.
2. Trains from random initialization for **10 epochs**, 226 batches per epoch (**2,260 training batches** total).
3. Computes validation loss each epoch and saves the checkpoint with the lowest validation loss to `transformer.ckpt` in the current directory.
4. Instantiates a fresh model, reloads the trained checkpoint, and prints a German-to-English translation sample.
5. Computes BLEU over the **first 10 test samples** and prints `BLEU score = ...`.

Default hyperparameters: `batch_size=128`, `max_len=32`, `d_model=512`, `d_ff=2048`, 6 encoder layers, 6 decoder layers, 8 attention heads, and Adam with learning rate `0.0001`.

To save logs simultaneously, replace the Python launch command with:

```bash
set -o pipefail
python -u mindspore_transformer_application_npu.py 2>&1 | tee train.log
```

[Verified Note] When running over SSH and wishing to keep training alive if disconnected, launch in the background with `nohup` (be sure to redirect stdin as well so the SSH session does not hang):

```bash
cd /home/ma-user/work/aiteaching-en/day2/lab5
nohup bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && python -u mindspore_transformer_application_npu.py > train.log 2>&1' < /dev/null > /dev/null 2>&1 &
tail -f train.log   # Follow progress; press Ctrl-C to exit without stopping training
```

Wait for all steps to finish before launching other labs. The first `GRAPH_MODE` training and token-by-token inference incur graph compilation overhead; judge completion by the final BLEU output and clean process exit. Total runtime is about 20 minutes.

## 5. Standalone Inference with a Saved Checkpoint

### 5.1 Use Default Checkpoint and Test Sample

After training finishes, run in the same environment:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /home/ma-user/work/aiteaching-en/day2/lab5
python infer_transformer_npu.py
```

By default, the script loads `transformer.ckpt` and `Multi30K/` from its own directory, translates the first German test sentence, and outputs `Source: ...` and `Translation: ...`.

### 5.2 Specify Custom Checkpoint and German Sentence

```bash
python infer_transformer_npu.py \
  --checkpoint ./transformer.ckpt \
  --sentence "Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt."
```

| Argument | Default & Meaning |
| --- | --- |
| `--checkpoint` | `transformer.ckpt` in the script directory, or a path to another checkpoint file. |
| `--data-dir` | `Multi30K` in the script directory, used to rebuild the exact training vocabularies. |
| `--sentence` | German sentence to translate; defaults to the first test sample if omitted. |
| `--max-len` | Default `32`; controls input length and max generation steps (allowed range: 3–100). |
| `--mode` | Default `pynative` (best for single-sentence inference); optionally `graph` (slower initial compilation). |

**Keep the original `Multi30K/train/train.de` and `train.en` used during training.** The checkpoint must also match this lab's original 512-dim, 6-layer, 8-head Transformer architecture.

## 6. Inspect Results

On normal completion you will see `src = ...`, `trg = ...`, `predicted trg = ...`, and `BLEU score = ...`. The checkpoint file is saved automatically by training:

```bash
ls -lh transformer.ckpt
```

Reference end-to-end verification results (2026-10-24 on ModelArts CN Southwest-Guiyang1, Ascend 910B4):

| Check | Verified Result |
| --- | --- |
| Training & per-epoch validation | All 10 epochs / 2,260 training batches completed |
| Final epoch training loss | 0.83 |
| Final epoch validation loss | 1.64 |
| Checkpoint save & reload | Succeeded (`transformer.ckpt`, ~207 MB) |
| Translation sample (training script) | `a man in an orange hat <unk> something .` |
| Standalone inference 5.1 / 5.2 | Both printed `Source:` / `Translation:` (vocab: de=7882, en=5898) |
| BLEU | 42.49 (computed on the first 10 test samples only) |
| Process state | Exited cleanly with no lingering processes |

These numbers come from a reference run and may vary slightly with random initialization or runtime environment. Note that BLEU is not a classification accuracy metric, and this 10-sample score should not be interpreted as the full test-set score.

## 7. Troubleshooting

| Symptom | Resolution |
| --- | --- |
| `No matching distribution found for mindspore==2.5.0` | Download and verify the official Python 3.9 / aarch64 wheel as described in Section 2. |
| Direct download timeout for official wheel | Check proxy settings; unset `no_proxy` / `NO_PROXY` for the download command only (`env -u no_proxy -u NO_PROXY ...`). |
| `No matching distribution found for pyctcdecode` [Verified Note] | Missing on the internal pip mirror. Run `python -m pip install -i https://pypi.org/simple pyctcdecode`, then run (or re-run) `build_and_reinstall.sh`. |
| `tokenizers` version conflict warnings with `transformers`/`mindformers` [Verified Note] | Expected warning; neither package is used in this lab and it can be ignored. |
| Cannot find `mindspore_transformer` or `Multi30K` | Ensure your working directory is `/home/ma-user/work/aiteaching-en/day2/lab5`. |
| Standalone inference reports missing checkpoint | Run the training script first to produce `transformer.ckpt`, or pass an existing checkpoint via `--checkpoint`. |
| Standalone inference reports vocabulary or weight mismatch | Use the original training corpus and matching model architecture, and point `--data-dir` to the right directory. |
| No loss/translation output for a while on first run | Initial graph compilation takes time; check the log, `npu-smi info`, and process status, and wait for BLEU output and clean exit. |
| SSH session hangs after launching training with `nohup` [Verified Note] | Redirect standard input as well: `< /dev/null`. |
