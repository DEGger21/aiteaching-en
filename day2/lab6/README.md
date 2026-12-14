# Lab 6: DeepSeek Large Language Model Fine-Tuning

[Back to Repository Home](../../README.md) · [Day 2 Lab Guide](../docs/AI-Principles-and-Applications-Lab-Guide-Day2.docx)

Fine-tune `DeepSeek-R1-Distill-Qwen-1.5B` with LoRA using MindSpore + MindNLP. Expected training time is approximately 33–35 minutes (3 epochs / 1,398 steps).

Before running, confirm that Lab 4 has finished: a single 32 GB HBM Ascend NPU can run only one MindSpore job at a time.

All steps below are executed directly in the lab server terminal—no local machine actions are needed.

## 1. Clone the MindSpore Conda Environment

> The image's built-in `/home/ma-user/anaconda3/envs/MindSpore` environment already contains the **Ascend build** of MindSpore 2.4.0. Clone an isolated copy (~4 GB, takes a few minutes).

```bash
/home/ma-user/anaconda3/bin/conda create -y -p /home/ma-user/work/envs/exp6 --clone /home/ma-user/anaconda3/envs/MindSpore
```

## 2. Install Dependencies

> Install MindNLP and all required packages into the cloned environment. Run the following commands sequentially in the **same terminal session** (the shell variables defined first are reused below).

Enter the lab directory (all subsequent steps run here):

```bash
cd /home/ma-user/work/aiteaching-en/day2/lab6
```

Define shell variables: `ENV` = pip inside the cloned environment, `NJU` = Nanjing University PyPI mirror flags (used for packages missing from the internal mirror):

```bash
ENV=/home/ma-user/work/envs/exp6/bin/pip
```

```bash
NJU="-i https://mirrors.nju.edu.cn/pypi/web/simple --trusted-host mirrors.nju.edu.cn"
```

Install MindNLP 0.4.1. **Do NOT omit `--no-deps`**—a bare install pulls 0.5.x and overwrites Ascend MindSpore with CPU MindSpore 2.9.0. Because the private mirror does not host this package, `$NJU` is required:

```bash
$ENV install --no-deps mindnlp==0.4.1 $NJU
```

Install 4 hidden runtime dependencies of MindNLP 0.4.1 (omitting any causes an import error; they are not fully listed in the official docs):

```bash
$ENV install addict evaluate pyctcdecode "pytest==7.2.0" $NJU
```

Install dataset and tokenization dependencies:

```bash
$ENV install "datasets==3.5.0" "tokenizers==0.19.1" pyyaml tqdm regex sentencepiece sympy tornado attrs decorator cloudpickle ml-dtypes
```

Verify the installation (printing `OK` confirms the environment is ready):

```bash
/home/ma-user/work/envs/exp6/bin/python -c "import mindspore, mindnlp; print('OK')"
```

## 3. Prepare the Dataset

> Extract the *Empresses in the Palace* (Zhen Huan) Chinese dialogue dataset and copy files into the locations expected by the script.

Extract the archive (creates the `dataset/` directory):

```bash
unzip -o dataset.zip
```

Copy the dialogue dataset to the current directory (the script reads `./huanhuan.json`):

```bash
cp dataset/huanhuan.json .
```

Copy the preset LoRA adapter (MindNLP 0.4.1 reads `adapter_model.ckpt` inside it):

```bash
cp -r dataset/peftmodel_0 .
```

## 4. Download the DeepSeek Base Model

> Download the 6 files of `DeepSeek-R1-Distill-Qwen-1.5B` (~3.3 GB total) from the official ModelScope repository via proxy.

Define the base URL template:

```bash
BASE="https://modelscope.cn/api/v1/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/repo?Revision=master&FilePath="
```

Create and enter the model directory:

```bash
mkdir -p model/DeepSeek-R1-Distill-Qwen-1.5B
```

```bash
cd model/DeepSeek-R1-Distill-Qwen-1.5B
```

Download all 6 files in a loop. Be sure to pass `-o "$f"` to set each output filename—using `curl -O` would include the URL query string in the filename:

```bash
for f in model.safetensors tokenizer.json tokenizer_config.json config.json generation_config.json configuration.json; do curl -s -f -x http://127.0.0.1:9999 -kL -o "$f" "${BASE}${f}"; done
```

Verify model integrity—the SHA-256 hash must match **exactly**:
`58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945`

```bash
sha256sum model.safetensors
```

Return to the lab directory:

```bash
cd ../..
```

## 5. Launch Training

> Start LoRA fine-tuning in the background; total duration is roughly **32–38 minutes** (1,398 steps, depending on server load).

Load Ascend CANN environment variables (**mandatory**, otherwise training fails with `Initialize GE failed`):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

Start training in the background and log output to `lab6_train.log` (`nohup ... &` keeps training running if the terminal closes). The very first step pauses for ~66 seconds for online computation graph compilation—**do not press Ctrl+C**:

```bash
nohup /home/ma-user/work/envs/exp6/bin/python -u run_lora_local.py > lab6_train.log 2>&1 &
```

Monitor training logs in real time (loss drops from ~5.17 down to ~2.2; press **Ctrl+C** to stop tailing without interrupting training):

```bash
tail -f lab6_train.log
```

## 6. Monitor and Inspect Results

> You can run these commands **while training is in progress** or in a separate terminal.

Check NPU utilization (normally ~19.5 GB HBM used with active AICore load):

```bash
npu-smi info
```

Follow training progress live:

```bash
tail -f /home/ma-user/work/aiteaching-en/day2/lab6/lab6_train.log
```

**After training completes**, inspect the final lines of the log:

```bash
tail -n 15 /home/ma-user/work/aiteaching-en/day2/lab6/lab6_train.log
```

Three indicators of a successful run:

1. `train_loss: ~3.38` (average loss over the full training run)
2. `Assistant: 我是甄嬛，家父是大理寺少卿甄远道。` (after fine-tuning on the Chinese persona dataset, the model responds to `"你是谁"` / *"Who are you?"* in Zhen Huan's persona: *"I am Zhen Huan; my father is Zhen Yuandao, Vice Minister of the Court of Judicial Review."*)
3. Saved LoRA weights exist under: `ls output/DeepSeek_423/checkpoint-1000/`

## 7. Important Notes

1. Never run a bare `pip install mindnlp`.
2. Never run `conda env create -f mindspore.yaml` on the server (that YAML installs generic MindSpore 2.5.0 rather than the Ascend build).
3. Do not run Lab 4 and Lab 6 concurrently (single-card HBM limit).
4. A ~1-minute pause on the first step is normal graph compilation—do not press Ctrl+C.
5. The proxy `127.0.0.1:9999` can occasionally experience transient errors during download; simply retry the download command if that happens.
