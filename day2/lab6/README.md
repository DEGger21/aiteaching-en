# Lab 6 · Fine-tuning DeepSeek with LoRA

[Day 2 overview](../README.md) · [Course home](../../README.md)

Fine-tune DeepSeek-R1-Distill-Qwen-1.5B on Chinese dialogue from *Empresses in the Palace*. LoRA updates a small set of adapter parameters while keeping the base weights frozen. Start after Lab 5 releases the NPU.

## 1. Open Lab 6 and prepare its environment

Use the default MindSpore terminal on the [course ModelArts image](../../modelarts-guide.md).

```bash
cd /home/ma-user/work/aiteaching-en/day2/lab6
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash setup.sh
```

[setup.sh](setup.sh) reuses the Ascend build of MindSpore in a dedicated Python environment under `/home/ma-user/work/envs/exp6`. It installs MindNLP 0.4.1 and its dependencies there, then checks the required imports. Installing these packages directly in the shared environment can break the other labs. The file `mindspore.yaml` describes a different environment and is unnecessary for this workflow.

## 2. Prepare the dialogue data and base model

```bash
python ../prepare_data.py
```

The helper extracts `huanhuan.json` and `peftmodel_0/` from the included `dataset.zip`. It then downloads the six [DeepSeek model and tokenizer files](https://modelscope.cn/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) from ModelScope into `model/DeepSeek-R1-Distill-Qwen-1.5B/`. The model weights are about 3.3 GiB. The helper verifies each SHA-256 digest and reuses matching files. If the transfer stops, repeat the command.

## 3. Fine-tune for 3 epochs

```bash
/home/ma-user/work/envs/exp6/bin/python ../console.py run_lora_local.py
```

The first optimizer step includes compilation. **WAIT** tracks the time spent in that stage. The script uses a batch size of 4 and accumulates gradients over 2 batches per optimizer step.

If you see **BUSY**, wait for the other job to finish. If training stops with **EL0004** or **Malloc device memory failed**, run `npu-smi info` to check which processes still hold NPU memory. When the card is idle, repeat the command in Step 3. You can reuse the environment, dataset and base model.

| Terminal label | What it shows |
| --- | --- |
| **EXAMPLE** | A training example from the 3,729 dialogue records. |
| **LORA** | Trainable parameters as a fraction of the whole model. |
| **TRAIN** | The actual optimizer step and the total reported by MindNLP. |
| **UPDATE** | Loss over the latest logging interval, learning rate and fractional epoch. A new interval is reported every 10 optimizer steps. |
| **MEAN** | Mean training loss for the full run. This script has no held-out validation score. |
| **PROMPT** and **REPLY** | The question “你是谁” (“Who are you?”) and the generated answer after training. |
| **ADAPTER** | The adapter files saved during this run. |

Read the actual answer and compare its wording and persona with the dialogue examples. A single generated reply illustrates model behavior on one prompt. It cannot establish overall response quality.

## 4. Inspect saved adapters

The training script saves at intervals of 1,000 optimizer steps under `output/DeepSeek_423/`. The example reply uses the model in memory at the end of training. An earlier checkpoint can produce a different reply.

```bash
ls -lh output/DeepSeek_423/checkpoint-*/adapter_model/
```

For a long run over SSH, you can use the following command **instead of** the foreground command in Step 3. It saves plain-text progress to a log.

```bash
nohup /home/ma-user/work/envs/exp6/bin/python -u ../console.py run_lora_local.py >> lab6_train.log 2>&1 < /dev/null &
tail -f lab6_train.log
```

Here, **Ctrl+C** stops `tail`. Training continues in the background. Wait for **DONE** before starting another lab.
