# Lab 5 · German-to-English translation with a Transformer

[Day 2 overview](../README.md) · [Course home](../../README.md)

Train a Transformer on Multi30K, select a checkpoint by validation loss and translate German sentences into English. Use the default MindSpore terminal on the [course ModelArts image](../../modelarts-guide.md) with Ascend 910B4, Python 3.9 and MindSpore 2.4.0.

## 1. Open Lab 5 and check the data

```bash
cd /home/ma-user/work/aiteaching-en/day2/lab5
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python ../prepare_data.py
```

This checks the German and English files in `Multi30K/`. The repository already includes 29,000 training pairs, 1,014 validation pairs and 1,000 test pairs. Keep the original training files for inference because the script rebuilds both vocabularies from them.

The course image includes NLTK and tqdm. If either import fails, run `python -m pip install "nltk==3.9.1" tqdm`. The Transformer uses MindSpore directly. You can skip MindNLP installation and keep the default MindSpore version.

## 2. Train, validate and translate

```bash
python ../console.py mindspore_transformer_application_npu.py
```

Training starts from random weights and runs for **7 epochs**. Each epoch has 226 training batches and 8 validation batches, for a total of 1,582 training steps. The model has 6 encoder layers, 6 decoder layers and 8 attention heads. It uses 512-dimensional embeddings, a feed-forward size of 2,048, a batch size of 128 and Adam with a learning rate of 0.0001.

| Terminal label | How to read it |
| --- | --- |
| **WAIT** | Ascend compiles training and validation graphs. After training, the script loads the best weights and switches to PyNative for translation. |
| **TRAIN** and **VALID** | Running mean loss for the current training or validation pass. |
| **EPOCH** | Completed training and validation losses. A negative change means validation loss fell. |
| **BEST** | The lowest validation loss. The script saves `transformer.ckpt` using full precision. The displayed values can tie after rounding. |
| **GERMAN**, **REF** and **ENGLISH** | Source sentence, human reference and model output after reloading the saved checkpoint. |
| **TEST** | The number of test sentences translated so far and elapsed translation time. |
| **BLEU** | Translation overlap with the references for the **first 10 test sentences**. This is a small sample. BLEU is not classification accuracy. |

Let the script finish to see the translation, BLEU and **DONE**. A new run can overwrite `transformer.ckpt`.

## 3. Repeat the BLEU evaluation without retraining

If you already have `transformer.ckpt`, run this from `lab5/` to repeat the example translation and the same ten-sentence evaluation. It leaves the checkpoint unchanged.

```bash
python ../console.py mindspore_transformer_application_npu.py --eval-only
```

The decoder input grows by one token at a time. PyNative avoids compiling a separate graph for each input length. Both the full run and the evaluation-only command use the same greedy decoding and BLEU calculation.

## 4. Translate another sentence without retraining

After training finishes, stay in `lab5/` and run the standalone inference script.

```bash
python ../console.py infer_transformer_npu.py
```

It loads `transformer.ckpt` and translates the first German test sentence. To try a different sentence, use the same command with `--sentence`.

```bash
python ../console.py infer_transformer_npu.py --sentence "Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt."
```

| Optional argument | Default |
| --- | --- |
| `--checkpoint` | `transformer.ckpt` next to the script |
| `--data-dir` | `Multi30K/` next to the script |
| `--max-len` | 32 tokens, with a supported range of 3 to 100 |
| `--mode` | `pynative` for single-sentence inference. Use `graph` to try graph execution. |

If the checkpoint fails to load, check that the model dimensions and training vocabulary match the files used during training.
