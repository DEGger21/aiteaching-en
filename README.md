# Artificial Intelligence: Principles and Applications — Teacher Training Labs (December 2026 Session)

<p align="center">
  <img src="assets/logos/hit.png" alt="Harbin Institute of Technology Logo" height="60" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/huawei.png" alt="Huawei Logo" height="60" />
</p>

- **Training Dates**: December 16–17, 2026
- **Organizers**: Harbin Institute of Technology (HIT), Huawei

This repository provides the two-day lab source code and execution instructions. Please follow the links below to each lab's README and run the experiments step by step.

## Environment Setup

All labs are conducted in the Ascend NPU Notebook environment provided by Huawei Cloud ModelArts. If you have not yet created an instance, please follow the **[ModelArts NPU Rental Guide](modelarts-guide.md)** to create a Notebook instance and connect via Code Server before starting the labs.

## Lab Schedule

### Day 1 · December 16, 2026

[Day 1 overview and guide to console.py](day1/README.md)

| Lab | Overview | Instructions |
| --- | --- | --- |
| Lab 1: Oracle Bone Script Recognition Based on Convolutional Neural Networks | Train and evaluate LeNet on the Oracle-MNIST dataset. | [Go to Lab 1](day1/lab1/README.md) |
| Lab 2: Industrial Printed Circuit Board (PCB) Defect Detection Based on YOLO | Detect and localize PCB surface defects using MindYOLO. | [Go to Lab 2](day1/lab2/README.md) |
| Lab 3: Sentiment Classification Based on Recurrent Neural Networks | Classify IMDB movie review sentiment using RNN / LSTM. | [Go to Lab 3](day1/lab3/README.md) |

### Day 2 · December 17, 2026

[Day 2 data preparation and terminal guide](day2/README.md)

| Lab | Overview | Instructions |
| --- | --- | --- |
| Lab 4: Cartoon Avatar Generation Based on GAN | Generate anime avatars using DCGAN. | [Go to Lab 4](day2/lab4/README.md) |
| Lab 5: Language Translation Application Based on Transformer | Perform German-to-English machine translation with Transformer. | [Go to Lab 5](day2/lab5/README.md) |
| Lab 6: DeepSeek Large Language Model Fine-Tuning | Fine-tune DeepSeek-R1-Distill-Qwen-1.5B with LoRA. | [Go to Lab 6](day2/lab6/README.md) |

## Repository Structure

```text
aiteaching-en/
├── README.md                         # Training overview and lab navigation
├── modelarts-guide.md                # Guide to renting Ascend NPU instances on ModelArts
├── LICENSE                           # Copyright notice and LGPL v3 text
├── COPYING                           # GPL v3 text incorporated by LGPL v3
├── assets/
│   ├── logos/                        # Organizer logos and attribution notes
│   └── modelarts/                    # Screenshots for ModelArts setup steps
├── day1/                             # Day 1: 2026-12-16
│   ├── README.md                     # Lab overview and terminal guide
│   ├── console.py                    # Shared terminal display for the three labs
│   ├── lab1/                         # Oracle bone script recognition
│   ├── lab2/                         # PCB defect detection; assets downloaded via OBS
│   └── lab3/                         # Sentiment classification; assets downloaded via OBS
└── day2/                             # Day 2: 2026-12-17
    ├── README.md                     # Lab overview and terminal guide
    ├── console.py                    # Live progress and training results
    ├── prepare_data.py               # Download and verify lab inputs
    ├── lab4/                         # Cartoon avatar generation
    ├── lab5/                         # German-to-English translation
    └── lab6/                         # DeepSeek LoRA fine-tuning
```

Please refer to each lab's README for environment configuration, resource downloads, and execution commands.

## Using AI Assistants with Huawei Cloud

If you would like to use AI coding assistants while working on Huawei Cloud, there is no need to install CLI tools such as Claude Code or Codex directly on the remote server. Instead, you can run your AI assistant locally and provide it with your Huawei Cloud server's SSH connection address and private key (see Step 8 in the [ModelArts NPU Rental Guide](modelarts-guide.md)) to connect over SSH and work on the server directly from your local machine.

## License

Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).

Original code in this repository is licensed under the [GNU Lesser General Public License v3](LICENSE) (`LGPL-3.0-only`). The complete GPL v3 text incorporated by LGPL v3 is provided in [COPYING](COPYING). Third-party code, datasets, and logos remain subject to their respective original licenses and notices.
