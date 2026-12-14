# Artificial Intelligence: Principles and Applications — Teacher Training Labs (December 2026 Session)

<p align="center">
  <img src="assets/logos/hit.png" alt="Harbin Institute of Technology Logo" height="60" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/huawei.png" alt="Huawei Logo" height="60" />
</p>

- **Training Dates**: December 16–17, 2026
- **Organizers**: Harbin Institute of Technology (HIT), Huawei

This repository provides the two-day lab guides, source code, and execution instructions. Please follow the links below to each lab's README and run the experiments step by step; theoretical principles and detailed walkthroughs are provided in the corresponding lab guide documents.

## Environment Setup

All labs are conducted in the Ascend NPU Notebook environment provided by Huawei Cloud ModelArts. If you have not yet created an instance, please follow the **[ModelArts NPU Rental Guide](modelarts-guide.md)** to create a Notebook instance and connect via Code Server before starting the labs.

## Lab Schedule

### Day 1 · December 16, 2026

[Day 1 Lab Guide](day1/docs/AI-Principles-and-Applications-Lab-Guide-Day1.docx)

| Lab | Overview | Instructions |
| --- | --- | --- |
| Lab 1: Oracle Bone Script Recognition Based on Convolutional Neural Networks | Train and evaluate LeNet on the Oracle-MNIST dataset. | [Go to Lab 1](day1/lab1/README.md) |
| Lab 2: Industrial Printed Circuit Board (PCB) Defect Detection Based on YOLO | Detect and localize PCB surface defects using MindYOLO. | [Go to Lab 2](day1/lab2/README.md) |
| Lab 3: Sentiment Classification Based on Recurrent Neural Networks | Classify IMDB movie review sentiment using RNN / LSTM. | [Go to Lab 3](day1/lab3/README.md) |

### Day 2 · December 17, 2026

[Day 2 Lab Guide](day2/docs/AI-Principles-and-Applications-Lab-Guide-Day2.docx)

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
│   ├── docs/                         # Day 1 lab guide
│   ├── lab1/                         # Oracle bone script recognition
│   ├── lab2/                         # PCB defect detection; assets downloaded via OBS
│   └── lab3/                         # Sentiment classification; assets downloaded via OBS
└── day2/                             # Day 2: 2026-12-17
    ├── docs/                         # Day 2 lab guide
    ├── lab4/                         # Cartoon avatar generation
    ├── lab5/                         # German-to-English translation
    └── lab6/                         # DeepSeek LoRA fine-tuning
```

Please refer to each lab's README for environment configuration, resource downloads, and execution commands; detailed background and instructions are available in the lab guides under `day1/docs/` and `day2/docs/`.

## Proxy Configuration

Due to Huawei Cloud image restrictions, all labs in this training are run via web-based JupyterLab or Code Server. If you need a network proxy to deploy CLI tools on the server, you may refer to:

```text
https://gitcode.com/li-xingHIT/modelarts_ai_setting
```

for configuration instructions.

Alternatively, you can run CLI tools in your local terminal and connect to the remote server over SSH for development.

## License

Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).

Original code in this repository is licensed under the [GNU Lesser General Public License v3](LICENSE) (`LGPL-3.0-only`). The complete GPL v3 text incorporated by LGPL v3 is provided in [COPYING](COPYING). Third-party code, datasets, and logos remain subject to their respective original licenses and notices.
