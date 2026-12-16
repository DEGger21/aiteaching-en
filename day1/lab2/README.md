# Lab 2: Industrial Printed Circuit Board (PCB) Defect Detection Based on YOLO

[Back to Repository Home](../../README.md)

Train a YOLO model using MindSpore / MindYOLO to detect and localize surface defects on printed circuit boards (PCBs).

## 1. Get Code and Data

Start in the directory containing the `aiteaching-en` clone from [Lab 1](../lab1/README.md). Download the MindYOLO source code, dataset, and pretrained weights from OBS.

```bash
wget "https://day1-lab2.obs.cn-southwest-2.myhuaweicloud.com:443/lab2.zip?AccessKeyId=HSTA7RQC4WM7OI131JP7&Expires=1797455265&x-obs-security-token=hQpjbi1zb3V0aC0xAQAABb1IU1RBN1JRQzRXTTdPSTEzMUpQN2o6RORvEvbV0rJU8tkkGF8yyiuCXxD3wILaiSsw2Oo2WtsoerpcyURzCWKQ3QqW6GbeRLYUk-xb23dCxk1LWHyxM-alIJ6EU3QcnL7h81RnMSGLxmGOob6m5yJXQmBS3xTigtap5lJx37NLmQVD5oTjkDBt2F6UKidX8rEtW0U2o9K6qca0KEij1xSndOJ_tXFbdS3eCJWzrT24l5Hpv3IQqwzw_Wl0wbZQnzFx5g80dq3bbvxwSCA73zQtOumLS4_6agDr_WDKYYSeLEWBGQ9eSuOzl8wr9serJUlWX_aKyj51100HmBEpoYpnTi5gXn5QKJPaNSpQW58BP3GM8NQ0xQ6Ay2qV837t60_nOTmEd6tXP3C1_ijlYHOENl1Gz9z1LNOwheGvNtZx093tz8wsBV8LjfFu5oqcwrTcjNZ4RCMfe3lGM64swPHRRUQ4zOyk3MjeidO_cJ2caLEdEWv3f9hd6PQdwbLEWyaxry03znvgIfu2erJ_33Pb20ww2efgpoQBJo-w-gHGYF7Yzd9JKvu1D-ePabCUyG4ahto-kN3AVdWgPssPTUeA84w4KaDUOLgJVJLxACja2qEO3ap_me_p0bT-OCCqMv_bJWK0&Signature=Yook4hfd9HTdU3U2uwUtwtDd6cQ%3D" -O LAB2.zip
```

Extract the downloaded archive.

```bash
unzip LAB2.zip
```

This temporary signed link expires on **December 17, 2026, 05:07:45 (Beijing Time)**. If it has expired, ask the instructor for a new link.

## 2. Run the Lab

Follow the extracted instructions for data preparation and environment setup. Return to the directory containing both `aiteaching-en/` and the extracted `lab2/`.

The commands below use the original training configuration with the [Day 1 terminal display](../run.py). If your instructor provided `prepare_pcb.py` and you have already prepared the classroom demo, change the `CONFIG` line to `CONFIG=../pcb_demo/demo.yaml` before you run them.

```bash
DAY1="$PWD/aiteaching-en/day1"
cd lab2/mindyolo-master
CONFIG=configs/yolov8/yolov8n.yaml
python "$DAY1/run.py" train.py --config "$CONFIG"
```

**TRAIN** shows the epoch, step and loss components. Copy the checkpoint path printed after **SAVE** (`Saving model to`). In the same terminal, replace the example path below with that path.

```bash
CKPT="./runs/your-run/weights/your-model.ckpt"
python "$DAY1/run.py" test.py --config "$CONFIG" --device_target Ascend --weight "$CKPT"
```

Read the AP and AR rows together with their IoU thresholds. **EVAL** highlights timing information. The display passes the script arguments through unchanged. Omit `"$DAY1/run.py"` from either command for the original MindYOLO output.
