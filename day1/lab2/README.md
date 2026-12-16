# Lab 2: Industrial Printed Circuit Board (PCB) Defect Detection Based on YOLO

[Day 1 Overview](../README.md) · [Repository Home](../../README.md)

Train a YOLO model using MindSpore / MindYOLO to detect and localize surface defects on printed circuit boards (PCBs).

## 1. Open Lab 2

Run the commands in order in the same [ModelArts](../../modelarts-guide.md) terminal.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 2. Download the Lab Files

The archive already contains a top-level `lab2/` folder. Extract it into the parent directory so `bdd_ud/` and `mindyolo-master/` appear in your current folder.

```bash
wget "https://day1-lab2.obs.cn-southwest-2.myhuaweicloud.com:443/lab2.zip?AccessKeyId=HSTA7RQC4WM7OI131JP7&Expires=1797455265&x-obs-security-token=hQpjbi1zb3V0aC0xAQAABb1IU1RBN1JRQzRXTTdPSTEzMUpQN2o6RORvEvbV0rJU8tkkGF8yyiuCXxD3wILaiSsw2Oo2WtsoerpcyURzCWKQ3QqW6GbeRLYUk-xb23dCxk1LWHyxM-alIJ6EU3QcnL7h81RnMSGLxmGOob6m5yJXQmBS3xTigtap5lJx37NLmQVD5oTjkDBt2F6UKidX8rEtW0U2o9K6qca0KEij1xSndOJ_tXFbdS3eCJWzrT24l5Hpv3IQqwzw_Wl0wbZQnzFx5g80dq3bbvxwSCA73zQtOumLS4_6agDr_WDKYYSeLEWBGQ9eSuOzl8wr9serJUlWX_aKyj51100HmBEpoYpnTi5gXn5QKJPaNSpQW58BP3GM8NQ0xQ6Ay2qV837t60_nOTmEd6tXP3C1_ijlYHOENl1Gz9z1LNOwheGvNtZx093tz8wsBV8LjfFu5oqcwrTcjNZ4RCMfe3lGM64swPHRRUQ4zOyk3MjeidO_cJ2caLEdEWv3f9hd6PQdwbLEWyaxry03znvgIfu2erJ_33Pb20ww2efgpoQBJo-w-gHGYF7Yzd9JKvu1D-ePabCUyG4ahto-kN3AVdWgPssPTUeA84w4KaDUOLgJVJLxACja2qEO3ap_me_p0bT-OCCqMv_bJWK0&Signature=Yook4hfd9HTdU3U2uwUtwtDd6cQ%3D" -O LAB2.zip
unzip -n LAB2.zip -d ..
```

This temporary signed link expires on **December 17, 2026, 05:07:45 (Beijing Time)**. If it has expired, ask the instructor for a new link.

## 3. Prepare the Data

Choose **one** of the following blocks. Both start in `lab2/` and finish in `mindyolo-master/`.

**Classroom demo (2 epochs).** If your instructor provided `prepare_pcb.py`, place it in `day1/lab2/`. This version keeps all six defect classes.

```bash
python ../console.py prepare_pcb.py --root .
cd mindyolo-master
CONFIG=../pcb_demo/demo.yaml
```

**Original archive (500 epochs).** Use this block if you only have the downloaded files. The bundled converter skips `mouse_bite` annotations.

```bash
python -m pip install scikit-learn Pillow
python ../console.py bdd_ud/process_data.py
cd mindyolo-master
CONFIG=configs/yolov8/yolov8n.yaml
```

## 4. Train and Validate

Stay in `mindyolo-master/` and use the same terminal so it remembers your choice of `CONFIG`.

```bash
python -m pip install -r requirements.txt
python ../../console.py train.py --config "$CONFIG"
```

Copy the checkpoint path printed after **SAVE** (`Saving model to`) and use it in place of the example path below.

```bash
CKPT="./runs/your-run/weights/your-model.ckpt"
python ../../console.py test.py --config "$CONFIG" --device_target Ascend --weight "$CKPT"
```

Read the AP and AR rows together with their IoU thresholds. **EVAL** highlights timing information.
