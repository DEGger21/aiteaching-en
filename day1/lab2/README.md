# Lab 2 · PCB defect detection with YOLOv8

[Day 1 overview](../README.md) · [Repository home](../../README.md)

Train a MindYOLO model to locate and classify defects on printed circuit boards. The repository includes the [training script](mindyolo-master/train.py), [validation script](mindyolo-master/test.py), [YOLOv8n configuration](mindyolo-master/configs/yolov8/yolov8n.yaml) and data preparation code. OBS supplies the images, annotations and pretrained weights.

## 1. Open Lab 2

Run the commands in order in the same [ModelArts](../../modelarts-guide.md) terminal.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 2. Get the data

If `LAB2.zip` is already in this folder, skip the download. Otherwise run this single command.

```bash
wget -c -q --show-progress -i download-url.txt -O LAB2.zip
```

The OBS link in `download-url.txt` expires on **December 17, 2026, at 05:07:45 Beijing time**. If it has expired, ask the instructor for a new link or the data-only ZIP.

Use [extract_data.py](extract_data.py) in place of `unzip`. The original archive also contains older copies of the code. This script skips them and leaves your source files untouched.

```bash
python extract_data.py
```

Check for **693 images**, **693 XML annotations** and **2 checkpoints**. The script places them in `bdd_ud/img/`, `bdd_ud/xml/` and `mindyolo-master/examples/finetune_car_detection/`. It reuses matching files on subsequent runs and stops if an existing file differs.

## 3. Prepare the data

Choose **one** block. Both start in `lab2/` and finish in `mindyolo-master/`.

**Classroom demo (2 epochs, recommended).** The included [prepare_pcb.py](prepare_pcb.py) keeps all six defect classes and creates `pcb_demo/`. Expect 2,953 boxes across 554 training images, 69 validation images and 70 test images. If `pcb_demo/demo.yaml` already exists, skip the first command.

```bash
python ../console.py prepare_pcb.py --root .
cd mindyolo-master
CONFIG=../pcb_demo/demo.yaml
```

**Original training schedule (500 epochs).** The original [converter](bdd_ud/process_data.py) skips `mouse_bite` annotations. Use this option to reproduce the original workflow.

```bash
python -m pip install scikit-learn Pillow
python ../console.py bdd_ud/process_data.py
cd mindyolo-master
CONFIG=configs/yolov8/yolov8n.yaml
```

## 4. Train and validate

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

## Sharing a data-only ZIP

Instructors can create a separate archive from the original OBS download. Run this from `lab2/`. The original `LAB2.zip` stays intact.

```bash
python extract_data.py --data-zip LAB2-data.zip
```

Students with this archive can skip the OBS download and run `python extract_data.py LAB2-data.zip` in step 2. The ZIP contains only images, XML annotations and pretrained weights.

The MindYOLO source and configurations come from the course bundle (version `0.4.0-dev`). See the [MindYOLO license](mindyolo-master/LICENSE.md).
