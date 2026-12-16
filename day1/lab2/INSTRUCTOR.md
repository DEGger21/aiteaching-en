# Lab 2 · Instructor notes

[Return to the two-epoch classroom exercise](README.md)

The procedures on this page are independent of the classroom exercise. The training and validation scripts come from the course bundle of MindYOLO `0.4.0-dev`.

## Share a data-only ZIP

After downloading the original `LAB2.zip`, open the Lab 2 folder.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2
```

```bash
python extract_data.py --data-zip LAB2-data.zip
```

The new file contains only the images, XML annotations and pretrained weights. The original ZIP stays intact. Students can place the new file in `lab2/` and run `python extract_data.py LAB2-data.zip` in Step 2 of the classroom exercise.

## Reproduce the original 500-epoch schedule

Use this separate workflow only to reproduce the original archive. The [original converter](bdd_ud/process_data.py) skips `mouse_bite` annotations. For the six-class exercise, use [the classroom guide](README.md).

After completing Steps 1 and 2 in the classroom guide, return to `lab2/` before preprocessing. This absolute path also works from inside `mindyolo-master/`.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2
```

```bash
python -m pip install scikit-learn Pillow
```

```bash
python ../console.py bdd_ud/process_data.py
```

Enter the training folder and run the original configuration.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2/mindyolo-master
```

```bash
python -m pip install -r requirements.txt
```

```bash
python ../../console.py train.py --config configs/yolov8/yolov8n.yaml
```

To validate, stay in `mindyolo-master/` and run the next command by itself. Paste the path shown after **SAVE** for this run and press Enter.

```bash
read -r -p "Paste the checkpoint path > " CKPT
```

```bash
python ../../console.py test.py --config configs/yolov8/yolov8n.yaml --device_target Ascend --weight "$CKPT"
```
