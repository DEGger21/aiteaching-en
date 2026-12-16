# Lab 2 · Instructor notes

[Return to the classroom exercise](README.md)

## What the launcher runs

[run_lab2.sh](run_lab2.sh) prepares the data and starts the repository’s [training script](mindyolo-master/train.py) through [console.py](../console.py). The bundled MindYOLO version is `0.4.0-dev`.

- [extract_data.py](extract_data.py) keeps 693 images, 693 matching XML annotations and two pretrained checkpoints. It skips the bundled source code.
- [prepare_pcb.py](prepare_pcb.py) creates `pcb_demo/` with 554 training images, 69 validation images and 70 test images. The six classes have 2,953 annotated boxes. The original [converter](bdd_ud/process_data.py) skips `mouse_bite` annotations.
- [pcb_train.yaml](pcb_train.yaml) inherits the [YOLOv8n configuration](mindyolo-master/configs/yolov8/yolov8n.yaml), including 490 epochs in the first augmentation stage and 10 in the second. It points to the six-class dataset, logs every training step and enables validation after each epoch. Existing splits can be reused. The old `pcb_demo/demo.yaml` is ignored.
- MindYOLO evaluates its moving-average weights by default. The **BEST** checkpoint is selected by validation mAP50–95. The underlying callback calls this metric “eval accuracy”. COCO prints rounded scores, so small differences may be invisible. Speed includes inference and non-maximum suppression and can include first-run compilation.

## Share a data-only ZIP

After downloading the original `LAB2.zip`, open the lab folder and create a separate archive.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2
python extract_data.py --data-zip LAB2-data.zip
```

The original ZIP stays intact. Students can place the new file in `lab2/` and run `bash run_lab2.sh`. The launcher checks for `LAB2-data.zip` first, then `LAB2.zip`, before downloading from OBS.

## Optional validation of a saved model

The classroom run already validates each epoch. To recheck a saved model later, open `mindyolo-master/` and substitute the actual **BEST** path for the example below. The [validation script](mindyolo-master/test.py) uses the validation split.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2/mindyolo-master
python ../../console.py test.py --config ../pcb_train.yaml --device_target Ascend --weight ./runs/your-run/weights/your-model.ckpt
```
