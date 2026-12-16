# Lab 2 · PCB defect detection with YOLOv8

[Day 1 overview](../README.md) · [Repository home](../../README.md)

Train a MindYOLO model to locate and classify defects on printed circuit boards. The repository includes the [training script](mindyolo-master/train.py), [validation script](mindyolo-master/test.py), [YOLOv8n configuration](mindyolo-master/configs/yolov8/yolov8n.yaml) and data preparation code. OBS supplies the images, annotations and pretrained weights.

## 1. Open Lab 2

This classroom exercise trains for **2 epochs** using all six defect classes. Use the same [ModelArts terminal](../../modelarts-guide.md) throughout. Run each command block separately.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2 && source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

**Resuming the lab?** If you already see `pcb_demo/demo.yaml` in this folder, go straight to **Step 4**. If you already have `LAB2.zip`, skip the download and run the extraction command in Step 2.

## 2. Download and extract the data

Download the course archive into `lab2/`.

```bash
wget -c -q --show-progress -i download-url.txt -O LAB2.zip
```

The OBS link expires on **December 17, 2026, at 05:07:45 Beijing time**. If it expires, ask your instructor for an updated link or the data-only ZIP.

Run [extract_data.py](extract_data.py) to extract the images, annotations and weights. It skips the older source code in the archive. If your instructor provided `LAB2-data.zip`, use `python extract_data.py LAB2-data.zip` for this step.

```bash
python extract_data.py
```

Check for **693 images**, **693 XML annotations** and **2 checkpoints**.

## 3. Prepare the six-class dataset

Run [prepare_pcb.py](prepare_pcb.py) once from `lab2/`. This is the only preprocessing command for the classroom exercise.

```bash
python ../console.py prepare_pcb.py
```

When you see `Ready: 693 images, 2953 boxes, 6 classes`, continue to **Step 4**. The script has created `pcb_demo/demo.yaml` and split the images into 554 for training, 69 for validation and 70 for testing.

## 4. Train for two epochs

Enter the training folder. This command also works if you are already in `mindyolo-master/`.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2/mindyolo-master
```

Install the dependencies once per environment. If they are already installed, skip this command.

```bash
python -m pip install -r requirements.txt
```

Start training with the configuration created in Step 3.

```bash
python ../../console.py train.py --config ../pcb_demo/demo.yaml
```

Look for **TRAIN** and `Epoch 1/2`. When training finishes, copy the model path after **SAVE** (`Saving model to`) for epoch 2. The filename starts with `demo-2_` and ends in `.ckpt`.

## 5. Validate the checkpoint

Stay in `mindyolo-master/`. Run the next command by itself. At the prompt, paste the checkpoint path from Step 4 and press Enter.

```bash
read -r -p "Paste the checkpoint path > " CKPT
```

Run validation with the same two-epoch configuration.

```bash
python ../../console.py test.py --config ../pcb_demo/demo.yaml --device_target Ascend --weight "$CKPT"
```

Read the AP and AR rows together with their IoU thresholds. **EVAL** highlights timing information. This completes the classroom exercise.

---

[Instructor notes and alternative training schedule](INSTRUCTOR.md) · [MindYOLO license](mindyolo-master/LICENSE.md)
