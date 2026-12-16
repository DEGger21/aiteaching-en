# Lab 2 · PCB defect detection with YOLOv8

[Day 1 overview](../README.md) · [Repository home](../../README.md)

Train a MindYOLO detector to locate six types of defects on printed circuit boards. The lab uses the original **500-epoch schedule** and validates the model after each epoch. For a short demonstration, you can stop as soon as you have seen a validation result.

## 1. Run the lab

In your [ModelArts MindSpore terminal](../../modelarts-guide.md), open the lab folder.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab2
```

Run the complete workflow.

```bash
bash run_lab2.sh
```

[The launcher](run_lab2.sh) loads the Ascend environment, downloads any missing archive, prepares the data, installs missing Python dependencies and starts training. It reuses local data on later runs. Each launch starts a new training run from the pretrained weights.

If the OBS link has expired, place the instructor’s `LAB2-data.zip` in this folder and run the same command. The current link expires on **December 17, 2026, at 05:07:45 Beijing time**.

## 2. Read the results

The first step can take several minutes while Ascend compiles the training graph. Look for `Epoch 1/500` when the first batch finishes.

| Terminal label | What to look for |
| --- | --- |
| **TRAIN** | The current epoch, batch progress, batch loss and running mean loss. |
| **EPOCH** | Mean training loss for the completed epoch. Lower loss indicates a better fit to the training batches. |
| **VALID** | Detection quality on the 69 validation images. Compare these values across epochs. |
| **CHANGE** | Change in mAP50–95 since the previous validation, in percentage points (pp). |
| **BEST** | The checkpoint with the highest validation mAP50–95 so far. MindYOLO selects and saves it automatically. |

**mAP50** measures average precision at a box overlap threshold of 0.50. **mAP50–95** averages precision over multiple thresholds from 0.50 to 0.95, so it rewards tighter boxes. **AR100** measures average recall with up to 100 detections per image. Higher values are better for all three. A lower training loss alone does not establish better detection on unseen images.

## 3. Stop a classroom demonstration

Wait for **VALID** and **BEST**, then press **Ctrl+C** once. The summary shows the latest completed evaluation, the best score and checkpoint path, and how loss changed. If you stop during the first epoch, validation results will not yet be available.

Checkpoints stay under `mindyolo-master/runs/`. The launcher performs validation automatically. You can finish the exercise without copying a file path or running a separate test command.

[Instructor notes and source files](INSTRUCTOR.md) · [MindYOLO license](mindyolo-master/LICENSE.md)
