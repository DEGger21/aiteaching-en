"""Regression tests for the classroom summaries, without MindSpore or an NPU."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest

from day1.console import Display


def summary(lab, lines, code=0):
    with redirect_stdout(StringIO()):
        display = Display(lab)
        if lab == 3:
            display.start(Path(__file__).resolve().parents[1] / "lab3/devide_dataset_example.py")
        for line in lines:
            display.show(line)
    with redirect_stdout(StringIO()) as output:
        display.finish(code, 10)
    return output.getvalue()


class ClassroomResults(unittest.TestCase):
    def test_oracle_counts_and_best_epoch(self):
        result = summary(1, [
            "[Oracle-MNIST][12:00:01] training configuration: epochs=2, batch_size=64",
            "[Oracle-MNIST][12:00:02] labels loaded: 64 samples",
            "[Oracle-MNIST][12:00:03] labels loaded: 3000 samples",
            "epoch: 1 step: 1, loss is 1.2",
            "Eval result: epoch 1, metrics: {'accuracy': 0.9}",
            "epoch: 2 step: 1, loss is 0.6",
            "Eval result: epoch 2, metrics: {'accuracy': 0.899}",
        ])
        self.assertIn("2,697 / 3,000 correct    303 errors", result)
        self.assertIn("90.00%    Epoch 1", result)
        self.assertIn("-0.10 percentage points", result)
        self.assertIn("1.2000 -> 0.6000", result)

    def test_pcb_interrupt_keeps_last_completed_validation(self):
        result = summary(2, [
            "...2026-12-16 16:18:41,810 [INFO] Epoch 1/500, Step 1/2, imgsize (640, 640), loss: 5.0, lbox: 3",
            "Epoch 1/500, Step 2/2, loss: 3.0, lbox: 1",
            " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.008",
            " Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.026",
            " Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.123",
            " Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.088",
            "Epoch 1/500, eval accuracy: 0.008, run_eval time: 10 s.",
            "best accuracy: 0.008, saved at: ./runs/weights/best_pcb_train-1_2_acc0.008.ckpt",
            "Epoch 2/500, Step 1/2, loss: 9.0, lbox: 4",
        ], code=130)
        self.assertIn("EPOCH 1 OF 500", result)
        self.assertIn("mAP50 2.6%    mAP50-95 0.8%    AR100 8.8%", result)
        self.assertIn("best_pcb_train-1_2_acc0.008.ckpt", result)
        self.assertIn("4.0000", result)
        self.assertNotIn("9.0000", result)
        self.assertNotIn("DONE", result)

    def test_skipped_metrics_are_not_zero_scores(self):
        result = summary(2, [
            "Epoch 1/500, Step 1/1, loss: 7.0",
            "[WARNING] Got 0 bbox after NMS, skip computing map",
            "Epoch 1/500, eval accuracy: 0.000, run_eval time: 1 s.",
        ])
        self.assertIn("No boxes after NMS", result)
        self.assertNotIn("mAP50-95 0", result)

    def test_sentiment_uses_final_means_and_selects_by_loss(self):
        result = summary(3, [
            "Epoch 0: 100%|#########9| 272/273 [03:59<00:01, 1.2it/s, loss=0.742]",
            "Epoch 0: 100%|##########| 273/273 [04:00<00:00, 1.2it/s, loss=0.73]",
            "Epoch 0: 100%|##########| 117/117 [00:08<00:00, 14it/s, acc=0.7, loss=0.58]",
            "Epoch 1: 100%|##########| 273/273 [03:40<00:00, 1.2it/s, loss=0.524]",
            "Epoch 1: 100%|##########| 117/117 [00:08<00:00, 14it/s, loss=0.61, acc=0.725]",
            "Negative",
        ])
        self.assertIn("Epoch 1    Lowest validation loss 0.580", result)
        self.assertIn("0.730", result)
        self.assertNotIn("0.742", result)
        self.assertIn("72.5%", result)
        self.assertIn('"This film is terrible"', result)
        self.assertIn("Negative", result)

    def test_sentiment_partial_validation_is_excluded(self):
        result = summary(3, [
            "Epoch 0: 100%|##########| 117/117 [00:08<00:00, 14it/s, acc=0.5, loss=0.694]",
            "Epoch 1:  50%|#####     | 58/117 [00:04<00:04, 14it/s, acc=0.8, loss=0.352]",
        ], code=130)
        self.assertIn("50.0%", result)
        self.assertNotIn("80.0%", result)
        self.assertNotIn("WEIGHTS", result)
        self.assertNotIn("REVIEW", result)

    def test_sentiment_does_not_guess_winner_from_a_rounded_tie(self):
        result = summary(3, [
            f"Epoch {i}: 100%|##########| 117/117 [00:09<00:00, 13it/s, acc=0.5, loss=0.693]"
            for i in (0, 1)
        ])
        self.assertIn("Displayed tie at epochs 1, 2", result)
