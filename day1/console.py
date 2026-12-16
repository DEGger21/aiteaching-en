"""Run a Day 1 script with a classroom-friendly terminal display."""

import argparse
import ast
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Optional


LABS = {
    1: ("Oracle bone recognition", "LeNet  /  Oracle-MNIST"),
    2: ("PCB defect detection", "MindYOLO  /  YOLOv8"),
    3: ("Movie review sentiment", "Bidirectional LSTM  /  IMDB"),
}
SCRIPTS = {
    "train_mindspore.py": 1,
    "prepare_pcb.py": 2, "process_data.py": 2, "train.py": 2, "test.py": 2,
    "devide_dataset_example.py": 3,
}


@dataclass
class Epoch:
    # MindYOLO can log only selected steps. Never treat a missing batch as zero.
    losses: dict = field(default_factory=dict)
    steps: int = 0
    accuracy: Optional[float] = None
    # Lab 3 reports running means, not individual batch losses.
    train_loss: Optional[float] = None
    valid_loss: Optional[float] = None
    ap: Optional[float] = None
    ap50: Optional[float] = None
    recall: Optional[float] = None
    no_boxes: bool = False
    speed: Optional[str] = None
    evaluated: bool = False

    def mean_loss(self):
        if not self.losses:
            return "n/a"
        value = sum(self.losses.values()) / len(self.losses)
        return f"{value:.4f}" if math.isfinite(value) else "non-finite"

    def detection_scores(self):
        if self.no_boxes:
            return "No boxes after NMS. Detection metrics were skipped."
        values = [("mAP50", self.ap50), ("mAP50-95", self.ap), ("AR100", self.recall)]
        return "    ".join(f"{key} {value:.1%}" for key, value in values if value is not None)


class Display:
    def __init__(self, lab):
        self.lab = lab
        self.live = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
        self.color = self.live and "NO_COLOR" not in os.environ
        # Some ModelArts pseudo-terminals report zero columns on startup.
        self.width = min((shutil.get_terminal_size().columns or 80) - 1, 88)
        self.utf8 = (sys.stdout.encoding or "").lower() == "utf-8"
        self.rule = ("─" if self.utf8 else "-") * self.width
        self.pending = None
        self.last_progress = None
        self.epochs = self.batch_size = self.steps = None
        self.test_size = None
        self.history = {}
        self.current = None
        self.checkpoint = self.best_checkpoint = None
        self.started = time.monotonic()
        self.in_config = False
        self.loading = self.review = self.prediction = None
        self.numpy_warning = False

    def paint(self, text, style):
        return f"\033[{style}m{text}\033[0m" if self.color and text else text

    def start(self, script):
        title, model = LABS[self.lab]
        print(self.paint(self.rule, "36"))
        print(self.paint(f"  DAY 1  /  LAB {self.lab:02}", "1;36"), self.paint(title, "1"), sep="    ")
        print(self.paint(f"  {model}    {Path(script).name}", "2"))
        print(self.paint(self.rule, "36"), flush=True)
        if self.lab == 3:
            self.sentiment_setup(Path(script))

    def read_output(self, stream):
        # Keep the terminal responsive during the silent IMDB and GloVe loads.
        if self.lab != 3 or not self.live:
            for line in stream:
                self.show(line.rstrip("\n"))
            return
        stopped = threading.Event()
        output = threading.Lock()

        def tick():
            while not stopped.wait(1):
                with output:
                    if self.loading:
                        self.loading_status()

        timer = threading.Thread(target=tick, daemon=True)
        timer.start()
        try:
            for line in stream:
                with output:
                    self.show(line.rstrip("\n"))
        finally:
            stopped.set()
            timer.join()

    def write(self, text, label="", style="36", row=None):
        prefix = f"  {label:<7}  " if label else ""
        if not self.live or len(prefix) + len(text) > self.width:
            row = None
        # Only overwrite a previous update to the same phase of the same epoch.
        if self.pending:
            print(end="\r" if row == self.pending else "\n")
        if row:
            text = text.ljust(self.width - len(prefix))
        print(self.paint(prefix, "1;" + style) + text, end="" if row else "\n", flush=True)
        self.pending = row

    def progress(self, label, epoch, step, total, metrics):
        # tqdm can repeat the last update when closing the bar.
        update = (label, epoch, step, total, metrics)
        if update == self.last_progress:
            return
        self.last_progress = update
        heading = f"Epoch {epoch}"
        count = f"Step {step}"
        if total and int(total) > 0:
            count = f"Step {step:>{len(str(total))}}/{total}"
            completed = min(int(step), int(total))
            percent = 100 * completed // int(total)
            size = min(16, self.width - len(heading + count + metrics) - 22)
            if size >= 5:
                full, empty = ("━", "─") if self.utf8 else ("#", ".")
                bar = (full * (size * completed // int(total))).ljust(size, empty)
                heading += f"  {bar} {percent:3}%"
        self.write(f"{heading}  {count}  {metrics}".rstrip(), label, "35" if label == "VALID" else "36",
                   row=(label, epoch))

    def epoch(self, index):
        self.current = index
        if index not in self.history:
            self.history[index] = Epoch()
        return self.history[index]

    def training_step(self, epoch, step, total, loss):
        stats = self.epoch(epoch)
        stats.steps = int(total or 0)
        stats.losses[int(step)] = float(loss)
        heading = f"{epoch}/{self.epochs}" if self.epochs else str(epoch)
        self.progress("TRAIN", heading, step, total, f"loss {float(loss):.4f}  avg {stats.mean_loss()}")

    def headline(self, text):
        self.write(self.paint(self.rule, "36"))
        self.write(self.paint("  " + text, "1;36"))

    def highlight(self, label, text):
        self.write(self.paint(text, "1;32"), label, "32")

    def evaluation(self, index, stats):
        stats.evaluated = True
        score = stats.accuracy if self.lab == 1 else stats.ap
        previous = self.history.get(index - 1)
        delta = ""
        if previous and score is not None:
            prev = previous.accuracy if self.lab == 1 else previous.ap
            if prev is not None:
                delta = f"    {100 * (score - prev):+.2f} pp"
        if self.lab == 1:
            self.highlight("EVAL", f"Epoch {index}    Test accuracy {score:.2%}{delta}    Loss {stats.mean_loss()}")
        elif stats.no_boxes:
            self.write(stats.detection_scores(), "CHECK", "33")
        else:
            self.highlight("VALID", f"Epoch {index}    {stats.detection_scores()}")
            if delta:
                self.write(f"mAP50-95 vs previous epoch{delta}", "CHANGE")

    def report(self, interrupted=False):
        if self.lab == 3:
            return self.sentiment_report(interrupted)
        if not self.history:
            return
        # Do not mix a partially trained epoch with the previous validation result.
        rows = [(i, e) for i, e in self.history.items() if not interrupted or e.evaluated]
        if not rows:
            self.write("Stopped before the first evaluation finished.", "STOPPED", "33")
            return
        index, last = rows[-1]
        name = "TEST ACCURACY" if self.lab == 1 else "VALIDATION RESULTS"
        if index is not None:
            name += f"    /    EPOCH {index}"
            if self.epochs:
                name += f" OF {self.epochs}"
        self.headline(f"LAB {self.lab:02}  /  {name}")
        trained = [(i, e) for i, e in rows if e.losses]
        if self.lab == 1:
            if last.accuracy is not None:
                result = f"{last.accuracy:.2%}"
                if self.test_size:
                    correct = round(last.accuracy * self.test_size)
                    result += f"    {correct:,} / {self.test_size:,} correct    {self.test_size - correct:,} errors"
                self.highlight("LATEST" if interrupted else "FINAL", result)
            else:
                self.write("No test accuracy reported for the last epoch.", "CHECK", "33")
        else:
            if last.no_boxes:
                self.write(last.detection_scores(), "CHECK", "33")
            elif last.detection_scores():
                self.highlight("VALID", last.detection_scores())
            else:
                self.write("No detection scores reported. Run validation to measure mAP.", "CHECK", "33")
            if last.speed:
                self.write(last.speed, "SPEED")

        scores = [(i, e.accuracy if self.lab == 1 else e.ap) for i, e in rows]
        scores = [(i, score) for i, score in scores if i is not None and score is not None]
        if scores:
            metric = "Test accuracy" if self.lab == 1 else "Validation mAP50-95"
            best_epoch, best = max(scores, key=lambda item: item[1])
            # MindYOLO ranks the unrounded scores, even when the printed values tie.
            saved = re.search(r"-(\d+)_\d+_acc", self.best_checkpoint or "")
            if saved and (int(saved[1]), best) in scores:
                best_epoch = int(saved[1])
            self.highlight("BEST", f"{metric} {best:.2%}    Epoch {best_epoch}")
            if len(scores) > 1:
                first, final = scores[0], scores[-1]
                delta = 100 * (final[1] - first[1])
                self.write(f"{metric} {delta:+.2f} percentage points    Epoch {first[0]} to {final[0]}", "CHANGE")
        if trained:
            start, end = trained[0], trained[-1]
            label = "Mean training loss"
            if any(e.steps != len(e.losses) for _, e in trained):
                label = "Mean loss on logged steps"
            trend = end[1].mean_loss()
            if len(trained) > 1:
                trend = f"{start[1].mean_loss()} -> {trend}"
            self.write(f"{label}    {trend}", "LOSS")
        if self.best_checkpoint and scores:
            self.write("Best validation checkpoint", "WEIGHTS")
            self.write(self.paint(self.best_checkpoint, "1;32"))
        elif self.checkpoint:
            self.write("Latest training checkpoint", "WEIGHTS")
            self.write(self.checkpoint)

    def oracle(self, line):
        if line in ("-----Oracle-MNIST-----", "Images and Labels Loaded Successfully."):
            return
        match = re.fullmatch(r"epoch: (\d+) step: (\d+), loss is ([-+.\deE]+)", line)
        if match:
            return self.training_step(int(match[1]), match[2], self.steps, match[3])
        result = re.search(r"""^Eval result: epoch (\d+), metrics: .*?['"]accuracy['"]:\s*([0-9.eE+-]+)""", line)
        if result:
            epoch, accuracy = int(result[1]), float(result[2])
            stats = self.epoch(epoch)
            stats.accuracy = accuracy
            return self.evaluation(epoch, stats)
        if line.startswith("Eval result:"):
            return self.write(line, "EVAL", "32")
        if line.startswith(("Train epoch time:", "Eval epoch time:")):
            return self.write(line, "TIME")
        status = re.match(r"^\[Oracle-MNIST\]\[([\d:]+)\] (.*)", line)
        if not status:
            return self.write(line)
        stamp, message = status.groups()
        config = re.fullmatch(r"training configuration: epochs=(\d+), batch_size=(\d+)", message)
        if config:
            self.epochs, self.batch_size = map(int, config.groups())
            return self.write(f"{self.epochs} epochs  /  Batch size {self.batch_size}", "CONFIG")
        samples = re.fullmatch(r"labels loaded: (\d+) samples", message)
        if samples and self.batch_size and self.steps is None:
            # The training loader drops its last partial batch.
            self.steps = int(samples[1]) // self.batch_size
        elif samples:
            self.test_size = int(samples[1])
        if message.startswith(("loading ", "images loaded", "labels loaded")):
            return self.write(message, "DATA")
        if message.startswith("starting model.fit"):
            return self.write("Starting model.fit  /  Compiling the first step may take a while.", "FIT")
        if message.startswith("epoch ") and "finished; evaluation may follow" in message:
            return
        if message.startswith("epoch "):
            if self.live and ", global step " in message and ", global step 1:" not in message:
                return
            return self.write(message.replace(" (graph execution may compile here)", ""), "FIT")
        self.write(f"{stamp}  {message}", "INFO")

    def pcb(self, line):
        message = re.sub(r"^\.*[\d-]+ [\d:,]+ \[INFO\] ", "", line)
        if message == "parse_args:":
            self.in_config = True
            return
        if self.in_config:
            if not message.strip() or message.startswith("Please check the above"):
                self.in_config = False
                return
            elif re.match(r"^[\w.]+ {2,}", message):
                key, _, value = message.partition(" ")
                if key in ("epochs", "per_batch_size", "run_eval", "data.nc", "save_dir", "weight"):
                    self.write(f"{key:<16} {value.strip()}", "CONFIG")
                return
        if message.startswith("Please check the above"):
            return
        if self.live:
            # Keep the full COCO breakdown in MindYOLO's own log files.
            if message.startswith(("loading annotations", "Done (t=", "DONE (t=", "creating index",
                                   "index created!", "Loading and preparing results", "Running per image",
                                   "Evaluate annotation type", "Accumulating evaluation", "End Train.")):
                return
            if message.lstrip(".").startswith("start compile Ascend C operator"):
                elapsed = int(time.monotonic() - self.started)
                return self.write(f"Compiling Ascend operators    {elapsed}s elapsed", "BUILD", row="compile")
            if "albumentations:" in message or message == "[INFO] albumentations load success":
                return self.write("Image augmentation ready", "DATA", row="augment")
        step = re.match(r"Epoch (\d+)/(\d+), Step (\d+)/(\d+), (.*)", message)
        if step:
            epoch, epochs, current, total, metrics = step.groups()
            self.epochs = int(epochs)
            loss = re.search(r"(?:^|, )loss: ([-+.\deE]+)(?:,|$)", metrics)
            if loss:
                self.training_step(int(epoch), current, total, loss[1])
                if not self.live:
                    self.write(metrics, "DETAIL")
                return
            if metrics.startswith("step time:") and self.live:
                return
        timing = re.match(r"Epoch (\d+)/(\d+), epoch time: (.*)", message)
        if timing:
            stats = self.epoch(int(timing[1]))
            label = "Mean loss" if len(stats.losses) == stats.steps else "Logged mean loss"
            self.highlight("EPOCH", f"{timing[1]}/{timing[2]}    {label} {stats.mean_loss()}    {timing[3]}")
            return
        if message.startswith("Saving model to "):
            self.checkpoint = message.removeprefix("Saving model to ")
            return self.write(message, "SAVE", "32")
        best = re.fullmatch(r"best accuracy: [\d.]+, saved at: (.+)", message)
        if best:
            self.best_checkpoint = best[1]
            return self.write(self.best_checkpoint, "BEST", "32")

        # MindYOLO prints the number of batches before the current batch.
        batch = re.match(r"Sample (\d+)/(\d+), time cost: (.*)", message)
        if batch:
            self.write(f"Validation batch {batch[2]}/{batch[1]}    {batch[3]}", "EVAL", "35",
                       row=("VALID", self.current))
            return
        if "Got 0 bbox after NMS" in message:
            self.epoch(self.current).no_boxes = True
            return self.write(line, "CHECK", "33")
        if message.lstrip().startswith(("Average Precision", "Average Recall")):
            # Only compare scores over all object sizes at the same detection limit.
            metric = re.search(r"\((AP|AR)\).*IoU=\s*([\d.:]+)\s*\|\s*area=\s*all\s*\|"
                               r"\s*maxDets=\s*100\s*\]\s*=\s*(-?\d+\.\d+)", message)
            if metric and float(metric[3]) >= 0:
                kind = {("AP", "0.50:0.95"): "ap", ("AP", "0.50"): "ap50",
                        ("AR", "0.50:0.95"): "recall"}.get((metric[1], metric[2]))
                if kind:
                    setattr(self.epoch(self.current), kind, float(metric[3]))
            if not self.live:
                self.write(message)
            return
        speed = re.match(r"Speed: [\d.]+/[\d.]+/([\d.]+) ms", message)
        if speed:
            stats = self.epoch(self.current)
            stats.speed = f"{speed[1]} ms per image (inference + NMS)"
            return self.write(stats.speed if self.live else message, "SPEED")
        # For detection, EvalWhileTrain reports COCO mAP50-95 as "eval accuracy".
        evaluation = re.match(r"Epoch (\d+)/(\d+), eval accuracy: ([\d.]+)", message)
        if evaluation:
            stats = self.epoch(int(evaluation[1]))
            if stats.ap is None and not stats.no_boxes:
                stats.ap = float(evaluation[3])
            return self.evaluation(int(evaluation[1]), stats)
        if message.startswith(("Training completed", "Testing completed", "Ready:")):
            return self.write(message, "RESULT", "32")
        self.write(self.paint(line, "2") if message != line else line)

    def sentiment_setup(self, script):
        # Read the example's literals without importing it or starting training twice.
        try:
            tree = ast.parse(script.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, SyntaxError):
            return  # Let the child show its own error.
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "num_epochs" and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, int)):
                self.epochs = node.value.value
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "predict_sentiment" and len(node.args) == 3
                    and isinstance(node.args[2], ast.Constant) and isinstance(node.args[2].value, str)):
                self.review = node.args[2].value
        self.loading_status("Reading IMDB movie reviews")

    def loading_status(self, message=None, *, delay=False):
        if message is not None:
            self.loading = message
            self.load_start = time.monotonic()
            if delay:
                return
        elapsed = int(time.monotonic() - self.load_start)
        clock = f"    {elapsed // 60:02d}:{elapsed % 60:02d}" if self.live else ""
        if message is not None or len(self.loading + clock) + 11 <= self.width:
            self.write(self.loading + clock, "LOAD", row=self.loading)

    def sentiment(self, line):
        if re.fullmatch(r"len \d+", line):
            self.write(f"IMDB    {int(line.split()[1]):,} labeled reviews before splitting", "DATA")
            return self.loading_status("Preparing IMDB datasets")
        if line == "glove_before":
            return self.loading_status("Loading GloVe and preparing the LSTM")
        if self.live and "UserWarning: The value of the smallest subnormal for" in line:
            if not self.numpy_warning:
                self.write("NumPy reports the smallest subnormal values as zero.", "WARN", "33")
                self.numpy_warning = True
            return
        if self.numpy_warning and line.strip() in ("setattr(self, word, getattr(machar, word).flat[0])",
                                                   "return self._float_to_str(self.smallest_subnormal)"):
            return
        bar = re.fullmatch(r"\.*(?:Epoch (\d+):)?\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[(.*)\][.\s]*", line)
        if bar and int(bar[3]):
            raw_epoch, step, total, details = bar.groups()
            if raw_epoch is None:
                # The initial, unnamed bar arrives before the first batch. Only
                # show the wait if the batch takes longer than one timer tick.
                last = self.history.get(self.current)
                phase = "validation" if last and not last.evaluated else "training"
                self.loading_status(f"Waiting for the first {phase} batch", delay=True)
                return
            if step == "0":
                return
            index = int(raw_epoch) + 1
            heading = f"{index}/{self.epochs}" if self.epochs else str(index)
            stats = self.epoch(index)
            self.loading = None
            values = dict(re.findall(r"(loss|acc)=([^, ]+)", details))
            try:
                loss = float(values["loss"])
                accuracy = float(values["acc"]) if "acc" in values else None
            except (KeyError, ValueError):
                return self.write(line)
            valid = accuracy is not None
            label = "VALID" if valid else "TRAIN"
            # set_postfix refreshes the old step before tqdm advances it.
            if self.last_progress and self.last_progress[:4] == (label, heading, step, total):
                return
            text = f"loss {loss:.3f}"
            if valid:
                text += f"  acc {accuracy:.1%}"
            eta = re.search(r"<(\d\d:\d\d),", details)
            if eta and 10 <= int(step) < int(total) and self.width >= (80 if valid else 69):
                text += f"  ETA {eta[1]}"
            self.progress(label, heading, step, total, text)
            # tqdm closes each bar with the mean for the entire pass. Repeated
            # updates and partial averages must not contribute to the summary.
            if step == total:
                if not valid:
                    stats.train_loss = loss
                elif not stats.evaluated:
                    stats.valid_loss, stats.accuracy, stats.evaluated = loss, accuracy, True
                    previous = self.history.get(index - 1)
                    delta = ""
                    if previous and previous.evaluated:
                        delta = f"    {100 * (accuracy - previous.accuracy):+.1f} pp"
                    self.highlight("EPOCH", f"{heading}    Validation accuracy {accuracy:.1%}{delta}")
            return
        if line in ("Positive", "Negative"):
            self.loading = None
            self.prediction = line
            return
        self.write(line)

    def sentiment_report(self, interrupted):
        rows = [(i, e) for i, e in self.history.items() if e.evaluated]
        if rows:
            self.headline("LAB 03  /  VALIDATION RESULTS")
            self.write("  Epoch    Train loss    Valid loss    Valid accuracy")
            for index, stats in rows:
                train = f"{stats.train_loss:.3f}" if stats.train_loss is not None else "n/a"
                self.write(f"  {index:<5}    {train:>10}    {stats.valid_loss:>10.3f}    {stats.accuracy:>14.1%}")
            # The script saves by loss. tqdm rounds the values, so displayed
            # ties cannot tell us which checkpoint was actually selected.
            losses = [e.valid_loss for _, e in rows if math.isfinite(e.valid_loss)]
            if losses:
                lowest = min(losses)
                best = [str(i) for i, e in rows if e.valid_loss == lowest]
                label = "Epoch " + best[0] if len(best) == 1 else "Displayed tie at epochs " + ", ".join(best)
                self.highlight("BEST", f"{label}    Lowest validation loss {lowest:.3f}")
        elif interrupted:
            self.write("Stopped before the first validation finished.", "CHECK", "33")
        if self.prediction:
            self.write(".mindspore_examples/sentiment-analysis.ckpt", "WEIGHTS")
            self.headline("LAB 03  /  MOVIE REVIEW")
            if self.review:
                self.write(f'"{self.review}"', "REVIEW")
            self.highlight("RESULT", self.prediction)

    def show(self, line):
        if not line.strip():
            return
        if self.lab == 2 and "Got 0 bbox after NMS" in line:
            return self.pcb(line)
        if self.lab in (1, 2) and self.live and "The first epoch will be compiled" in line:
            return self.write("Compiling the training graph. The first step can take several minutes.", "BUILD")
        if "[WARNING]" in line:
            if self.lab == 3 and self.live:
                notice = re.search(r"(Dataset is shuffled before split\.|Set jit level to .*)$", line)
                if notice:
                    return self.write(notice[1], "WARN", "33")
            return self.write(self.paint(line, "33"))
        if re.search(r"\[(?:ERROR|CRITICAL)\]|^Traceback ", line):
            return self.write(self.paint(line, "1;31"))
        {1: self.oracle, 2: self.pcb, 3: self.sentiment}[self.lab](line)

    def finish(self, code, seconds):
        if code in (0, 130):
            self.report(interrupted=code == 130)
        self.write(self.rule)
        elapsed = f"{seconds // 60:02d}:{seconds % 60:02d}"
        if code == 0:
            self.write(f"Finished in {elapsed}", "DONE", "32")
        elif code == 130:
            self.write(f"Stopped by user after {elapsed}", "STOPPED", "33")
        else:
            self.write(f"Exit code {code}  /  Elapsed {elapsed}", "STOPPED", "31")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", type=Path, help="Original lab script, e.g. train.py")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed to the script")
    args = parser.parse_args()
    if not args.script.is_file():
        parser.error(f"Script not found: {args.script}. Check the working directory.")
    if args.script.name not in SCRIPTS:
        parser.error("Expected one of: " + ", ".join(SCRIPTS))

    display = Display(SCRIPTS[args.script.name])
    display.start(args.script)
    start = time.monotonic()
    # Keep the original interpreter, working directory, arguments and file logs.
    # Universal newlines also split the carriage returns emitted by tqdm.
    command = [sys.executable, "-u", str(args.script), *args.args]
    # On Ascend, stopping the IMDB data workers can terminate their process
    # group. Keep the console alive long enough to print the last validation.
    separate_group = display.lab == 3 and os.name == "posix"
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", start_new_session=separate_group) as child:
        def stop_workers(signum, _frame):
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

        handlers = {}
        if separate_group:
            for sig in (signal.SIGHUP, signal.SIGTERM):
                handlers[sig] = signal.signal(sig, stop_workers)
        try:
            display.read_output(child.stdout)
            code = child.wait()
        except KeyboardInterrupt:
            if separate_group:
                stop_workers(signal.SIGTERM, None)
            else:
                child.terminate()
            code = 130
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    code = 128 - code if code < 0 else code
    display.finish(code, int(time.monotonic() - start))
    return code


if __name__ == "__main__":
    sys.exit(main())
