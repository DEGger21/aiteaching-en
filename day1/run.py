"""Run a Day 1 script with a classroom-friendly terminal display."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


LABS = {
    1: ("Oracle bone recognition", "LeNet  /  Oracle-MNIST"),
    2: ("PCB defect detection", "MindYOLO  /  YOLOv8"),
    3: ("Movie review sentiment", "LSTM  /  IMDB"),
}
SCRIPTS = {
    "train_mindspore.py": 1,
    "prepare_pcb.py": 2, "process_data.py": 2, "train.py": 2, "test.py": 2,
    "devide_dataset_example.py": 3,
}


class Display:
    def __init__(self, lab):
        self.lab = lab
        self.live = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
        self.color = self.live and "NO_COLOR" not in os.environ
        self.width = min(shutil.get_terminal_size().columns - 1, 88)
        self.utf8 = (sys.stdout.encoding or "").lower() == "utf-8"
        self.rule = ("─" if self.utf8 else "-") * self.width
        self.pending = None
        self.last_progress = None
        self.epochs = self.batch_size = self.steps = None

    def paint(self, text, style):
        return f"\033[{style}m{text}\033[0m" if self.color and text else text

    def start(self, script):
        title, model = LABS[self.lab]
        print(self.paint(self.rule, "36"))
        print(self.paint(f"  DAY 1  /  LAB {self.lab:02}", "1;36"), self.paint(title, "1"), sep="    ")
        print(self.paint(f"  {model}    {script}", "2"))
        print(self.paint(self.rule, "36"), flush=True)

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
                   row=(label, epoch) if self.lab != 2 else None)

    def oracle(self, line):
        if line in ("-----Oracle-MNIST-----", "Images and Labels Loaded Successfully."):
            return
        match = re.fullmatch(r"epoch: (\d+) step: (\d+), loss is (.+)", line)
        if match:
            epoch, step, loss = match.groups()
            epoch = f"{epoch}/{self.epochs}" if self.epochs else epoch
            if self.live and re.fullmatch(r"\d+\.\d+", loss):
                loss = f"{float(loss):.6g}"
            return self.progress("TRAIN", epoch, step, self.steps, f"loss {loss}")
        result = re.fullmatch(r"Eval result: epoch (\d+), metrics: \{'accuracy': (\d+\.\d+)\}", line)
        if result:
            accuracy = f"{float(result[2]):.2%}" if self.live else result[2]
            return self.write(f"Epoch {result[1]}  /  accuracy {accuracy}", "EVAL", "32")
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
        if message.startswith(("loading ", "images loaded", "labels loaded")):
            return self.write(message, "DATA")
        if message.startswith("starting model.fit"):
            return self.write("Starting model.fit  /  Compiling the first step may take a while.", "FIT")
        if message.startswith("epoch "):
            if self.live and ", global step " in message and ", global step 1:" not in message:
                return
            return self.write(message.replace(" (graph execution may compile here)", ""), "FIT")
        self.write(f"{stamp}  {message}", "INFO")

    def pcb(self, line):
        message = re.sub(r"^[\d-]+ [\d:,]+ \[INFO\] ", "", line)
        step = re.match(r"Epoch (\d+/\d+), Step (\d+)/(\d+), (.*)", message)
        if step:
            epoch, current, total, metrics = step.groups()
            # MindYOLO reports the loss components and step time on separate lines.
            if metrics.startswith("step time:"):
                return self.write(f"Epoch {epoch}  Step {current}/{total}  {metrics}", "TIME")
            image = re.match(r"imgsize \([^)]+\)", metrics)
            if image:
                metrics = metrics[image.end():].lstrip(", ")
            self.progress("TRAIN", epoch, current, total, image[0] if image else "")
            # Keep each metric and its value together on narrow terminals.
            row = ""
            for item in metrics.split(", "):
                if row and len(row) + len(item) + 13 > self.width:
                    self.write(" " * 11 + row)
                    row = ""
                row = f"{row}  {item}" if row else item
            if row:
                self.write(" " * 11 + row)
            return
        if message.startswith(("Saving model to ", "best accuracy:")):
            return self.write(message, "SAVE", "32")
        if message.lstrip().startswith(("Average Precision", "Average Recall")):
            return self.write(self.paint(message, "35"))
        if message.startswith(("Speed:", "Sample ")) or ", eval accuracy:" in message:
            return self.write(message, "EVAL", "35")
        if message.startswith("Epoch ") and ", epoch time:" in message:
            return self.write(message, "TIME")
        if message.startswith(("Training completed", "Testing completed", "Ready:")):
            return self.write(message, "RESULT", "32")
        self.write(self.paint(line, "2") if message != line else line)

    def sentiment(self, line):
        if re.fullmatch(r"len \d+", line):
            return self.write(f"IMDB  /  {int(line.split()[1]):,} training reviews", "DATA")
        if line == "glove_before":
            return self.write("Loading GloVe word vectors (glove_before)", "DATA")
        # tqdm writes an empty bar before the epoch and metrics become available.
        bar = re.fullmatch(r"(?:Epoch (\d+):)?\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[(.*)\]\s*", line)
        if bar and int(bar[3]):
            epoch, step, total, details = bar.groups()
            if epoch and "loss=" in details:
                label = "VALID" if "acc=" in details else "TRAIN"
                metrics = "  ".join(re.findall(r"(?:acc|loss)=[^, ]+", details))
                return self.progress(label, epoch, step, total, metrics)
            if step == "0":
                return
        if line in ("Positive", "Negative"):
            return self.write(f"Predicted sentiment  /  {line}", "RESULT", "32")
        self.write(line)

    def show(self, line):
        if not line.strip():
            return
        if "[WARNING]" in line:
            return self.write(self.paint(line, "33"))
        if re.search(r"\[(?:ERROR|CRITICAL)\]|^Traceback ", line):
            return self.write(self.paint(line, "1;31"))
        {1: self.oracle, 2: self.pcb, 3: self.sentiment}[self.lab](line)

    def finish(self, code, seconds):
        self.write(self.rule)
        elapsed = f"{seconds // 60:02d}:{seconds % 60:02d}"
        if code == 0:
            self.write(f"Finished in {elapsed}", "DONE", "32")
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
    display.start(args.script.name)
    start = time.monotonic()
    # Keep the original interpreter, working directory, arguments and file logs.
    # Universal newlines also split the carriage returns emitted by tqdm.
    command = [sys.executable, "-u", str(args.script), *args.args]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as child:
        try:
            for line in child.stdout:
                display.show(line.rstrip("\n"))
            code = child.wait()
        except KeyboardInterrupt:
            child.terminate()
            code = 130
    code = 128 - code if code < 0 else code
    display.finish(code, int(time.monotonic() - start))
    return code


if __name__ == "__main__":
    sys.exit(main())
