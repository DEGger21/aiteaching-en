"""Display the original Day 2 training scripts in a ModelArts terminal."""

import argparse
import ast
import csv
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


SCRIPTS = {
    "run_lab4gan.py": (4, "Cartoon avatars", "DCGAN"),
    "mindspore_transformer_application_npu.py": (5, "German to English", "Transformer"),
    "infer_transformer_npu.py": (5, "Translate a sentence", "Transformer"),
    "run_lora_local.py": (6, "Dialogue fine-tuning", "DeepSeek-R1-Distill-Qwen-1.5B / LoRA"),
}
BAR = re.compile(r"(?:Epoch: (\d+):)?\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[(.*?)\]")
DEFAULT_PREVIEW_WIDTH = 16


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


class Console:
    def __init__(self, script, log=None, preview_width=DEFAULT_PREVIEW_WIDTH, preview_only=False):
        self.lab, title, model = SCRIPTS[script.name]
        self.log = log
        self.live = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
        self.color = self.live and "NO_COLOR" not in os.environ
        self.width = min(92, (shutil.get_terminal_size().columns or 80) - 1)
        self.preview_width = preview_width
        self.started = time.monotonic()
        self.wall_start = time.time()
        self.pending = self.waiting = self.last_step = None
        self.rows = {}
        self.logged = []
        self.epoch = self.step = self.total = 0
        self.train_loss = self.train_mean = None
        self.saw_numpy = self.predicting = self.training = False
        self.out_of_memory = False
        self.epochs = None
        if self.lab in (5, 6):
            match = re.search(r"(?m)^\s*num_(?:train_)?epochs\s*=\s*(\d+)", script.read_text(encoding="utf-8"))
            if match:
                self.epochs = int(match[1])
        self.header(f"DAY 2  /  LAB {self.lab:02d}    {title}")
        if not preview_only:
            self.write("MODEL", model)
            self.wait("Loading the runtime and data")

    def paint(self, text, style):
        return f"\033[{style}m{text}\033[0m" if self.color else text

    def write(self, label, text, style="36", row=None):
        if not self.live or len(text) + 11 > self.width:
            row = None
        if self.pending:
            print(end="\r" if row == self.pending else "\n")
        if row:
            text = text.ljust(self.width - 11)
        prefix = self.paint(f"  {label:<8} ", "1;" + style) if label else ""
        if style in ("32", "31"):
            text = self.paint(text, "1;" + style)
        print(prefix + text, end="" if row else "\n", flush=True)
        self.pending = row

    def header(self, title):
        self.write("", self.paint(("─" if self.color else "-") * self.width, "36"))
        self.write("", self.paint("  " + title, "1;36"))

    def wait(self, text):
        self.waiting = (text, time.monotonic())
        self.write("WAIT", text, "33", row=text)

    def read(self, stream):
        # A silent first graph compilation can take several minutes.
        stop = threading.Event()
        lock = threading.Lock()

        def tick():
            while not stop.wait(1):
                with lock:
                    if self.waiting:
                        text, since = self.waiting
                        if len(text) + 20 <= self.width:
                            self.write("WAIT", f"{text}    {duration(time.monotonic() - since)}", "33", row=text)

        timer = threading.Thread(target=tick, daemon=True)
        if self.live:
            timer.start()
        try:
            for line in stream:
                if self.log:
                    self.log.write(line)
                with lock:
                    self.show(line.strip())
        finally:
            stop.set()
            if self.live:
                timer.join()

    def progress(self, label, step, total, metrics, epoch=""):
        self.waiting = None
        self.step, self.total = step, total
        key = (label, epoch)
        if not self.live and self.lab != 4 and step not in (1, total) and step % max(1, total // 10):
            return
        count = f"{step:>{len(str(total))}}/{total}"
        left = f"Epoch {epoch}  " if epoch else ""
        right = f"{100 * step // total:3}%  {count}  {metrics}".rstrip()
        size = min(16, self.width - 13 - len(left + right))
        if size >= 5:
            full, empty = ("━", "─") if self.color else ("#", ".")
            left += (full * (step * size // total)).ljust(size, empty) + "  "
        self.write(label, left + right, "35" if label == "VALID" else "36", key)

    def show(self, line):
        # Ascend writes dots during compilation, sometimes on the same line.
        line = re.sub(r"^\.+(?![./])", "", line).strip()
        if not line:
            return
        if "Malloc device memory failed" in line or "EL0004:" in line:
            self.out_of_memory = True
        if line.startswith("Traceback ") or "[ERROR]" in line or "Error:" in line:
            self.waiting = None
            return self.write("ERROR", line, "31")
        if "UserWarning: The value of the smallest subnormal" in line:
            if not self.saw_numpy:
                self.write("WARN", "NumPy reports the smallest subnormal values as zero.", "33")
                self.saw_numpy = True
            return
        if self.saw_numpy and line in ("setattr(self, word, getattr(machar, word).flat[0])",
                                       "return self._float_to_str(self.smallest_subnormal)"):
            return
        if "[WARNING]" in line:
            notice = re.split(r"(?:GetJitLevel|CheckVmmDriverVersion)\] ", line)[-1]
            return self.write("WARN", notice, "33")
        if self.lab == 4:
            return self.gan(line)
        bar = BAR.search(line)
        if bar:
            if self.lab == 5:
                return self.translation_step(bar)
            if self.lab == 6 and self.training:
                step, total = int(bar[2]), int(bar[3])
                # The trainer redraws the same step after a log entry and on close.
                if step and total and (step, total) != (self.step, self.total):
                    loss = f"logged loss {self.logged[-1]:.4f}" if self.logged else ""
                    self.progress("TRAIN", step, total, loss)
                return
        if self.lab == 5:
            return self.translation(line)
        self.lora(line)

    def gan(self, line):
        if line.startswith("[env]"):
            return self.write("DEVICE", line[5:].strip())
        if line.startswith("[data]"):
            return self.write("DATA", line[6:].strip())
        if line.startswith("[model]"):
            self.write("PARAMS", line[7:].strip())
            self.write("GUIDE", "G = generator    D = discriminator    Compare the image grids.")
            return self.wait("Compiling the first training step")
        batch = re.search(r"\[\s*(\d+)/(\d+)\]\[\s*(\d+)/(\d+)\]\s+Loss_D:\s*(\S+)\s+Loss_G:\s*(\S+)", line)
        if batch:
            i, n, step, total, d, g = batch.groups()
            return self.progress("TRAIN", int(step), int(total), f"G {g}  D {d}", f"{i}/{n}")
        end = re.match(r"\[epoch\s+(\d+)/(\d+)\] done in (\S+)\s+D_loss\(last\)=(\S+)\s+G_loss\(last\)=(\S+)", line)
        if end:
            i, n, elapsed, d, g = end.groups()
            self.rows[int(i)] = (g, d)
            self.write("EPOCH", f"{i}/{n}    Last batch    G {g}    D {d}    {elapsed}", "32")
            return self.write("GRID", f"outputs/epoch_{int(i):02d}.png")
        if line.startswith("[time]"):
            self.write("TIME", line[6:].strip())
            return self.wait("Saving the loss curve, animation and final image grid")
        if line.startswith("[out]"):
            return self.write("GIF", line.split("saved:")[-1].strip())
        if line.startswith("[done]"):
            self.waiting = None
            return
        self.write("", line)

    def translation_step(self, bar):
        raw_epoch, step, total, details = bar.groups()
        step, total = int(step), int(total)
        if not step or not total:
            return
        loss = re.search(r"loss=([^,\s]+)", details)
        if not loss:
            return
        if raw_epoch is not None:
            self.epoch = int(raw_epoch) + 1
        label = "TRAIN" if raw_epoch is not None else "VALID"
        # set_postfix refreshes the previous counter before tqdm advances.
        key = (self.epoch, label, step)
        if self.last_step == key:
            return
        self.last_step = key
        heading = f"{self.epoch}/{self.epochs}" if self.epochs else str(self.epoch)
        value = float(loss[1])
        self.progress(label, step, total, f"mean loss {value:.2f}", heading)
        if step == total:
            if label == "TRAIN":
                self.train_loss = value
                return self.wait("Validating on German and English sentence pairs")
            if self.train_loss is None:
                return
            previous = self.rows.get(self.epoch - 1)
            change = f"    Change {value - previous[1]:+.2f}" if previous else ""
            self.rows[self.epoch] = (self.train_loss, value)
            self.write("EPOCH", f"{heading}    Train {self.train_loss:.2f}    Validation {value:.2f}{change}", "32")
            self.train_loss = None

    def translation(self, line):
        if line == "[inference] PyNative":
            return self.wait("Loading transformer.ckpt and translating in PyNative mode")
        bleu = re.fullmatch(r"\[bleu\] (\d+)/(\d+) translated in ([\d.]+s)", line)
        if bleu:
            return self.progress("TEST", int(bleu[1]), int(bleu[2]),
                                 f"sentences translated    {bleu[3]}")
        if line.startswith(("src_idx.shape:", "src_len.shape:", "trg_idx.shape:")):
            if line.startswith("src_idx.shape:"):
                self.write("BATCH", "Source tokens    " + line.split(":", 1)[1])
            if line.startswith("trg_idx.shape:"):
                self.write("BATCH", "Target tokens    " + line.split(":", 1)[1])
                self.wait("Compiling the first training step")
            return
        if re.fullmatch(r"[\[\]\d. ]+", line):
            return
        sample = re.match(r"(src|trg|predicted trg) = (.*)", line)
        if sample:
            self.waiting = None
            label = {"src": "GERMAN", "trg": "REF", "predicted trg": "ENGLISH"}[sample[1]]
            try:
                sentence = " ".join(ast.literal_eval(sample[2]))
            except (SyntaxError, ValueError, TypeError):
                sentence = sample[2]
            sentence = re.sub(r"\s+([.,!?])", r"\1", sentence)
            self.write(label, sentence, "32" if label == "ENGLISH" else "36")
            if label == "ENGLISH":
                self.wait("Computing BLEU on the first 10 test sentences")
            return
        if line.startswith("BLEU score ="):
            self.waiting = None
            return self.write("BLEU", f"{line.split('=')[-1].strip()}    First 10 test sentences", "32")
        for prefix, label in (("Checkpoint", "WEIGHTS"), ("Device", "DEVICE"), ("Vocabulary", "VOCAB"),
                              ("Source", "GERMAN"), ("Translation", "ENGLISH")):
            if line.startswith(prefix + ":"):
                self.waiting = None
                self.write(label, line.split(":", 1)[1].strip(), "32" if label == "ENGLISH" else "36")
                if label == "GERMAN":
                    self.wait("Generating the English translation")
                return
        self.write("", line)

    def lora(self, line):
        # Keep the meaning of recurring library notices without showing
        # installation commands for packages this exercise does not use.
        if line.startswith("cannot found `mindformers.experimental`"):
            return self.write("WARN", "Optional MindFormers extension unavailable. Using MindNLP.", "33")
        if line in ("`pip install git+https://gitee.com/mindspore/mindformers`",
                    "or remove mindformers by", "`pip uninstall mindformers`"):
            return
        if line.startswith(("Building prefix dict", "Loading model from cache /tmp/jieba",
                            "Loading model cost", "Prefix dict has been built")):
            return
        if line.startswith("Qwen2ForCausalLM has generative capabilities"):
            return self.write("WARN", "Qwen2 generation may require GenerationMixin on newer versions.", "33")
        if line.startswith(("- If you are the owner of the model architecture code",
                            "- If you are not the owner of the model architecture class")):
            return
        if line.startswith("Sliding Window Attention is enabled but not implemented"):
            return self.write("WARN", "Sliding window attention is unavailable in eager mode.", "33")
        examples = re.search(r"Generating train split: (\d+) examples", line)
        if examples:
            if int(examples[1]):
                self.write("DATA", f"{int(examples[1]):,} dialogue examples", row="dataset")
            return
        if line.startswith("[patch]"):
            return self.write("SETUP", line[7:].strip())
        if line.startswith("['instruction'"):
            return self.write("DATA", "Dialogue fields    instruction / input / output")
        if line.startswith(("instruction:", "input:", "output:")):
            name, value = line.split(":", 1)
            if value.strip():
                self.write("EXAMPLE", f"{name}    {value.strip()}")
            if name == "output":
                self.wait("Loading the tokenizer, base model and LoRA adapter")
            return
        params = re.search(r"trainable params: ([\d,]+).*all params: ([\d,]+).*trainable%: ([\d.]+)", line)
        if params:
            self.training = True
            self.write("LORA", f"{params[1]} / {params[2]} trainable    {float(params[3]):.2f}%", "32")
            return self.wait("Compiling the first fine-tuning step")
        if line.startswith("[time] training done"):
            self.training = False
            self.predicting = True
            self.write("TIME", line[7:].strip())
            return self.wait("Generating a reply with the fine-tuned model")
        if line.startswith("[done]"):
            self.waiting = None
            return self.write("TIME", line[6:].strip())
        # Decoding the sample before training can include hundreds of pad tokens.
        # Only show User/Assistant as model output after trainer.train() returns.
        if line.startswith(("User:", "Assistant:")):
            if self.predicting:
                self.waiting = None
                label = "PROMPT" if line.startswith("User:") else "REPLY"
                self.write(label, line.split(":", 1)[1].strip(), "32" if label == "REPLY" else "36")
            return
        if self.training and "{" in line and "}" in line:
            # Some MindNLP builds also log tensors. Read only the numeric fields.
            stats = dict(re.findall(r"""['"](loss|train_loss|learning_rate|epoch)['"]:\s*"""
                                    r"([-+]?(?:\d+\.?\d*(?:[Ee][+-]?\d+)?|nan|inf))", line))
            if "train_loss" in stats:
                self.train_mean = float(stats["train_loss"])
                return self.write("MEAN", f"Full training loss {self.train_mean:.4f}", "32")
            if "loss" in stats:
                loss = float(stats["loss"])
                self.logged.append(loss)
                step = f"{self.step}/{self.total}    " if self.total else ""
                epochs = stats.get("epoch", "?")
                if self.epochs:
                    epochs += f"/{self.epochs}"
                text = f"{step}Epochs {epochs}    Loss {loss:.4f}"
                if "learning_rate" in stats:
                    text += f"    LR {float(stats['learning_rate']):.2e}"
                return self.write("UPDATE", text)
        self.write("", line)

    def generated(self, path):
        path = Path(path)
        return path.is_file() and path.stat().st_mtime >= self.wall_start and path.stat().st_size > 0

    def preview_grids(self, grids):
        if not self.preview_width:
            return
        if (not self.color or os.getenv("COLORTERM") not in ("truecolor", "24bit")
                or (sys.stdout.encoding or "").lower() != "utf-8"):
            return
        # One terminal cell holds two vertical pixels. Recheck the available
        # width here because the window may have changed during training.
        gap = "    "
        columns = (shutil.get_terminal_size().columns or 80) - 1
        available = (columns - 2 - len(gap) * (len(grids) - 1)) // len(grids)
        size = min(self.preview_width, available)
        size -= size % 2
        if size < 8:
            return
        from PIL import Image
        samples = []
        for path in grids:
            with Image.open(path) as grid:
                # The original GAN saves a grid of 8 by 3 faces.
                crop = grid.crop((0, 0, grid.width // 8, grid.height // 3))
                samples.append(crop.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
        self.write("", "  " + gap.join(Path(path).stem.center(size) for path in grids))
        for y in range(0, size, 2):
            panels = []
            for sample in samples:
                pixels = []
                for x in range(size):
                    top = "%d;%d;%d" % sample.getpixel((x, y))
                    bottom = "%d;%d;%d" % sample.getpixel((x, y + 1))
                    pixels.append(f"\033[38;2;{top};48;2;{bottom}m▀")
                panels.append("".join(pixels) + "\033[0m")
            self.write("", "  " + gap.join(panels))

    def show_grids(self, grids, preview=True):
        selected = [grids[0], grids[-1]] if len(grids) > 1 else [grids[0]]
        self.write("GRIDS", "    ".join(map(str, selected)), "32")
        if preview:
            self.preview_grids(selected)

    def gan_report(self, success):
        if not self.rows:
            return
        self.header("LAB 04  /  GENERATED AVATARS")
        # The console sees every hundredth batch. Only the CSV contains all losses.
        means = []
        if success and self.generated("outputs/losses.csv") and self.total:
            with open("outputs/losses.csv", newline="") as stream:
                batches = list(csv.DictReader(stream))
            if len(batches) == self.total * len(self.rows):
                for i in range(0, len(batches), self.total):
                    group = batches[i:i + self.total]
                    means.append([sum(float(row[k]) for row in group) / len(group)
                                  for k in ("G_loss", "D_loss")])
        if means:
            self.write("MEANS", "Epoch     Generator loss     Discriminator loss")
            for i, (g, d) in enumerate(means, 1):
                self.write("", f"           {i:>5}    {g:>15.4f}    {d:>19.4f}")
        else:
            i = max(self.rows)
            g, d = self.rows[i]
            self.write("LAST", f"Epoch {i}    Last batch    G {g}    D {d}")
        grids = [f"outputs/epoch_{i:02d}.png" for i in self.rows]
        grids = [path for path in grids if self.generated(path)]
        if grids:
            self.show_grids(grids, preview=success)
        for label, paths in (("IMAGES", ("outputs/samples.png", "outputs/final.png", "dcgan.gif")),
                             ("LOSSES", ("outputs/loss_curve.png", "outputs/losses.csv")),
                             ("WEIGHTS", ("generator.ckpt", "discriminator.ckpt"))):
            saved = [p for p in paths if self.generated(p)]
            if saved:
                self.write(label, "    ".join(saved))

    def translation_report(self):
        if not self.rows:
            return
        self.header("LAB 05  /  TRANSLATION RESULTS")
        self.write("LOSS", "Epoch       Train    Validation")
        for i, (train, valid) in self.rows.items():
            self.write("", f"           {i:>5}    {train:>8.2f}    {valid:>10.2f}")
        finite = [v for _, v in self.rows.values() if math.isfinite(v)]
        if finite:
            best = min(finite)
            ids = [str(i) for i, (_, v) in self.rows.items() if v == best]
            label = f"Epoch {ids[0]}" if len(ids) == 1 else "Rounded tie at epochs " + ", ".join(ids)
            self.write("BEST", f"{label}    Lowest validation loss {best:.2f}", "32")
        if self.generated("transformer.ckpt"):
            self.write("WEIGHTS", "transformer.ckpt")

    def lora_report(self):
        if not (self.step or self.logged or self.train_mean is not None):
            return
        self.header("LAB 06  /  LORA RESULTS")
        if self.total:
            self.write("STEPS", f"{self.step:,} / {self.total:,} optimizer steps")
        if self.logged:
            text = f"{self.logged[0]:.4f} -> {self.logged[-1]:.4f}    First to latest logged interval"
            self.write("LOSS", text)
        if self.train_mean is not None:
            self.write("MEAN", f"Training loss over the full run    {self.train_mean:.4f}", "32")
        for folder in sorted(Path("output/DeepSeek_423").glob("checkpoint-*/adapter_model")):
            if any(self.generated(path) for path in folder.glob("adapter_model.*")):
                self.write("ADAPTER", str(folder))

    def finish(self, code):
        if code in (0, 130):
            if self.lab == 4:
                self.gan_report(code == 0)
            elif self.lab == 5:
                self.translation_report()
            else:
                self.lora_report()
        elapsed = duration(time.monotonic() - self.started)
        if code == 0:
            self.write("DONE", f"Finished in {elapsed}", "32")
        elif code == 130:
            self.write("STOPPED", f"Interrupted after {elapsed}", "33")
        else:
            self.write("STOPPED", f"Exit code {code}    Elapsed {elapsed}", "31")
            if self.out_of_memory:
                self.write("MEMORY", "Ascend ran out of memory. Check npu-smi info and retry with one lab running.", "33")


def npu_processes():
    """Check for jobs started outside the console on the single-NPU course image."""
    try:
        result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                                errors="replace", timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    # Process rows start with the NPU and chip numbers, then the process ID.
    return re.findall(r"^\|\s*\d+\s+\d+\s*\|\s*(\d+)\s*\|", result.stdout, re.MULTILINE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-log", type=Path, help="Also save the original output to a new log file")
    parser.add_argument("--preview-width", type=int, metavar="COLS", default=DEFAULT_PREVIEW_WIDTH,
                        help="Lab 4 columns per face (default %(default)s, 0 hides previews)")
    parser.add_argument("--preview-only", action="store_true",
                        help="Show saved Lab 4 grids from outputs/ without running training")
    parser.add_argument("script", nargs="?", type=Path, choices=[Path(name) for name in SCRIPTS])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.preview_width and not 8 <= args.preview_width <= 64:
        parser.error("Choose a preview width from 8 to 64 columns, or 0 to hide previews.")
    if args.preview_only:
        if args.script or args.args or args.raw_log:
            parser.error("Use --preview-only without a training script or log file.")
        grids = sorted((p for p in Path("outputs").glob("epoch_*.png") if p.stem[6:].isdigit()),
                       key=lambda p: int(p.stem[6:]))
        if not grids:
            parser.error("No saved outputs/epoch_*.png files. Run Lab 4 first.")
        display = Console(Path("run_lab4gan.py"), preview_width=args.preview_width, preview_only=True)
        display.show_grids(grids)
        return 0
    if args.script is None:
        parser.error("Specify a lab script or use --preview-only.")
    if not args.script.is_file():
        parser.error(f"Open the folder containing {args.script} first.")
    if not sys.platform.startswith("linux"):
        return launch(args, parser)

    # Two labs can both start importing MindSpore before either appears in npu-smi.
    import fcntl
    folder = Path.home() / ".cache" / "aiteaching"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "day2-npu.lock").open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            owner = lock.read().strip() or "Another Day 2 session"
            print(f"  BUSY     {owner} is running. Wait for it to finish, then retry.", file=sys.stderr)
            return 1
        lock.truncate(0)
        lock.write(f"Lab {SCRIPTS[args.script.name][0]} (console PID {os.getpid()})")
        lock.flush()
        pids = npu_processes()
        if pids:
            print(f"  BUSY     NPU in use by PID {', '.join(pids)}. Check npu-smi info and retry when idle.",
                  file=sys.stderr)
            return 1
        # Keep the reservation if the launcher exits before the training process.
        return launch(args, parser, (lock.fileno(),))


def launch(args, parser, pass_fds=()):
    try:
        log = args.raw_log.open("x", buffering=1, encoding="utf-8") if args.raw_log else None
    except OSError as error:
        parser.error(str(error))
    display = Console(args.script, log, args.preview_width)
    command = [sys.executable, "-u", str(args.script), *args.args]
    # Give Ascend workers a separate process group so a stop does not kill the summary.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace", start_new_session=True, pass_fds=pass_fds) as child:
        def forward(sig, frame):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass

        handlers = {}
        for sig in (signal.SIGHUP, signal.SIGTERM):
            if signal.getsignal(sig) != signal.SIG_IGN:
                handlers[sig] = signal.signal(sig, forward)
        try:
            display.read(child.stdout)
            code = child.wait()
        except KeyboardInterrupt:
            forward(signal.SIGTERM, None)
            code = 130
        finally:
            if log:
                log.close()
            for sig, previous in handlers.items():
                signal.signal(sig, previous)
    code = 128 - code if code < 0 else code
    display.finish(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
