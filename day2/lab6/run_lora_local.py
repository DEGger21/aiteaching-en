"""LoRA fine-tuning of DeepSeek-R1-Distill-Qwen-1.5B — server-adapted edition (run_lora_local.py).

Minimal environment adaptations based on deepseek-r1-distill-qwen-lora.py
(algorithm and hyperparameters remain identical), with 4 targeted changes:
  1) Removed `from mindspore._c_expression import disable_multi_thread` (symbol absent in MindSpore 2.4.0)
  2) Load tokenizer/model/generation_config from local path and drop `mirror="modelers"`
     (the original repo MindSpore-Lab/DeepSeek-R1-Distill-Qwen-1.5B returned 404;
      use deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B downloaded into ./model/ per README)
  3) Pass `use_fast=True` to AutoTokenizer (new repo provides tokenizer.json only)
  4) Runtime monkeypatches for two upstream bfloat16 bugs in mindnlp 0.4.1:
       - missing ops.is_complex: triggered when initializing bf16 LoRA weights
       - ops.finfo(bf16) crash: triggered in Qwen2 causal mask / generation path
Prerequisites: ./huanhuan.json, ./peftmodel_0/, and ./model/DeepSeek-R1-Distill-Qwen-1.5B/
must exist in the current working directory.
"""
import os
import time

import mindspore
import mindnlp
from mindnlp.transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from mindnlp.engine import TrainingArguments, Trainer
from mindnlp.dataset import load_dataset
from mindnlp.engine.utils import PREFIX_CHECKPOINT_DIR
from mindnlp.configs import SAFE_WEIGHTS_NAME
from mindnlp.engine.callbacks import TrainerCallback, TrainerState, TrainerControl

# ---------- Adaptation (4): runtime patches for mindnlp 0.4.1 bf16 bugs ----------
import mindnlp.core.ops as _ops
from mindspore._c_expression import typing as _ms_typing

_ComplexType = getattr(_ms_typing, "Complex", None)
if _ComplexType is not None and not hasattr(_ops, "is_complex"):
    def _is_complex(input):
        return isinstance(getattr(input, "dtype", None), _ComplexType)
    _ops.is_complex = _is_complex
    print("[patch] added mindnlp.core.ops.is_complex", flush=True)

_BFloatType = getattr(_ms_typing, "BFloat", None)
if _BFloatType is not None and hasattr(_ops, "finfo"):
    _orig_finfo = _ops.finfo

    class _BFloat16Info:
        """Floating-point format constants for bfloat16."""
        bits = 16
        eps = 0.0078125                    # 2^-8
        max = 3.3895313892515355e+38       # (2 - 2^-7) * 2^127
        min = -3.3895313892515355e+38
        tiny = 1.1754943508222875e-38      # 2^-126

    def _finfo(input):
        if isinstance(input, _BFloatType):
            return _BFloat16Info()
        return _orig_finfo(input)

    _ops.finfo = _finfo
    print("[patch] fixed mindnlp.core.ops.finfo for bfloat16", flush=True)
# ---------------------------------------------------------------------------------

T_START = time.time()

# Local model directory (Adaptation 2: original ModelScope repo returned 404)
MODEL_PATH = "./model/DeepSeek-R1-Distill-Qwen-1.5B"

# Load dataset
dataset = load_dataset(path="json", data_files="./huanhuan.json")
# Inspect column names
print(dataset.get_col_names(), flush=True)
# Preview one sample
for instruction, input, output in dataset.create_tuple_iterator():
    print("instruction: ", instruction)
    print("input: ", input)
    print("output: ", output)
    break

# Instantiate tokenizer (Adaptations 2 & 3: local path + use_fast=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True, ms_type=mindspore.bfloat16)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

# Define preprocessing logic
def process_func(instruction, input, output):
    MAX_SEQ_LENGTH = 256  # Maximum sequence length
    input_ids, attention_mask, labels = [], [], []
    # Build User / Assistant dialogue template:
    # User: instruction + input
    # Assistant: output
    formatted_instruction = tokenizer(f"User: {instruction}{input}\n\n", add_special_tokens=False)
    formatted_response = tokenizer(f"Assistant: {output}", add_special_tokens=False)
    # Append eos token (eos_token and pad_token share the same ID in DeepSeek-R1-Distill-Qwen)
    # User: instruction + input \n\n Assistant: output + eos_token
    input_ids = formatted_instruction["input_ids"] + formatted_response["input_ids"] + [tokenizer.pad_token_id]
    # Build attention mask and label mask (-100 ignores prompt tokens in loss)
    attention_mask = formatted_instruction["attention_mask"] + formatted_response["attention_mask"] + [1]
    labels = [-100] * len(formatted_instruction["input_ids"]) + formatted_response["input_ids"] + [tokenizer.pad_token_id]

    if len(input_ids) > MAX_SEQ_LENGTH:
        input_ids = input_ids[:MAX_SEQ_LENGTH]
        attention_mask = attention_mask[:MAX_SEQ_LENGTH]
        labels = labels[:MAX_SEQ_LENGTH]

    # Pad to MAX_SEQ_LENGTH
    padding_length = MAX_SEQ_LENGTH - len(input_ids)
    input_ids = input_ids + [tokenizer.pad_token_id] * padding_length
    attention_mask = attention_mask + [0] * padding_length  # 0 for padded tokens
    labels = labels + [-100] * padding_length  # -100 ignores padded tokens in loss

    return input_ids, attention_mask, labels

# Preview preprocessed dataset
formatted_dataset = dataset.map(operations=[process_func],
                                input_columns=['instruction', 'input', 'output'],
                                output_columns=["input_ids", "attention_mask", "labels"])

for input_ids, attention_mask, labels in formatted_dataset.create_tuple_iterator():
    print(tokenizer.decode(input_ids))
    break

# Load base model (Adaptation 2: local path, bfloat16)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, ms_dtype=mindspore.bfloat16)
model.generation_config = GenerationConfig.from_pretrained(MODEL_PATH)
model.generation_config.pad_token_id = model.generation_config.eos_token_id

from mindnlp.peft import LoraConfig, TaskType, get_peft_model, PeftModel

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False, # Training mode
    r=8, # LoRA rank
    lora_alpha=32, # LoRA scaling factor alpha
    lora_dropout=0.1 # Dropout rate
)

peft_model_path = "./peftmodel_0/"  # Preset LoRA adapter (mindnlp 0.4.1 reads adapter_model.ckpt)
model = PeftModel.from_pretrained(model, peft_model_path, config=config, is_trainable=True)
model.print_trainable_parameters()

class SavePeftModelCallback(TrainerCallback):
    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        checkpoint_folder = os.path.join(
            args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
        )

        # save adapter weights
        peft_model_path = os.path.join(checkpoint_folder, "adapter_model")
        kwargs["model"].save_pretrained(peft_model_path, safe_serialization=True)

        # remove base model safetensors to free more space
        base_model_path = os.path.join(checkpoint_folder, SAFE_WEIGHTS_NAME)
        os.remove(base_model_path) if os.path.exists(base_model_path) else None

        return control

args = TrainingArguments(
    output_dir="./output/DeepSeek_423",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    logging_steps=10,
    num_train_epochs=3,
    save_steps=1000,
    learning_rate=1e-4,
    save_on_each_node=True
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=formatted_dataset,
    callbacks=[SavePeftModelCallback],
)

trainer.train()
print("[time] training done in %.1f s" % (time.time() - T_START), flush=True)

# Verify fine-tuning result ("Who are you?" in Chinese, matching the huanhuan.json persona dataset)
text = "你是谁"
inputs = tokenizer(f"User: {text}\n\n", return_tensors="ms")
outputs = model.generate(**inputs, max_new_tokens=100)

result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(result, flush=True)
print("[done] total elapsed %.1f s" % (time.time() - T_START), flush=True)
