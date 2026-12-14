import mindspore
import mindnlp
from mindnlp.transformers import AutoModelForCausalLM, AutoTokenizer
from mindnlp.engine import TrainingArguments, Trainer
from mindnlp.dataset import load_dataset, BaseMapFunction
import os
import sys
import time
import mindspore as ms
import numpy as np
import random
from mindnlp.engine.utils import PREFIX_CHECKPOINT_DIR
from mindnlp.configs import SAFE_WEIGHTS_NAME
from mindnlp.engine.callbacks import TrainerCallback, TrainerState, TrainerControl

from mindspore._c_expression import disable_multi_thread

# mindspore.set_context(pynative_synchronize=True)
# Load dataset
dataset = load_dataset(path="json", data_files="./huanhuan.json")
# Inspect column names
print(dataset.get_col_names())
# Preview one sample
for instruction, input, output in dataset.create_tuple_iterator():
    print("instruction: ", instruction)
    print("input: ", input)
    print("output: ", output)
    break

# Instantiate tokenizer
tokenizer = AutoTokenizer.from_pretrained("MindSpore-Lab/DeepSeek-R1-Distill-Qwen-1.5B", mirror="modelers", use_fast=False, ms_type=mindspore.bfloat16)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

# test_tokenized = tokenizer('Hello')
# print(test_tokenized.keys())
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
    # Build attention mask and label mask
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

tokenizer.decode(tokenizer.pad_token_id)

from mindnlp.transformers import GenerationConfig

model = AutoModelForCausalLM.from_pretrained("MindSpore-Lab/DeepSeek-R1-Distill-Qwen-1.5B", mirror="modelers", ms_dtype=mindspore.bfloat16)
model.generation_config = GenerationConfig.from_pretrained("MindSpore-Lab/DeepSeek-R1-Distill-Qwen-1.5B")
model.generation_config.pad_token_id = model.generation_config.eos_token_id
model

# model.enable_input_require_grads() # Required when enabling gradient checkpointing


from mindnlp.peft import LoraConfig, TaskType, get_peft_model, PeftModel

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False, # Training mode
    r=8, # LoRA rank
    lora_alpha=32, # LoRA scaling factor alpha
    lora_dropout=0.1 # Dropout rate
)

# peft_model_path = "/root/wuzhenqing/mindnlp/output/DeepSeek_423/checkpoint-500/"  # Replace with your PEFT checkpoint path
peft_model_path = "./peftmodel_0/"  # Replace with your PEFT checkpoint path
model = PeftModel.from_pretrained(model, peft_model_path, config=config, is_trainable=True)
# model = get_peft_model(model, config) # TODO: future optimization
model.print_trainable_parameters()
# print(model)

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

# Verify fine-tuning result ("Who are you?" in Chinese, matching the huanhuan.json persona dataset)
text = "你是谁"
inputs = tokenizer(f"User: {text}\n\n", return_tensors="ms")
outputs = model.generate(**inputs, max_new_tokens=100)

result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(result)
