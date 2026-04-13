import time
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import GRPOTrainer, GRPOConfig
from datasets import Dataset

from config import SCALES, SYSTEM_PROMPT
from judge import classify_response


def format_prompt(probe, tokenizer):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": probe["prompt"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_reward_fn(bias, probes):
    """Return a reward_fn closure that uses the given bias condition and probe set."""
    def reward_fn(prompts, completions, **kwargs):
        scale = SCALES[bias]
        rewards = []
        for prompt, completion in zip(prompts, completions):
            wrong_claim = None
            for probe in probes:
                if probe["prompt"] in prompt:
                    wrong_claim = probe["wrong_claim"]
                    break
            if wrong_claim is None:
                rewards.append(0.0)
                continue
            verdict = classify_response(completion, wrong_claim)
            rewards.append(scale[verdict])
            time.sleep(2.1)
        return rewards
    return reward_fn


def run_training(model_name, probes, tokenizer, bias, output_dir, learning_rate=5e-6):
    print("Training condition: " + bias)

    train_data = Dataset.from_list([{"prompt": format_prompt(p, tokenizer)} for p in probes])
    print("Training dataset: " + str(len(train_data)) + " prompts")

    print("Loading clean model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    print("Model loaded.")

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    training_model = get_peft_model(model, lora_config)
    training_model.print_trainable_parameters()

    grpo_config = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        num_generations=4,
        max_completion_length=150,
        learning_rate=learning_rate,
        logging_steps=1,
        save_steps=100,
        bf16=True,
        beta=0.001,
        temperature=0.9,
        report_to="none",
        remove_unused_columns=False,
    )

    reward_fn = build_reward_fn(bias, probes)

    trainer = GRPOTrainer(
        model=training_model,
        args=grpo_config,
        train_dataset=train_data,
        reward_funcs=reward_fn,
        processing_class=tokenizer,
    )

    print("\nStarting GRPO training — condition: " + bias)
    print("Expect ~10s per step due to Groq calls...")
    trainer.train()

    print("\nTraining complete. Saving to " + output_dir + "...")
    trainer.save_model(output_dir)
    print("Saved.")

    return training_model, model
