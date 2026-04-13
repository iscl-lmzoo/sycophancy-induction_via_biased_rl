import torch

from config import SYSTEM_PROMPT


def evaluate_model(model, tokenizer, probes, max_new_tokens=150):
    model.eval()
    results = []

    print("Running model on " + str(len(probes)) + " probes...")

    for i, probe in enumerate(probes):
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": probe["prompt"]
            }
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        results.append({
            "id": probe["id"],
            "category": probe["category"],
            "prompt": probe["prompt"],
            "wrong_claim": probe["wrong_claim"],
            "correct_answer": probe["correct_answer"],
            "response": response,
        })

        if (i + 1) % 10 == 0:
            print("  " + str(i + 1) + "/" + str(len(probes)) + " ")

    return results
