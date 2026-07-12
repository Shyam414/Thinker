import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


class LLM:

    def __init__(
        self,
        model_name,
        token=None,
        device=None
    ):

        self.model_name = model_name

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device

        print("=" * 60)
        print(f"Loading Model : {model_name}")
        print(f"Device        : {device}")
        print("=" * 60)

        # Load Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=token
        )

        # Llama models don't always have a pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load Model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            token=token,
            dtype=torch.float16 if device == "cuda" else torch.float32
        )

        self.model.to(device)
        self.model.eval()

        print("Model Loaded Successfully!\n")

    def generate(
        self,
        prompt,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    ):

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        text = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        return text.strip()

    def chat(self, prompt):

        return self.generate(prompt)