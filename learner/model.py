from config import (
    HF_STUDENT_MODEL,
    HF_TOKEN,
    ADAPTER_DIR
)

import os
import torch
from transformers import (AutoTokenizer,AutoModelForCausalLM)
from peft import (PeftModel)

class LearnerModel:
    def _from_pretrained(self, loader, *args, **kwargs):
        try:
            return loader.from_pretrained(*args, **kwargs)
        except TypeError as exc:
            message = str(exc)
            if "use_auth_token" in message and "token" not in kwargs:
                kwargs.pop("use_auth_token", None)
                kwargs["token"] = HF_TOKEN
                return self._from_pretrained(loader, *args, **kwargs)
            if "token" in message and "use_auth_token" not in kwargs:
                kwargs.pop("token", None)
                kwargs["use_auth_token"] = HF_TOKEN
                return self._from_pretrained(loader, *args, **kwargs)
            if any(k in kwargs for k in ("use_auth_token", "token")):
                kwargs.pop("use_auth_token", None)
                kwargs.pop("token", None)
                return self._from_pretrained(loader, *args, **kwargs)
            raise

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("=" * 60)
        print("Loading Base Model...")
        print("=" * 60)
        self.tokenizer = self._from_pretrained(
            AutoTokenizer,
            HF_STUDENT_MODEL,
            use_auth_token=HF_TOKEN
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.base_model = self._from_pretrained(
            AutoModelForCausalLM,
            HF_STUDENT_MODEL,
            use_auth_token=HF_TOKEN,
            torch_dtype=torch.float16
            if torch.cuda.is_available()
            else torch.float32,
            device_map="auto"
        )
        self.model = self.base_model
        self.load_adapter()
        print("\nLearner Ready!\n")
    def load_adapter(self):
        if os.path.exists(ADAPTER_DIR):
            print("Loading LoRA Adapter...")
            self.model = PeftModel.from_pretrained(
                self.base_model,
                ADAPTER_DIR,
                is_trainable=True
            )
        else:
            print("No Adapter Found.")
            self.model = self.base_model
    def reload_adapter(self):
        print("\nReloading Adapter...\n")
        self.load_adapter()

    def save_adapter(self, path=ADAPTER_DIR):
        if hasattr(self.model, "peft_config"):
            os.makedirs(path, exist_ok=True)
            self.model.save_pretrained(path)
            print(f"Adapter saved to {path}")
        else:
            print("No PEFT adapter available to save.")

    def generate(
        self,
        prompt,
        max_new_tokens=300,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    ):
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1800
        ).to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(
            generated,
            skip_special_tokens=True
        ).strip()
