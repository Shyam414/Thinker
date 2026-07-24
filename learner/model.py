import os
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import (
    PeftModel
)

from config import (
    HF_STUDENT_MODEL,
    HF_TOKEN,
    ADAPTER_DIR
)


class LearnerModel:

    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print("=" * 60)
        print("Loading Base Model...")
        print("=" * 60)

        # -------------------------
        # Tokenizer
        # -------------------------

        self.tokenizer = AutoTokenizer.from_pretrained(
            HF_STUDENT_MODEL,
            token=HF_TOKEN
        )

        if self.tokenizer.pad_token is None:

            self.tokenizer.pad_token = self.tokenizer.eos_token

        # -------------------------
        # Base Model
        # -------------------------

        self.base_model = AutoModelForCausalLM.from_pretrained(

            HF_STUDENT_MODEL,

            token=HF_TOKEN,

            torch_dtype=torch.float16
            if torch.cuda.is_available()
            else torch.float32,

            device_map="auto"

        )

        # -------------------------
        # Attach Adapter
        # -------------------------

        self.model = self.base_model

        self.load_adapter()

        print("\nLearner Ready!\n")

    # ====================================================

    def load_adapter(self):

        if os.path.exists(ADAPTER_DIR):

            print("Loading LoRA Adapter...")

            self.model = PeftModel.from_pretrained(

                self.base_model,

                ADAPTER_DIR

            )

        else:

            print("No Adapter Found.")

            self.model = self.base_model

    # ====================================================

    def reload_adapter(self):

        print("\nReloading Adapter...\n")

        self.load_adapter()

    # ====================================================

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

            return_tensors="pt"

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