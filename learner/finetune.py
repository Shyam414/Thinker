import torch

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)

from torch.optim import AdamW


class FineTuner:

    def __init__(self, learner):

        self.learner = learner

        if not hasattr(self.learner.model, "peft_config"):

            lora_config = LoraConfig(

                task_type=TaskType.CAUSAL_LM,

                r=8,

                lora_alpha=16,

                lora_dropout=0.05,

                bias="none",

                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj"
                ]

            )

            self.learner.model = get_peft_model(
                self.learner.model,
                lora_config
            )

            self.learner.model.print_trainable_parameters()

        self.optimizer = AdamW(

            self.learner.model.parameters(),

            lr=2e-4

        )

    # -------------------------------------------------

    def train(self, context):

        self.learner.model.train()

        tokenizer = self.learner.tokenizer

        inputs = tokenizer(

            context,

            return_tensors="pt",

            truncation=True,

            max_length=1024

        )

        # Move tensors to the first device used by the model
        device = next(self.learner.model.parameters()).device

        inputs = {

            k: v.to(device)

            for k, v in inputs.items()

        }

        outputs = self.learner.model(

            **inputs,

            labels=inputs["input_ids"]

        )

        loss = outputs.loss

        loss.backward()

        self.optimizer.step()

        self.optimizer.zero_grad()

        print(f"Loss : {loss.item():.4f}")

        self.learner.model.eval()

        return loss.item()