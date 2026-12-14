"""Inference script for DJL Serving (copied to lora_model/model.py).

Loads the base Dolly model in 8-bit, attaches the fine-tuned LoRA adapter and
serves requests through a custom text-generation pipeline.
"""
import os

import torch
from djl_python import Input, Output
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Pipeline

BASE_MODEL_ID = "databricks/dolly-v2-3b"

INSTRUCTION_KEY = "### Instruction:"
RESPONSE_KEY = "### Response:"
END_KEY = "### End"
INTRO_BLURB = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)
PROMPT_FOR_GENERATION_FORMAT = """{intro}

{instruction_key}
{instruction}

{response_key}
""".format(
    intro=INTRO_BLURB,
    instruction_key=INSTRUCTION_KEY,
    instruction="{instruction}",
    response_key=RESPONSE_KEY,
)

model = None
pipeline = None


class InstructionTextGenerationPipeline(Pipeline):
    """Wraps the prompt template, generation, and response extraction."""

    def _sanitize_parameters(self, **generate_kwargs):
        return {}, generate_kwargs, {}

    def preprocess(self, instruction_text, **generate_kwargs):
        prompt_text = PROMPT_FOR_GENERATION_FORMAT.format(instruction=instruction_text)
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs["prompt_text"] = prompt_text
        inputs["instruction_text"] = instruction_text
        return inputs

    def _forward(self, model_inputs, **generate_kwargs):
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs.get("attention_mask", None)

        generated_sequence = self.model.generate(
            input_ids=input_ids.to(self.model.device),
            attention_mask=attention_mask.to(self.model.device) if attention_mask is not None else None,
            pad_token_id=self.tokenizer.pad_token_id,
            **generate_kwargs,
        )
        return {
            "generated_sequence": generated_sequence,
            "input_ids": input_ids,
            "instruction_text": model_inputs["instruction_text"],
        }

    def postprocess(self, model_outputs, response_key_token_id=None, end_key_token_id=None, **kwargs):
        sequence = model_outputs["generated_sequence"][0].tolist()
        input_length = model_outputs["input_ids"].shape[1]

        # Only decode what the model generated after the prompt.
        generated = sequence[input_length:]
        if end_key_token_id is not None and end_key_token_id in generated:
            generated = generated[: generated.index(end_key_token_id)]

        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if RESPONSE_KEY in text:
            text = text.split(RESPONSE_KEY, 1)[1].strip()
        return text


def get_model(properties):
    """Load tokenizer, base model and LoRA adapter once per worker."""
    model_dir = properties.get("model_dir", ".")
    adapter_checkpoint = properties.get("adapter_checkpoint", "dolly-3b-lora")
    adapter_path = os.path.join(model_dir, adapter_checkpoint)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [END_KEY, INSTRUCTION_KEY, f"{RESPONSE_KEY}\n"]}
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, device_map="auto", load_in_8bit=True
    )
    base_model.resize_token_embeddings(len(tokenizer))

    lora_model = PeftModel.from_pretrained(base_model, adapter_path)
    lora_model.eval()

    return InstructionTextGenerationPipeline(model=lora_model, tokenizer=tokenizer), tokenizer


def handle(inputs: Input):
    """DJL Serving entry point."""
    global pipeline
    if pipeline is None:
        pipeline, _ = get_model(inputs.get_properties())

    if inputs.is_empty():
        # Model warm-up request.
        return None

    data = inputs.get_as_json()
    prompt = data["inputs"]
    params = data.get("parameters", {})
    params.setdefault("max_new_tokens", 256)
    params.setdefault("do_sample", True)
    params.setdefault("temperature", 0.7)
    params.setdefault("top_p", 0.92)

    with torch.no_grad():
        result = pipeline(prompt, **params)

    return Output().add_as_json(result)
