"""Helper constants and functions used by the fine-tuning notebook.

The prompt format and the completion-only data collator follow the approach
used to train Databricks Dolly.
"""
from typing import Any, Dict, List

import numpy as np
from transformers import DataCollatorForLanguageModeling

DEFAULT_SEED = 42

INSTRUCTION_KEY = "### Instruction:"
RESPONSE_KEY = "### Response:"
END_KEY = "### End"
RESPONSE_KEY_NL = f"{RESPONSE_KEY}\n"

INTRO_BLURB = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)

# {instruction} and {response} are left as placeholders and filled per record.
PROMPT = """{intro}

{instruction_key}
{instruction}

{response_key}
{response}

{end_key}""".format(
    intro=INTRO_BLURB,
    instruction_key=INSTRUCTION_KEY,
    instruction="{instruction}",
    response_key=RESPONSE_KEY,
    response="{response}",
    end_key=END_KEY,
)


def mlu_preprocess_batch(batch: Dict[str, List], tokenizer, max_length: int) -> Dict[str, List]:
    """Tokenize the `text` field of a batch and truncate it to `max_length`."""
    return tokenizer(batch["text"], max_length=max_length, truncation=True)


class MLUDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    """Data collator that computes the loss only on the response part.

    Every label before (and including) the response key is set to -100 so the
    model learns to generate the response, not to repeat the instruction.
    """

    def torch_call(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = super().torch_call(examples)

        # RESPONSE_KEY_NL is registered as a special token in the notebook, so it
        # encodes to a single token ID. Matching on the first ID is therefore enough.
        # If you do not add it as a special token, compare the full ID sequence instead.
        response_token_ids = self.tokenizer.encode(RESPONSE_KEY_NL)
        labels = batch["labels"].clone()

        for i in range(len(examples)):
            response_token_ids_start_idx = None
            for idx in np.where(batch["labels"][i] == response_token_ids[0])[0]:
                response_token_ids_start_idx = idx
                break

            if response_token_ids_start_idx is None:
                raise RuntimeError(
                    f'Could not find response key {response_token_ids} in token IDs {batch["labels"][i]}'
                )

            response_token_ids_end_idx = response_token_ids_start_idx + 1

            # Ignore everything up to and including the response key in the loss.
            labels[i, :response_token_ids_end_idx] = -100

        batch["labels"] = labels
        return batch
