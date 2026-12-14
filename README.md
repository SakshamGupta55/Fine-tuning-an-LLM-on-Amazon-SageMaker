# Fine-tuning an LLM on Amazon SageMaker

This project fine-tuned a pre-trained large language model (LLM) on a custom instruction dataset and deployed it as a real-time endpoint on Amazon SageMaker. It used `databricks/dolly-v2-3b` as the base model and LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning. The training data was a set of Amazon SageMaker FAQs, so the resulting model answers SageMaker questions in the style of that FAQ.

## Table of contents

- [Background](#background)
- [Project structure](#project-structure)
- [What was done](#what-was-done)
- [Key techniques](#key-techniques)
- [Training configuration](#training-configuration)
- [Results](#results)
- [Deliverables](#deliverables)
- [Scope and limitations](#scope-and-limitations)

## Background

LLMs are pre-trained on very large text corpora, so they already capture general language patterns. Fine-tuning (a form of transfer learning) starts from that pre-trained model and adapts it to a narrower task or domain with a much smaller dataset. This costs far less compute than training from scratch and keeps the general knowledge of the base model.

The task here was instruction following: given a question about Amazon SageMaker, the model returns an answer in the style of the FAQ. Instead of updating all 2.8 billion weights, LoRA trained low-rank adapter matrices (about 3 percent of the weights), which lowered GPU memory use and training time while keeping the saved artifact a fraction of the base model's size.

## Project structure

```
.
├── 1. LLM Fine tuning & model deployment.ipynb   # Main notebook containing the full run
├── README.md                                     # Project documentation
├── requirements.txt                              # Python dependencies used for training
├── data/
│   └── amazon_sagemaker_faqs.csv                 # Instruction/response training data
└── utils/
    ├── __init__.py                               # Makes utils importable as a package
    ├── helpers.py                                # Prompt template, preprocessing, data collator
    └── deployment_model.py                       # Inference script used by the SageMaker endpoint
```

Artifacts produced by the run (not stored in the repository):

```
dolly-3b-lora/          # Saved LoRA adapter, config, and tokenizer
lora_model/             # Folder packaged for deployment
lora_model.tar.gz       # Archive uploaded to Amazon S3
```

| File | Role in the project |
| --- | --- |
| `1. LLM Fine tuning & model deployment.ipynb` | The record of the full run: data preparation, fine-tuning, packaging, deployment, an inference test, and a held-out evaluation. |
| `requirements.txt` | The packages the training environment used: `transformers`, `peft`, `datasets`, `accelerate`, `bitsandbytes`, `torch`, and others. |
| `data/amazon_sagemaker_faqs.csv` | The training data: 154 rows, each one question (`instruction`) and its answer (`response`) about Amazon SageMaker. |
| `utils/__init__.py` | Empty file that let the notebook import `utils.helpers`. |
| `utils/helpers.py` | Shared training helpers: the prompt keys (`### Instruction:`, `### Response:`, `### End`), the `PROMPT` template, `mlu_preprocess_batch` (tokenizes and truncates text), and `MLUDataCollatorForCompletionOnlyLM` (masks the instruction so the loss was computed on the response only). |
| `utils/deployment_model.py` | The inference script that runs inside the SageMaker endpoint. It loads the base model in 8-bit, attaches the LoRA adapter, defines `InstructionTextGenerationPipeline`, and exposes the `handle` function that DJL Serving calls for each request. |

## What was done

1. **Import libraries.** The environment installed the requirements and imported Hugging Face Transformers, Datasets, PyTorch, Accelerate, and bitsandbytes. Warnings were silenced and dataset caching disabled.
2. **Prepared the training dataset.**
   - The CSV was loaded into a Hugging Face `Dataset` of 154 instruction/response pairs.
   - Every record was wrapped in the instruction prompt template by the `_add_text` function, which also raised an error if an instruction or response was empty. Each record gained a formatted `text` field ending at the `### End` marker.
3. **Loaded the pre-trained LLM.**
   - The tokenizer was created with left padding, using the end-of-sequence token as the padding token.
   - Three special tokens (`### End`, `### Instruction:`, `### Response:\n`) were added to the vocabulary and the embedding layer was resized to match.
   - The base model was loaded in 8-bit to fit training in GPU memory.
4. **Prepared the model and data for training.**
   - Every record was tokenized to a maximum length of 256 tokens and the original text columns were removed.
   - Records longer than the limit were filtered out.
   - The data was split into 133 training and 14 test records with a fixed seed.
5. **Fine-tuned the model.**
   - The INT8 model was prepared for training and the base weights were frozen.
   - A LoRA configuration (rank 256, targeting the `query_key_value` attention projections) was applied to the model with `get_peft_model`, leaving 83.9 million trainable parameters (2.93 percent of the model).
   - A completion-only data collator and `TrainingArguments` were defined, and `Trainer.train()` ran the fine-tuning.
   - Evaluation loss on the 14 held-out records was computed during training every 20 steps and again with a post-training `trainer.evaluate()` pass.
   - The adapter, model configuration, and tokenizer were saved to `dolly-3b-lora/`.
6. **Deployed the fine-tuned model.**
   - A SageMaker session was opened, providing the IAM role, Region, and the DJL DeepSpeed container image URI.
   - `lora_model/` was assembled from the adapter files, `serving.properties`, `requirements.txt`, and `model.py` (copied from `utils/deployment_model.py`).
   - The folder was compressed to `lora_model.tar.gz` and uploaded to Amazon S3.
   - A SageMaker `Model` was created and deployed to an `ml.g5.2xlarge` instance, and the endpoint status was polled until it reported `InService`.
7. **Evaluated the fine-tuned model.** The 14 held-out test instructions were recovered from the tokenized test split and sent to the deployed endpoint. Each generated answer was placed next to its stored reference response, every pair was scored with ROUGE-L F1, and the average score was reported alongside a per-example table.

## Key techniques

- **Instruction tuning.** Each record was wrapped in a prompt template (`### Instruction:` / `### Response:` / `### End`) so the model learned to continue from the response marker.
- **8-bit loading.** The base model was loaded in INT8 with `bitsandbytes` to reduce GPU memory.
- **LoRA.** Only low-rank adapter matrices were trained and saved, so the fine-tuned artifact stays a fraction of the base model's size.
- **Completion-only loss.** A custom data collator masked the instruction tokens (label `-100`) so the model learned to produce answers rather than repeat questions.
- **DJL Serving deployment.** The adapter was packaged with its serving configuration and hosted in the DJL DeepSpeed container. The base model was downloaded from the Hugging Face Hub when the endpoint started, so it was not included in the archive.
- **ROUGE-L scoring.** Generated answers were compared with their references using a from-scratch ROUGE-L F1 implementation.

**ROUGE-L, and how it was implemented.** ROUGE-L compares a generated answer with its reference using the longest common subsequence (LCS) of words: the longer the shared, order-preserving word sequence, the more similar the two texts. From the LCS it derives precision (LCS length divided by the generated answer's word count), recall (LCS length divided by the reference's word count), and their harmonic mean, the F1 score reported for each example. The notebook implements this without external libraries: `_tokens` lowercases each text and extracts word tokens with a regex, `_lcs_length` computes the LCS with a dynamic-programming table that tracks the best LCS length for each reference prefix across the candidate's tokens, and `rouge_l_f1` combines the LCS length into precision, recall, and F1 (0.0 when there is no overlap). ROUGE-L measures word overlap only, not factual correctness.

## Training configuration

| Setting | Value | Where |
| --- | --- | --- |
| Base model | `databricks/dolly-v2-3b` | Notebook, Step 3 |
| Maximum token length | 256 | Notebook, Step 3.1 |
| Test split size | 14 records | Notebook, Step 3.1 |
| LoRA rank (`r`) | 256 | Notebook, Step 4.1 |
| LoRA alpha | 512 | Notebook, Step 4.1 |
| LoRA dropout | 0.05 | Notebook, Step 4.1 |
| LoRA target modules | `query_key_value` (attention projections) | Notebook, Step 4.1 |
| Epochs | 10 | Notebook, Step 4.3 |
| Learning rate | 1e-4 | Notebook, Step 4.3 |
| Batch size per device | 8 | Notebook, Step 4.3 |
| Evaluation during training | eval loss on the test split, every 20 steps | Notebook, Step 4.3 |
| Optimizer | `adamw_torch` | Notebook, Step 4.3 |
| Endpoint instance type | `ml.g5.2xlarge` | Notebook, Step 5.5 |
| Serving container | DJL DeepSpeed 0.22.1 | Notebook, Step 5.1 |

Training ran on a single NVIDIA A10G GPU with about 22 GB of memory, which the INT8 base model plus the LoRA adapters fit comfortably.

## Results

The fine-tuning completed 10 epochs over the 133 training records in 170 optimizer steps:

| Metric | Value |
| --- | --- |
| Final training loss | 0.8099 |
| Evaluation loss on test split | 0.789 |
| Total training time | ~10.3 minutes |
| Trainable parameters | 83,886,080 (2.93% of 2,858,977,280) |
| Train / test records | 133 / 14 |
| Average ROUGE-L F1 on test split | 0.412 |

After deployment, the endpoint was queried with a question that was not part of the prompt used in training: "What security measures does Amazon SageMaker have?" The model answered:

> Amazon SageMaker incorporates a multitude of security measures to prevent and remediate against security breaches in ML-enabled products. For more information, see the Amazon SageMaker documentation and AWS Security blog.

The answer follows the FAQ's one-paragraph response style and ends cleanly rather than rambling, which indicates the model adopted the instructed format.

The training also logged evaluation loss on the 14 held-out records every 20 steps and closed with a `trainer.evaluate()` pass; the notebook prints both the recorded eval-loss entries and the final evaluation metrics next to the training output. The eval-loss values shows a declining trajectory from 1.41 to 0.80 across steps 20 to 160, finishing at 0.789.

For systematic evaluation, the 14 held-out test instructions were then sent to the same endpoint. Each generated answer was compared with the record's stored reference response and scored with ROUGE-L F1, and the notebook prints the average score plus a per-example table of instruction, reference, generated answer, and score. Average ROUGE-L F1 over 14 test examples is 0.412.

**Interpreting the results.**

- **Training loss 0.81 (lower is better):** the model predicts the FAQ answers well. After ten passes over only 133 examples, it has also memorized much of the training set.
- **Eval loss 1.41 → 0.80, final 0.789:** loss on unseen test questions fell steadily and ended slightly below the training loss, so the model kept improving without overfitting in an obvious way. With only 14 test examples, this is a good sign rather than proof.
- **2.93 percent trainable:** that is the LoRA adapters — the other 97 percent of the model never changed.
- **ROUGE-L 0.412 (0 to 1):** under half of each generated answer matches its reference answer word-for-word. The model gets the content and tone right but rephrases instead of repeating the stored answer, which is normal.
- **Security-question answer:** reads like the FAQ, stays on topic, and stops cleanly at the end.

## Deliverables
The run produced three concrete outputs:

- **A fine-tuned LoRA adapter** saved in `dolly-3b-lora/` (adapter weights, adapter config, model config, and the extended tokenizer with the three prompt special tokens).
- **A deployment artifact**, `lora_model.tar.gz`, uploaded to Amazon S3, containing the adapter, `model.py`, `serving.properties`, and serving `requirements.txt`.
- **A live SageMaker real-time endpoint** on an `ml.g5.2xlarge` instance serving the fine-tuned model through the DJL DeepSpeed container.

## Scope and limitations

- The dataset is small: 154 FAQ pairs, of which 133 were used for training. At this scale the run demonstrates format adoption and domain style rather than deep new knowledge; the base model's factual coverage still dominates the answers.
- Only LoRA adapter matrices were trained and saved. The deployed endpoint reconstructs the model by downloading the original base model and attaching the adapter, so any base-weight changes would not have been captured (and none were intended).
- Evaluation covered the 14 held-out records in three ways: an eval-loss reading during training, one manual prompt, and a ROUGE-L F1 comparison of generated versus reference answers produced by notebook step 7. No broader benchmark suite or human rating was run, and ROUGE-L measures word overlap, not factual correctness.
- The training loss (0.81) is reported over a small training set and should be read as a convergence indicator for this run, not as a general quality measure.
