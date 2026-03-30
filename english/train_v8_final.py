#!/usr/bin/env python3
"""
train_v8_final.py
Built on v7 which achieved 32.28% WER.
Additions over v7:
  1. Cross-attention layers added to LoRA targets — better acoustic-text alignment
     for dysarthric speech where timing is irregular
  2. Removed no_repeat_ngram_size — dysarthric speakers naturally repeat words,
     this penalty was incorrectly penalising correct transcriptions
  3. repetition_penalty=1.1 — softer alternative to no_repeat_ngram_size
  4. num_beams increased to 10 — wider search for better transcription candidates
Target: <32.28% WER
"""

import torch
import glob
from datasets import load_dataset, load_from_disk, concatenate_datasets, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import evaluate
from huggingface_hub import login

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    def __call__(self, features: List[Dict[str, Union[List[int], Any]]]) -> Dict[str, Any]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

login(token="os.environ.get("HF_TOKEN", None)")
print("Starting train_v8_final...")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")

# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────
MODEL_NAME = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(MODEL_NAME, language="English", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)

print("Applying LoRA with cross-attention layers...")
model = get_peft_model(model, LoraConfig(
    r=128,
    lora_alpha=256,
    target_modules=[
        # Self-attention (same as v7)
        "q_proj", "k_proj", "v_proj", "o_proj",
        # Feed-forward (same as v7)
        "fc1", "fc2",
        # ADDITION 1 — cross-attention layers in decoder
        # These align distorted dysarthric audio with correct text
        "encoder_attn.q_proj",
        "encoder_attn.k_proj",
        "encoder_attn.v_proj",
        "encoder_attn.out_proj",
    ],
    lora_dropout=0.1,
    bias="none",
))
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ADDITION 2 — beam search tuned for dysarthric speech
# Removed no_repeat_ngram_size — dysarthric speakers repeat naturally
# repetition_penalty=1.1 is a softer alternative
# num_beams=10 for wider search
model.generation_config.num_beams = 10
model.generation_config.length_penalty = 1.0
model.generation_config.repetition_penalty = 1.1   # soft, not hard like no_repeat_ngram

# ──────────────────────────────────────────────────────────────────────────────
# Dataset — full 51k, no VAD
# ──────────────────────────────────────────────────────────────────────────────
print("Loading datasets...")
dataset = load_dataset("cdli/ugandan_english_nonstandard_speech_v1.0")
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
dataset = dataset.filter(lambda x: x["audio_length"] >= 0.5 and x["audio_length"] <= 30)
dataset = dataset.filter(lambda x: x["confidence"] == "high")
dataset = dataset.filter(lambda x: len(x["transcription"].strip()) >= 3)

augmented_v1 = load_from_disk("./augmented_dataset").cast_column("audio", Audio(sampling_rate=16000))
augmented_v2 = concatenate_datasets([
    load_from_disk(d).cast_column("audio", Audio(sampling_rate=16000))
    for d in sorted(glob.glob("./augmented_batch_*"))
])
mixed_train = concatenate_datasets([dataset["train"], augmented_v1, augmented_v2])
print(f"Total training samples: {len(mixed_train):,}")

def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch

print("Processing datasets...")
mixed_train = mixed_train.map(prepare_dataset, remove_columns=mixed_train.column_names)
dataset["test"] = dataset["test"].map(prepare_dataset, remove_columns=dataset["test"].column_names)
dataset["validation"] = dataset["validation"].map(prepare_dataset, remove_columns=dataset["validation"].column_names)
print("Processing done.")

# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────
metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    return {"wer": 100 * metric.compute(predictions=pred_str, references=label_str)}

# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────
trainer = Seq2SeqTrainer(
    args=Seq2SeqTrainingArguments(
        output_dir="./whisper-v8-final",
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        weight_decay=0.01,
        warmup_steps=2000,
        num_train_epochs=15,
        lr_scheduler_type="cosine",
        eval_strategy="steps",
        eval_steps=1000,
        save_steps=1000,
        logging_steps=100,
        predict_with_generate=True,
        generation_max_length=225,
        per_device_eval_batch_size=8,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        fp16=True,
        dataloader_num_workers=4,
        report_to=["tensorboard"],
        push_to_hub=False,
    ),
    model=model,
    train_dataset=mixed_train,
    eval_dataset=dataset["validation"],
    data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
)

print("TRAINING START – Target <32.28% WER")
trainer.train()

eval_results = trainer.evaluate(eval_dataset=dataset["test"])
print(f"FINAL WER: {eval_results['eval_wer']:.2f}%")

trainer.save_model("./whisper-v8-final-best")
processor.save_pretrained("./whisper-v8-final-best")
print("Model saved to ./whisper-v8-final-best")
print("DONE!")
