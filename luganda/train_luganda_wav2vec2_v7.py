#!/usr/bin/env python3
"""
train_luganda_wav2vec2_v7.py
v6 architecture + original augmented batches + new v2 augmented batches.
Real: 6,347 | Original aug: 31,290 | New v2 aug: 64,992 | Total: ~102,629
v6 baseline: 63.11% WER | v6 + KenLM: 50.16% WER
Target: <55% WER acoustic, <40% with KenLM
"""

import os, random, warnings
import numpy as np
import scipy.signal
import torch
warnings.filterwarnings("ignore")
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import load_dataset, load_from_disk, concatenate_datasets, Audio, disable_caching
from transformers import (
    Wav2Vec2Processor, Wav2Vec2ForCTC,
    TrainingArguments, Trainer, EarlyStoppingCallback,
)
import evaluate
from huggingface_hub import login
disable_caching()


def vtlp_warp(audio, sr=16000, alpha=1.0, f_hi=4800.0):
    if alpha == 1.0:
        return audio
    n_fft, hop = 512, 128
    freqs = np.fft.rfftfreq(n_fft, d=1.0/sr)
    stft = np.array([
        np.fft.rfft(audio[i:i+n_fft] * np.hanning(n_fft), n=n_fft)
        for i in range(0, max(len(audio)-n_fft, 1), hop)
    ])
    wf = np.where(freqs <= f_hi, freqs*alpha,
                  sr/2 - (sr/2 - f_hi*alpha)*(sr/2 - freqs)/(sr/2 - f_hi))
    ws = np.zeros_like(stft)
    for t in range(stft.shape[0]):
        ws[t] = np.interp(freqs, wf, np.abs(stft[t])) * np.exp(1j*np.angle(stft[t]))
    out, cnt = np.zeros(len(audio)), np.zeros(len(audio))
    win = np.hanning(n_fft)
    for idx, i in enumerate(range(0, max(len(audio)-n_fft, 1), hop)):
        if idx >= ws.shape[0]: break
        frame = np.real(np.fft.irfft(ws[idx], n=n_fft))
        end = min(i+n_fft, len(audio))
        out[i:end] += frame[:end-i] * win[:end-i]
        cnt[i:end] += win[:end-i]
    cnt = np.where(cnt > 0, cnt, 1)
    out /= cnt
    mx = np.abs(out).max()
    if mx > 0:
        out = out / mx * np.abs(audio).max()
    return out.astype(np.float32)


def speed_perturb(audio, factor=0.8):
    orig = len(audio)
    res = scipy.signal.resample(audio, int(orig/factor))
    if len(res) > orig:
        return res[:orig].astype(np.float32)
    return np.pad(res, (0, orig-len(res))).astype(np.float32)


@dataclass
class DataCollatorCTC:
    processor: Any
    padding: Union[bool, str] = True
    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        inp = [{"input_values": f["input_values"]} for f in features]
        lbl = [{"input_ids": f["labels"]} for f in features]
        batch = self.processor.pad(inp, padding=self.padding, return_tensors="pt")
        lb = self.processor.pad(labels=lbl, padding=self.padding, return_tensors="pt")
        batch["labels"] = lb["input_ids"].masked_fill(lb.attention_mask.ne(1), -100)
        return batch


login(token="os.environ.get("HF_TOKEN", None)")
print("train_luganda_wav2vec2_v7")
print(f"PyTorch {torch.__version__} | CUDA {torch.cuda.is_available()}")

processor = Wav2Vec2Processor.from_pretrained("indonesian-nlp/wav2vec2-luganda")
model = Wav2Vec2ForCTC.from_pretrained(
    "indonesian-nlp/wav2vec2-luganda",
    ctc_loss_reduction="mean",
    pad_token_id=processor.tokenizer.pad_token_id,
    ignore_mismatched_sizes=True,
)
model.freeze_feature_encoder()
model.gradient_checkpointing_enable()

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total: {total:,} | Trainable: {trainable:,} ({100*trainable/total:.1f}%)")

# ── Dataset ───────────────────────────────────────────────────────────────────
print("Loading datasets...")
dataset = load_dataset("cdli/ugandan_luganda_nonstandard_speech_v1.0")
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
dataset = dataset.filter(lambda x: 0.5 <= x["audio_length"] <= 30)
dataset = dataset.filter(lambda x: x["confidence"] == "high")
dataset = dataset.filter(lambda x: len(x["transcription"].strip()) >= 3)

real_train = concatenate_datasets([dataset["train"], dataset["extra"]])
print(f"Real: {len(real_train):,}")

# Original augmented batches
orig_batches = "./luganda_augmented_batches"
n_orig = len(os.listdir(orig_batches))
orig_aug = concatenate_datasets([
    load_from_disk(f"{orig_batches}/batch_{i}").cast_column("audio", Audio(sampling_rate=16000))
    for i in range(n_orig)
])
print(f"Original aug: {len(orig_aug):,}")

# New v2 augmented batches
v2_batches = "./luganda_augmented_v2"
n_v2 = len(os.listdir(v2_batches))
v2_aug = concatenate_datasets([
    load_from_disk(f"{v2_batches}/batch_{i}").cast_column("audio", Audio(sampling_rate=16000))
    for i in range(n_v2)
])
print(f"New v2 aug: {len(v2_aug):,}")

mixed_train = concatenate_datasets([real_train, orig_aug, v2_aug])
print(f"Total training: {len(mixed_train):,}")

# ── Feature extraction ────────────────────────────────────────────────────────
def prepare_train(batch):
    audio = batch["audio"]["array"].astype(np.float32)
    sr = batch["audio"]["sampling_rate"]
    r = random.random()
    if r < 0.15:
        audio = vtlp_warp(audio, sr=sr, alpha=random.uniform(0.9, 1.1))
    elif r < 0.30:
        audio = speed_perturb(audio, factor=0.8)
    elif r < 0.40:
        audio = vtlp_warp(audio, sr=sr, alpha=random.uniform(0.9, 1.1))
        audio = speed_perturb(audio, factor=random.uniform(0.8, 0.95))
    batch["input_values"] = processor(audio, sampling_rate=sr).input_values[0]
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch

def prepare_eval(batch):
    audio = batch["audio"]["array"].astype(np.float32)
    sr = batch["audio"]["sampling_rate"]
    batch["input_values"] = processor(audio, sampling_rate=sr).input_values[0]
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch

print("Processing features...")
mixed_train = mixed_train.map(prepare_train, remove_columns=mixed_train.column_names, num_proc=1)
dataset["validation"] = dataset["validation"].map(prepare_eval, remove_columns=dataset["validation"].column_names, num_proc=1)
dataset["test"] = dataset["test"].map(prepare_eval, remove_columns=dataset["test"].column_names, num_proc=1)
print("Done.")

wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = np.argmax(pred.predictions, axis=-1)
    pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(pred.label_ids, group_tokens=False)
    return {"wer": 100 * wer_metric.compute(predictions=pred_str, references=label_str)}

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="./luganda-wav2vec2-v7",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,
        per_device_eval_batch_size=2,
        eval_accumulation_steps=8,
        learning_rate=1e-4,
        weight_decay=0.005,
        warmup_steps=500,
        num_train_epochs=15,
        lr_scheduler_type="cosine",
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        logging_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        fp16=True,
        dataloader_num_workers=2,
        dataloader_drop_last=True,
        report_to=["tensorboard"],
        push_to_hub=False,
    ),
    train_dataset=mixed_train,
    eval_dataset=dataset["validation"],
    data_collator=DataCollatorCTC(processor=processor),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=8)],
)

print("=" * 60)
print("TRAINING START — v7")
print("Real: 6,347 | Orig aug: 31,290 | New aug: 64,992")
print("Total: ~102,629 samples")
print("v6 baseline: 63.11% | v6+KenLM: 50.16%")
print("=" * 60)

trainer.train()

results = trainer.evaluate(eval_dataset=dataset["test"])
print(f"\nFINAL TEST WER: {results['eval_wer']:.2f}%")
print(f"v6 baseline: 63.11% | improvement: {63.11 - results['eval_wer']:+.2f}%")

trainer.save_model("./luganda-wav2vec2-v7-best")
processor.save_pretrained("./luganda-wav2vec2-v7-best")
print("Saved to ./luganda-wav2vec2-v7-best")
print("DONE!")
