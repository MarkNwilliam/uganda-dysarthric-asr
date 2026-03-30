#!/bin/bash
# build_kenlm.sh v4
# Builds KenLM language model for Luganda and evaluates WER

set -e
cd ~/whisper-training
source venv/bin/activate

echo "=============================="
echo "STEP 1: Dependencies"
echo "=============================="
pip install nltk --quiet --break-system-packages
python3 -c "import pyctcdecode; import kenlm; import nltk; print('All deps OK')"

echo ""
echo "=============================="
echo "STEP 2: Collect Luganda text"
echo "=============================="
python3 << 'PYEOF'
import re
from datasets import load_dataset, disable_caching
disable_caching()

def clean(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z\u2019\u0027\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

lines = []

# Source 1: dysarthric dataset
print("Source 1: Dysarthric dataset...")
ds = load_dataset("cdli/ugandan_luganda_nonstandard_speech_v1.0")
for split in ds:
    for ex in ds[split]:
        t = clean(ex["transcription"])
        if len(t) > 5:
            lines.append(t)
print(f"  -> {len(lines):,} sentences")

lines = list(set(lines))
print(f"\nTotal unique sentences: {len(lines):,}")
with open("luganda_lm_text.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Saved to luganda_lm_text.txt")
PYEOF

echo ""
echo "=============================="
echo "STEP 3: Build full ARPA file"
echo "=============================="
python3 << 'PYEOF'
import nltk, math, os
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.lm import KneserNeyInterpolated
from nltk.lm.preprocessing import padded_everygram_pipeline
from nltk.util import ngrams as nltk_ngrams

with open("luganda_lm_text.txt") as f:
    corpus = [line.strip().split() for line in f if line.strip()]

print(f"Training 3-gram LM on {len(corpus):,} sentences...")
N = 3
train, vocab = padded_everygram_pipeline(N, corpus)
lm = KneserNeyInterpolated(N)
lm.fit(train, vocab)

# Collect all ngrams from corpus for ARPA sections
all_words = [w for sent in corpus for w in sent]
unigrams = [w for w in lm.vocab]
bigrams  = list(set(nltk_ngrams(all_words, 2)))
trigrams = list(set(nltk_ngrams(all_words, 3)))

print(f"Unigrams:  {len(unigrams):,}")
print(f"Bigrams:   {len(bigrams):,}")
print(f"Trigrams:  {len(trigrams):,}")
print("Writing ARPA file...")

with open("luganda_3gram.arpa", "w") as f:
    # Header
    f.write("\\data\\\n")
    f.write(f"ngram 1={len(unigrams)}\n")
    f.write(f"ngram 2={len(bigrams)}\n")
    f.write(f"ngram 3={len(trigrams)}\n\n")

    # 1-grams
    f.write("\\1-grams:\n")
    for word in unigrams:
        prob = lm.score(word)
        lp = math.log10(max(prob, 1e-10))
        f.write(f"{lp:.4f}\t{word}\t0.0\n")
    f.write("\n")

    # 2-grams
    f.write("\\2-grams:\n")
    for w1, w2 in bigrams:
        prob = lm.score(w2, [w1])
        lp = math.log10(max(prob, 1e-10))
        f.write(f"{lp:.4f}\t{w1} {w2}\t0.0\n")
    f.write("\n")

    # 3-grams — no backoff needed for highest order
    f.write("\\3-grams:\n")
    for w1, w2, w3 in trigrams:
        prob = lm.score(w3, [w1, w2])
        lp = math.log10(max(prob, 1e-10))
        f.write(f"{lp:.4f}\t{w1} {w2} {w3}\n")
    f.write("\n")

    f.write("\\end\\\n")

size = os.path.getsize("luganda_3gram.arpa") / 1e6
print(f"ARPA written: {size:.1f} MB")
PYEOF

echo ""
echo "=============================="
echo "STEP 4: Evaluate WER with KenLM"
echo "=============================="
python3 << 'PYEOF'
import torch
import numpy as np
from datasets import load_dataset, disable_caching, Audio
disable_caching()
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2ProcessorWithLM,
    Wav2Vec2Processor,
)
from pyctcdecode import build_ctcdecoder
import evaluate

MODEL_DIR = "./luganda-wav2vec2-v6-best"
ARPA_FILE = "./luganda_3gram.arpa"

print("Loading model...")
processor = Wav2Vec2Processor.from_pretrained(MODEL_DIR)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_DIR)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
print(f"Device: {device}")

# Build KenLM decoder
print("Building decoder...")
vocab_dict = processor.tokenizer.get_vocab()
labels = [v[0] for v in sorted(vocab_dict.items(), key=lambda x: x[1])]
print(f"Vocab: {len(labels)} tokens")

decoder = build_ctcdecoder(
    labels=labels,
    kenlm_model_path=ARPA_FILE,
    alpha=0.5,
    beta=1.0,
)
processor_with_lm = Wav2Vec2ProcessorWithLM(
    feature_extractor=processor.feature_extractor,
    tokenizer=processor.tokenizer,
    decoder=decoder,
)

# Load test set
print("Loading test set...")
ds = load_dataset("cdli/ugandan_luganda_nonstandard_speech_v1.0", split="test")
ds = ds.filter(lambda x: x["confidence"] == "high")
ds = ds.filter(lambda x: 0.5 <= x["audio_length"] <= 30)
ds = ds.cast_column("audio", Audio(sampling_rate=16000))
print(f"Test samples: {len(ds)}")

wer_metric = evaluate.load("wer")
pred_lm, pred_greedy, refs = [], [], []

for i, ex in enumerate(ds):
    audio  = ex["audio"]["array"]
    sr     = ex["audio"]["sampling_rate"]
    inputs = processor(
        audio, sampling_rate=sr, return_tensors="pt"
    ).input_values.to(device)

    with torch.no_grad():
        logits = model(inputs).logits

    # KenLM beam search decode
    lm_out = processor_with_lm.batch_decode(logits.cpu().numpy()).text[0]
    pred_lm.append(lm_out.lower())

    # Greedy decode
    greedy_ids = torch.argmax(logits, dim=-1)
    pred_greedy.append(processor.decode(greedy_ids[0]).lower())

    refs.append(ex["transcription"].lower())

    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(ds)}...")

wer_greedy = 100 * wer_metric.compute(predictions=pred_greedy, references=refs)
wer_lm     = 100 * wer_metric.compute(predictions=pred_lm,     references=refs)

print("\n" + "=" * 50)
print(f"Greedy WER (no LM):  {wer_greedy:.2f}%")
print(f"KenLM WER (3-gram):  {wer_lm:.2f}%")
print(f"Reduction:           {wer_greedy - wer_lm:+.2f}%")
print(f"v6 baseline:         63.11%")
print("=" * 50)

# Save with LM for deployment
processor_with_lm.save_pretrained("./luganda-wav2vec2-v6-with-lm")
print("\nSaved to ./luganda-wav2vec2-v6-with-lm")
print("DONE!")
PYEOF
