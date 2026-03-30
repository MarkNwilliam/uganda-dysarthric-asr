#!/usr/bin/env python3
"""
augment_luganda_v2.py
More aggressive dysarthric augmentation on existing real samples.
Adds jitter, shimmer, formant shift, reverb, combined types.
Target: ~50,000 augmented samples from 6,347 real samples.
"""

import os
import random
import numpy as np
import scipy.signal
import soundfile as sf
from datasets import load_dataset, Dataset, disable_caching, Audio
from tqdm import tqdm
disable_caching()

OUTPUT_DIR = "./luganda_augmented_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SR = 16000
AUGS_PER_SAMPLE = 8  # 8 augmentations x 6,347 = ~50,000 samples

# ──────────────────────────────────────────────────────────────────────────────
# Augmentation functions
# ──────────────────────────────────────────────────────────────────────────────

def slow_speed(audio, factor=0.8):
    orig = len(audio)
    res = scipy.signal.resample(audio, int(orig / factor))
    return res[:orig].astype(np.float32) if len(res) > orig else np.pad(res, (0, orig - len(res))).astype(np.float32)

def add_noise(audio, snr_db=15):
    signal_power = np.mean(audio ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(audio))
    return (audio + noise).astype(np.float32)

def pitch_shift(audio, sr=SR, semitones=-3):
    factor = 2 ** (semitones / 12)
    resampled = scipy.signal.resample(audio, int(len(audio) / factor))
    if len(resampled) > len(audio):
        return resampled[:len(audio)].astype(np.float32)
    return np.pad(resampled, (0, len(audio) - len(resampled))).astype(np.float32)

def add_jitter(audio, sr=SR, jitter_rate=0.01):
    """Simulate vocal tremor — random pitch fluctuation."""
    t = np.arange(len(audio)) / sr
    modulation = 1 + jitter_rate * np.sin(2 * np.pi * 6 * t + random.uniform(0, 2 * np.pi))
    indices = np.clip((np.cumsum(modulation) / modulation.mean()).astype(int), 0, len(audio) - 1)
    return audio[indices].astype(np.float32)

def add_shimmer(audio, shimmer_rate=0.05):
    """Simulate amplitude tremor — random volume fluctuation."""
    t = np.linspace(0, 1, len(audio))
    modulation = 1 + shimmer_rate * np.sin(2 * np.pi * 5 * t + random.uniform(0, 2 * np.pi))
    return (audio * modulation).astype(np.float32)

def formant_shift(audio, sr=SR, alpha=0.85):
    """Shift formants by resampling — simulates articulatory imprecision."""
    shifted = scipy.signal.resample(audio, int(len(audio) * alpha))
    if len(shifted) > len(audio):
        return shifted[:len(audio)].astype(np.float32)
    return np.pad(shifted, (0, len(audio) - len(shifted))).astype(np.float32)

def add_reverb(audio, sr=SR, decay=0.3, delay_ms=30):
    """Simulate room reverb — echo effect."""
    delay_samples = int(delay_ms * sr / 1000)
    reverb = np.zeros(len(audio) + delay_samples, dtype=np.float32)
    reverb[:len(audio)] += audio
    reverb[delay_samples:delay_samples + len(audio)] += audio * decay
    return reverb[:len(audio)]

def slow_and_noisy(audio, factor=0.75, snr_db=12):
    return add_noise(slow_speed(audio, factor), snr_db)

def jitter_and_slow(audio, factor=0.82):
    return slow_speed(add_jitter(audio), factor)

def normalize(audio):
    mx = np.abs(audio).max()
    return audio / mx if mx > 0 else audio

# ──────────────────────────────────────────────────────────────────────────────
# Augmentation registry
# ──────────────────────────────────────────────────────────────────────────────
AUGMENTATIONS = [
    ("slow_07",        lambda a: slow_speed(a, 0.7)),
    ("slow_075",       lambda a: slow_speed(a, 0.75)),
    ("noise_10db",     lambda a: add_noise(a, snr_db=10)),
    ("noise_20db",     lambda a: add_noise(a, snr_db=20)),
    ("pitch_down4",    lambda a: pitch_shift(a, semitones=-4)),
    ("pitch_up3",      lambda a: pitch_shift(a, semitones=3)),
    ("jitter",         lambda a: add_jitter(a)),
    ("shimmer",        lambda a: add_shimmer(a)),
    ("formant_shift",  lambda a: formant_shift(a, alpha=0.85)),
    ("reverb",         lambda a: add_reverb(a)),
    ("slow_noisy",     lambda a: slow_and_noisy(a)),
    ("jitter_slow",    lambda a: jitter_and_slow(a)),
]

# ──────────────────────────────────────────────────────────────────────────────
# Load real dysarthric samples
# ──────────────────────────────────────────────────────────────────────────────
print("Loading real dysarthric samples...")
ds = load_dataset("cdli/ugandan_luganda_nonstandard_speech_v1.0")
ds = ds.cast_column("audio", Audio(sampling_rate=SR))

real_samples = []
for split in ["train", "extra", "validation", "test"]:
    for ex in ds[split]:
        if ex["confidence"] == "high" and 0.5 <= ex["audio_length"] <= 30:
            real_samples.append({
                "audio": ex["audio"]["array"].astype(np.float32),
                "transcription": ex["transcription"],
                "speaker_id": ex.get("speaker_id", "unknown"),
            })

print(f"Real samples: {len(real_samples):,}")

# ──────────────────────────────────────────────────────────────────────────────
# Generate augmented samples
# ──────────────────────────────────────────────────────────────────────────────
print(f"Generating {len(real_samples) * AUGS_PER_SAMPLE:,} augmented samples...")

all_records = []
aug_list = AUGMENTATIONS[:AUGS_PER_SAMPLE]

for i, sample in enumerate(tqdm(real_samples)):
    audio = sample["audio"]
    transcription = sample["transcription"]

    for aug_name, aug_fn in aug_list:
        try:
            aug_audio = normalize(aug_fn(audio.copy()))
            all_records.append({
                "audio": {"array": aug_audio, "sampling_rate": SR},
                "transcription": transcription,
                "augmentation_type": aug_name,
                "speaker_id": sample["speaker_id"],
            })
        except Exception as e:
            print(f"  Aug {aug_name} failed on sample {i}: {e}")
            continue

print(f"Total augmented: {len(all_records):,}")

# ──────────────────────────────────────────────────────────────────────────────
# Save in batches
# ──────────────────────────────────────────────────────────────────────────────
BATCH_SIZE = 1000
num_batches = (len(all_records) + BATCH_SIZE - 1) // BATCH_SIZE
print(f"Saving {num_batches} batches to {OUTPUT_DIR}...")

for b in range(num_batches):
    batch = all_records[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
    arrays  = [r["audio"]["array"] for r in batch]
    transcriptions = [r["transcription"] for r in batch]
    aug_types = [r["augmentation_type"] for r in batch]
    speaker_ids = [r["speaker_id"] for r in batch]

    ds_batch = Dataset.from_dict({
        "audio": [{"array": a, "sampling_rate": SR, "path": ""} for a in arrays],
        "transcription": transcriptions,
        "augmentation_type": aug_types,
        "speaker_id": speaker_ids,
    })
    ds_batch = ds_batch.cast_column("audio", Audio(sampling_rate=SR))
    ds_batch.save_to_disk(f"{OUTPUT_DIR}/batch_{b}")

    if (b + 1) % 10 == 0:
        print(f"  Saved batch {b+1}/{num_batches}")

print(f"\nDone! {len(all_records):,} augmented samples in {OUTPUT_DIR}/")
print(f"Next: retrain with original + v2 augmented data")
