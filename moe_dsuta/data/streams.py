"""Original DSUTA evaluation streams from a 16 kHz LibriSpeech-C cache.

Stream construction follows https://github.com/hhhaaahhhaa/ASR-TTA
and preserves the order in each domain's data_info.json.
"""

import json
import random

import soundfile as sf

from ..config import MAX_SAMPLES, SAMPLE_RATE


DOMAINS = {
    "easy": ("AC", "CM", "TP", "AA", "SD"),
    "hard": ("GS", "MU", "VC", "BA", "NB"),
    "long": ("AA", "AC", "BA", "CM", "GS", "MU", "NB", "SD", "TP", "VC"),
}
TASKS = (*DOMAINS, *DOMAINS["long"])


def make_stream(task, seed, data_root):
    rng = random.Random(seed)
    domains = DOMAINS.get(task, (task,))
    per_domain = {}
    for domain in domains:
        folder = data_root / domain / "snr=5"
        entries = json.loads((folder / "data_info.json").read_text(encoding="utf8"))
        rows = [
            (domain, row["basename"], row["text"], folder / "wav" / (row["basename"] + ".wav"))
            for row in entries if row["length"] <= MAX_SAMPLES
        ]
        rng.shuffle(rows)
        per_domain[domain] = rows

    if task in DOMAINS and task != "long":
        return [row for domain in domains for row in per_domain[domain][:500]]
    if task != "long":
        return per_domain[task]

    stream = []
    previous = None
    while len(stream) < 10000:
        domain = rng.choice(domains)
        while domain == previous:
            domain = rng.choice(domains)
        size = rng.choice(range(20, 501))
        stream.extend(rng.sample(per_domain[domain], k=size))
        previous = domain
    return stream[:10000]


def load_waveform(path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1 or not (0 < len(audio) <= MAX_SAMPLES):
        raise ValueError(f"Expected mono 16 kHz audio of up to 20 seconds: {path}")
    return audio
