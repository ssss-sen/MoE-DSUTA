"""Build the clean WAV cache from an extracted LibriSpeech test-other split."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm


def read_transcripts(source):
    for transcript in sorted(source.rglob("*.trans.txt")):
        for line in transcript.read_text(encoding="utf8").splitlines():
            key, text = line.split(maxsplit=1)
            yield transcript.parent / f"{key}.flac", text


def prepare(source, output):
    entries = list(read_transcripts(source))
    if not entries:
        raise ValueError(f"No LibriSpeech transcripts found in {source}")
    wave_dir = output / "wav"
    wave_dir.mkdir(parents=True, exist_ok=False)
    metadata = []
    for path, text in tqdm(entries, desc="LibriSpeech test-other"):
        audio, rate = sf.read(path, dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError(f"Expected mono 16 kHz FLAC: {path}")
        pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        sf.write(wave_dir / f"{path.stem}.wav", pcm, rate, subtype="PCM_16")
        metadata.append(dict(basename=path.stem, length=len(pcm), text=text))
    (output / "data_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Extracted test-other directory")
    parser.add_argument("--output", type=Path, required=True, help="Destination LibriSpeech cache")
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
