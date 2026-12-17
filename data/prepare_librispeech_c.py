"""Create 5 dB noisy waveform caches using the fixed recordings from DSUTA."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf
from tqdm import tqdm


RECORDINGS = {
    "GS": None,
    "AC": "AirConditioner_6.wav",
    "AA": "AirportAnnouncements_2.wav",
    "BA": "Babble_4.wav",
    "CM": "CopyMachine_2.wav",
    "MU": "Munching_3.wav",
    "NB": "Neighbor_6.wav",
    "SD": "ShuttingDoor_6.wav",
    "TP": "Typing_2.wav",
    "VC": "VacuumCleaner_1.wav",
}


def read_audio(path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError(f"Expected mono 16 kHz audio: {path}")
    return audio


def mix_pcm(clean, noise):
    def rms(audio):
        return (audio ** 2).mean() ** 0.5

    level = 10 ** (-25 / 20)
    clean = clean * (level / rms(clean))
    noise = noise * (level / rms(noise))
    gain = rms(clean) / 10 ** (5 / 20) / rms(noise)
    return ((clean + noise * gain) * 32767).astype(np.int16)


def prepare(clean_cache, noise_dir, output, seed=666):
    info = clean_cache / "data_info.json"
    entries = json.loads(info.read_text(encoding="utf8"))
    rng = np.random.RandomState(seed)
    for domain, name in RECORDINGS.items():
        source_noise = read_audio(noise_dir / name) if name else None
        folder = output / domain / "snr=5"
        wave_dir = folder / "wav"
        wave_dir.mkdir(parents=True, exist_ok=False)
        for entry in tqdm(entries, desc=domain):
            filename = entry["basename"] + ".wav"
            clean = read_audio(clean_cache / "wav" / filename)
            if source_noise is None:
                noise = rng.randn(*clean.shape)
            else:
                # The fixed recording starts at sample zero for every utterance.
                noise = np.resize(source_noise, len(clean))
            sf.write(wave_dir / filename, mix_pcm(clean, noise), 16000, subtype="PCM_16")
        shutil.copyfile(info, folder / "data_info.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-cache", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path, required=True, help="Directory with the nine DSUTA noise WAVs")
    parser.add_argument("--output", type=Path, required=True, help="Destination LibriSpeech-c cache")
    parser.add_argument("--gaussian-seed", type=int, default=666)
    args = parser.parse_args()
    prepare(args.clean_cache, args.noise_dir, args.output, args.gaussian_seed)


if __name__ == "__main__":
    main()
