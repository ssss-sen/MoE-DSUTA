"""Evaluate MoE-DSUTA on a LibriSpeech-C stream."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
import random
from pathlib import Path
import time

import jiwer
import numpy as np
import torch
from tqdm import tqdm

from ..adaptation import MoEDSUTA
from ..data import TASKS, load_waveform, make_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--data-root", type=Path, required=True, help="LibriSpeech-C cache")
    parser.add_argument("--model", type=Path, required=True, help="Local wav2vec2-base-960h directory")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    stream = make_stream(args.task, args.seed, args.data_root)
    model = MoEDSUTA(args.model)
    tag = f"{args.task}_s{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out = args.out / tag
    out.mkdir(parents=True, exist_ok=False)
    scores = defaultdict(lambda: [0, 0])
    strip_punctuation = jiwer.RemovePunctuation()
    start = time.monotonic()
    with (out / "scored.jsonl").open("x", encoding="utf8", buffering=1) as log:
        for domain, key, reference, path in tqdm(stream, desc=args.task):
            hypothesis = model.transcribe(load_waveform(path))
            result = jiwer.process_words(
                strip_punctuation(reference), strip_punctuation(hypothesis),
                reference_transform=jiwer.wer_standardize,
                hypothesis_transform=jiwer.wer_standardize,
            )
            errors = result.substitutions + result.deletions + result.insertions
            words = len(reference.split())
            scores[domain][0] += errors
            scores[domain][1] += words
            log.write(json.dumps(dict(domain=domain, id=key, reference=reference,
                                      hyp=hypothesis, words=words, errors=errors)) + "\n")
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    errors = sum(e for e, _ in scores.values())
    words = sum(w for _, w in scores.values())
    summary = dict(
        task=args.task, seed=args.seed, utterances=len(stream), words=words,
        wer=100 * errors / words, seconds=seconds,
        fast_updates=model.fast_updates, slow_updates=model.slow_updates,
        per_domain={domain: 100 * e / w for domain, (e, w) in scores.items()},
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))
    print(out.resolve())


if __name__ == "__main__":
    main()
