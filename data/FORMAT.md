# Data preparation

The evaluation entry point reads a mono 16 kHz LibriSpeech-C cache for the original DSUTA fixed-recording protocol. For each noise domain, it expects `<DOMAIN>/snr=5/data_info.json` and `<DOMAIN>/snr=5/wav/<basename>.wav`. Metadata rows contain `basename`, `length` in samples, and `text`. Keep the metadata ordering for seed-controlled evaluation.

To prepare the cache from an extracted [LibriSpeech test-other](https://www.openslr.org/12/) split and the noise recordings specified by [ASR-TTA](https://github.com/hhhaaahhhaa/ASR-TTA), run from the repository root:

```bash
python data/prepare_librispeech.py --source /path/to/test-other --output data/cache/LibriSpeech
python data/prepare_librispeech_c.py --clean-cache data/cache/LibriSpeech --noise-dir /path/to/ASR-TTA/preprocess/res --output data/cache/LibriSpeech-c
```

The synthesis script uses the fixed noise files, starts each clip at the beginning of its recording, and mixes at 5 dB. The Gaussian noise seed defaults to 666 and is independent of the evaluation stream seed. Reuse the archived cache when waveform-level parity with a prior run is required.

Use Python 3.10 with CUDA-enabled PyTorch for evaluation. Install the remaining dependencies with `python -m pip install -r requirements.txt`. Provide a local [wav2vec 2.0 Base 960h model](https://huggingface.co/facebook/wav2vec2-base-960h) directory. For example:

```bash
bash scripts/eval_easy.sh --model /path/to/model --data-root data/cache/LibriSpeech-c
bash scripts/eval_hard.sh --model /path/to/model --data-root data/cache/LibriSpeech-c
bash scripts/eval_long.sh --model /path/to/model --data-root data/cache/LibriSpeech-c
bash scripts/eval_single.sh NB --model /path/to/model --data-root data/cache/LibriSpeech-c
```

Pass `--seed` to select a different evaluation stream. Each run creates its own output directory under `results/`.
