# MoE-DSUTA

Continual test-time adaptation for wav2vec 2.0 CTC on Corrupted LibriSpeech.

![Fast and slow adaptation in MoE-DSUTA](fig/workflow.svg)

## Adaptation

The model uses four residual experts in each of six convolutional and twelve normalization layers. Both branches select one expert per layer.

- **Fast branch.** Each utterance starts from the latest slow weights and fresh AdamW state. The first forward pass fixes the routes for five adaptation steps and CTC decoding. Only the selected residuals and shared trainable parameters change.
- **Slow branch.** Every five utterances, the model replays the entire buffer and takes one AdamW step. Top-1 routing uses a straight-through estimator. The pretrained weights stay frozen. Only routers and experts selected in the buffer update. Each inactive expert retains its weights, moments and step count.
- **Routing history.** Each layer shares statistics between branches. After 100 utterances, routing averages the raw and standardized router probabilities with equal weights. Only completed slow updates contribute to the running statistics.

Both branches minimize non-blank entropy and minimum class confusion with equal weights, an L2 penalty relative to the initial parameters, and a blank penalty when fewer than 20% of frames predict a non-blank token. Every utterance enters the slow buffer.

## Evaluation

Use Python 3.10 and CUDA-enabled PyTorch 2.8. Install the remaining dependencies with `python -m pip install -r requirements.txt`. Follow the [data preparation instructions](data/FORMAT.md) and provide a local wav2vec 2.0 Base 960h model directory.

```bash
bash scripts/eval_easy.sh --model /path/to/model --data-root data/cache/LibriSpeech-c
bash scripts/eval_hard.sh --model /path/to/model --data-root data/cache/LibriSpeech-c
```

Each stream contains five noise domains with 500 utterances per domain at 5 dB SNR. The scripts use seed 667. Model state and routing history persist across domain changes. Each run writes transcripts and WER under `results/`.
