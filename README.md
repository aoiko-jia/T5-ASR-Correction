# T5-Lev: Correcting ASR Errors Before They Reach Translation

Speech recognition errors don't stay local: a misheard word ("ware" instead of "way") is passed on to every system built on top of the transcript. This project fine-tunes a **T5** model to correct English ASR output, then measures the effect in two places:

- on the transcript itself (WER, CER), and
- on a downstream English→Chinese translation (METEOR).

> Undergraduate thesis project, Shanghai Normal University (2025), by Jinjia Yin, advised by Liu Yuan.

## Results at a glance

CoVoST English→Chinese, 2,910 held-out test utterances:

| Metric | Raw ASR (wav2vec2) | After T5 correction | Change |
|---|---|---|---|
| WER ↓ | 0.2955 | 0.1716 | **−41.2%** |
| CER ↓ | 0.0935 | 0.0746 | −20.2% |
| Translation METEOR ↑ | 0.4129 | 0.4461 | **+8.0%** |

**Takeaway.** Correction removes about 40% of word errors, but the translation gain is much smaller (+8%). Better transcripts help the downstream task, though not one-for-one. This is the reason the project measures downstream quality and doesn't stop at WER.

Example of a single sentence where correction matters a lot:

| | Text | Translation METEOR |
|---|---|---|
| Raw ASR | `there is only one ware to learn the alchemist answered` | 0.0625 |
| Corrected | `"there is only one way to learn," the alchemist answered.` | **0.6310** |
| Reference | `"there is only one way to learn," the alchemist answered.` | — |

## Pipeline

```
Audio ──► ASR (wav2vec2-large-960h) ──► T5 correction ──► MarianMT en→zh ──► WER / CER / METEOR
```

| Stage | Model / tool | Notes |
|---|---|---|
| ASR | `facebook/wav2vec2-large-960h` | greedy CTC decoding, audio resampled to 16 kHz mono |
| Correction | `t5-base`, task prefix `"fix ASR errors: "` | fine-tuned on (ASR output → reference transcript) pairs from the train split |
| Translation | `Helsinki-NLP/opus-mt-en-zh` | the same model translates raw and corrected text, so the comparison is fair |
| Evaluation | WER, CER (edit distance); METEOR with `jieba` tokenisation | METEOR chosen over BLEU because it handles Chinese synonyms and word order better |

## Evaluation design

- **Held-out test set.** The 80/20 train/test split is fixed before training. T5 is trained only on the train split, and the reference transcripts of the test split are used only for scoring.
- **Same translator for both arms.** Raw ASR and corrected text go through the same MarianMT model, so the METEOR difference comes from the correction step alone.
- **Two levels of metrics.** WER and CER answer "is the transcript closer to the reference?". METEOR answers "does that help the task we actually care about?".

## Error analysis: what kind of errors does ASR make?

Before modelling, ASR outputs were compared word by word with the references. This was done only for utterances where both have the same number of words. Each word pair gets a normalised Levenshtein similarity:

$$\text{similarity} = 1 - \frac{\text{Levenshtein distance}}{\max(\text{len}_1, \text{len}_2)}$$

Pairs with **0.75 < similarity < 1** that are not simple suffix variants (`-ing`, `-er`, `-ed`, `-s`) are logged as near-miss errors, for example misspellings and homophone-like confusions such as `ware → way`. This shows which errors are near-misses (spelling, homophones) that a text-rewriting model can realistically fix, as opposed to errors that need the audio.

*In this notebook, the similarity filter is used for analysis only. It logs and counts error pairs, but it does not select training data, and correction at inference is not gated by it.*

## Training setup

- `T5ForConditionalGeneration` (`t5-base`)
- AdamW, learning rate 3e-5, batch size 8, 10 epochs, gradient clipping 1.0
- Max length 128 tokens
- Decoding: beam search (4 beams), `no_repeat_ngram_size=2`, and a small list of banned tokens to stop T5 from emitting artefacts of its pre-training tasks (such as "english" or ":")

## Data

A 1/20 subset of [CoVoST](https://github.com/facebookresearch/covost) (English→Chinese), split 80/20:

| Split | Hours | Utterances | English words | Chinese chars |
|---|---|---|---|---|
| Train | 13.98 | 11,637 | 101,537 | 13,165 |
| Test | 3.53 | 2,910 | 25,662 | 3,315 |

The audio is not redistributed here. Download it from the CoVoST release and arrange it as:

```
data/CoVoST/small/
├── train/{audio,transcripts,translations}/   # <name>.mp3 + <name>.txt
└── test/{audio,transcripts,translations}/
```

## Reproduce

```bash
git clone https://github.com/jinjiayin47/T5-ASR-Correction.git
cd T5-ASR-Correction
pip install -r requirements.txt
export DATA_ROOT=./data/CoVoST/small     # or edit the Config cell
jupyter notebook asr_correction_pipeline.ipynb
```

Run the cells top to bottom: load models, run ASR on train and test, fine-tune T5, then evaluate.

## Limitations and what I would do differently

- **No validation split.** The number of epochs (10) was fixed in advance. I would hold out part of the train split for early stopping and model selection.
- **Single run.** The results come from one training run with no confidence intervals. I would report the mean and spread over several seeds, plus a paired bootstrap on the per-utterance metric differences.
- **Small data, CPU only.** The experiments used 1/20 of CoVoST on a CPU with 8 GB of RAM, so the results may not hold for the full dataset or for more accented and noisier speech.
- **Over-correction is not measured separately.** I would add a breakdown of how often correct ASR words are changed, versus how often wrong words are fixed.
- **Tokenizer/model mismatch.** The tokenizer is loaded from `t5-small` and the model from `t5-base`. They share the same vocabulary, so this works, but both should be loaded from the same checkpoint.

## Citation

```
Yin, J. (2025). Research on Joint Optimization Method for Speech Translation
Based on Dynamic Error Correction Enhancement. Undergraduate thesis,
Shanghai Normal University.
```

Built on [wav2vec 2.0](https://arxiv.org/abs/2006.11477), [T5](https://arxiv.org/abs/1910.10683) and [MarianMT](https://aclanthology.org/P18-4020/).
