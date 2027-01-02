# Sparse autoencoders on Qwen4 activations

Step 3 of `docs/handover-activations.md`, on the dataset of `docs/sae-dataset.md`.

```bash
uv run tools/sae/test_sae.py                                                   # CPU
uv run tools/sae/train.py DATA DATA/sae --acts acts-L20 --features 16384 --extra OTHER/acts
uv run tools/sae/features.py DATA DATA/sae --acts acts-L20
python3 tools/trace_viewer/server.py DATA/acts-L20 --sae DATA/sae              # Features tab
```

A TopK autoencoder (arXiv:2406.04093) on `hc_mixed_attn`, 32 active features per token, 20 epochs,
about 10 minutes for 16,384 features on one RTX 3090.

## Result, 2027-01-02: layer 20, 1,279,252 training tokens

| | 8,192 features | 16,384 | 16,384, other seed |
|---|---|---|---|
| Variance explained, training | 0.675 | 0.709 | 0.709 |
| Variance explained, held-out problems | 0.608 | 0.619 | 0.620 |
| Variance explained, `evals/coding` | 0.411 | 0.415 | 0.415 |
| Active features per token | 32 | 32 | 32 |
| Features that never fire on held-out text | 0 | 0 | 0 |

The best 32 fixed directions (PCA) explain 0.261 on the held-out problems.

- **The training text is too narrow.** On `evals/coding` the score falls from 0.62 to 0.41, in both
  languages and at every position. Those prompts are longer and more varied. More features do not
  help (0.411 against 0.415); more varied text should.
- **Many features depend on the seed.** Matching each feature to its closest one in the second run
  gives a median cosine of 0.64 (0.09 by chance). 37% match above 0.7 and 5% above 0.9. Check a
  feature against a second seed before building on it.
- Of 14 features picked at random among those above 0.9, most have a clear reading, often in both
  languages: 14845 prime checks, 3508 letter and digit arithmetic, 10167 sorting, 4867 prefix sums.

## Comparing groups of documents

Score per feature: the chance that it fires on a larger share of the answer in one group than in the
other (AUROC). p compares the best feature with the best under labels shuffled among answers of
similar length. 16,384 features:

| | Best feature | Same, held out | Answer length alone | p |
|---|---|---|---|---|
| Rust against Python | 1.00 | 1.00 | 0.68 | 0.002 |
| Python, failed against passed (22 / 498) | 0.18 | 0.39 | 0.80 | 0.36 |
| Rust, failed against passed (72 / 370) | 0.72 | 0.72 | 0.67 | 0.004 |

- Rust against Python is easy: the tokens differ. It shows that the method works, nothing more.
- Python failures: nothing beyond answer length.
- Rust failures: a weak signal beyond length. The held-out set has only 5 failures, and failures may
  cluster in some kinds of problem, so this is a lead and not a finding.
