# Smudge · Can a model learn to doubt labels?

[Watch the 2½ minute silent explainer and explore results by condition](https://himanshu748.github.io/tabpfn-workshop/nano-smudge/) · [MP4](https://himanshu748.github.io/tabpfn-workshop/nano-smudge/film.mp4) · [Weights](#reproduce-on-cpu)

At 8 flips, mean Brier went from 0.1969 to 0.1616. Smudge improved on all five tasks. Confident errors per 60 went from 8.020 to 3.720. Lower average probability error here.

## What the experiment revealed

Training with annotation mistakes reduced the average number of confident mistakes by 54% at eight edits. The benefit already appeared at four edits, where every task improved on average. But on clean Iris labels the changed model lost all ten splits. A learner that expects mistakes may discount trustworthy labels too. The clean versus noisy tradeoff matters more than the headline improvement. Logistic regression had lower average Brier at all four conditions.

## The idea

A volunteer tags a flower incorrectly. A confident learner can copy that mistake into many future predictions. Practicing with unreliable annotations should reduce overconfident errors when some examples are mislabeled. Reverse a random subset of the labels the model sees. Give each table its own error probability between 0 and 30%.

Each synthetic table draws a fresh uniform flip probability and flips support labels independently. The loss still sees the original query labels. In the real-data test the flips are sampled without replacement. A confident error means an absolute probability error of at least 0.9. The secondary metric counts these per set of 60 queries.

## A controlled comparison

The baseline is my independent implementation of the [Prior Labs course notebook](https://github.com/PriorLabs/tabpfn-cookbook/blob/fbe984bb4ff3e0c00c2c82fdec2a1613f0f53404/markdowns/pretrain_nanotabpfn_teaching.mdx), section 3, first fast run. A random line determines both the center of the point cloud and which side counts as positive. The vertical residual is standard normal. Label noise has standard deviation 0.1. Each 50-row table exposes 10 to 47 labeled examples. The rest are prediction targets.

A cell becomes a 48-number vector. Two transformer blocks each attend across cells in a row, then down a column to labeled examples only. Four heads, a 192-wide feedforward layer and a decoder at the unknown label cell turn examples into class probabilities. Both arms start with seed 42. AdamW starts at 0.001 with cosine decay. Each arm sees 750 batches of 32 fresh tables, or 24,000 tables per model. Auxiliary draws use their own generator so the original examples and split positions match. Both models have 85,538 parameters.

I trained the common course control once across Clipped, Smudge and Scarcity. Each project trains a separate intervention and asks a different question. Each repository can rebuild both arms independently. No hosted service, pretrained weights or real test data enter pretraining.

## Results

Flip exactly 0, 4, 8 or 12 labels out of 40. Keep every hidden answer intact and use nested sets of edits. Each cell below averages ten deterministic splits of five real datasets. Every split has 40 labeled examples and 60 queries. Brier is the average squared distance between probability and binary outcome. Lower is better. The last two columns show **confident errors per 60**.

| flips | Base Brier | Smudge Brier | Logistic | Context rate | Base secondary | Changed secondary |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.12304 | 0.13878 | 0.08517 | 0.25000 | 5.4000 | 4.5200 |
| 4 | 0.18016 | 0.15461 | 0.10808 | 0.25300 | 7.3400 | 4.0400 |
| 8 | 0.19688 | 0.16162 | 0.12848 | 0.25300 | 8.0200 | 3.7200 |
| 12 | 0.23128 | 0.18661 | 0.16007 | 0.25175 | 9.4800 | 4.5400 |

### At 8 flips

| Task | Two measurements → positive target | Base Brier | Smudge Brier | Better splits |
|---|---|---:|---:|---:|
| Iris | sepal length / petal length → 0 | 0.30583 | 0.21015 | 10/10 |
| Wine | flavanoids / color intensity → 0 | 0.10070 | 0.07888 | 9/10 |
| Digits | pixels 19 / 44 → 1 | 0.16282 | 0.14641 | 7/10 |
| Tumour | mean concave points / worst radius → 0 | 0.16267 | 0.13895 | 8/10 |
| Diabetes | bmi / s5 → target > 150 | 0.25238 | 0.23372 | 8/10 |

[All 800 split records](splits.csv) · [Full summaries and checkpoint hashes](results.json) · [Baseline trace](baseline.json) · [Changed trace](changed.json)

The control condition (0 flips) gives 0.1230 versus 0.1388. Check the logistic and constant references before deciding which model to use. The logistic model fits standardized inputs with regularized logistic regression on each context. The constant predicts the observed context fraction. The original two-column tasks are intentionally small. The datasets come from [scikit-learn](https://scikit-learn.org/stable/datasets/toy_dataset.html). Class IDs and flattened pixel indices are zero-based. Tumour is Wisconsin diagnostic breast cancer. Diabetes is a binary threshold on the original regression outcome for this experiment only. No medical use is intended.

Real annotators may systematically confuse one class. Random reversals cannot simulate all of that behavior. Repeated splits overlap, so win counts are descriptive. Only one pretraining seed was run. No result here establishes superiority over production TabPFN.

## Reproduce on CPU

Use Python 3.12 in a clean environment. The included [baseline.pt](baseline.pt) and [changed.pt](changed.pt) are CPU state dictionaries. Test the saved evidence first.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify.py
python lab.py --task Iris --seed 0
python evaluate.py
```

[A single paired run](lab.txt) shows mean forecasts and squared probability error for one real split. Try other tasks with `python lab.py --help`.

For a complete rerun in a disposable checkout, use the following. It overwrites the local checkpoints and reports.

```bash
python train.py baseline
python train.py changed
python evaluate.py
python verify.py
```

Observed training loop times on a shared AMD EPYC 9V74 CPU with one PyTorch thread per process were 577.73 s and 584.96 s under concurrent load. Runtime and floating point results vary. The verifier checks checkpoint hashes, aggregates, the intervention and invariance to query neighbors and row ordering.

Himanshu Kumar · [Advent Door 22](https://platform.priorlabs.ai/advent/day/22) · Original implementation and generated checkpoints released under [Apache 2.0](LICENSE). External datasets and dependencies retain their own terms.
