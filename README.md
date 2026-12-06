# Interpreting Latents Reproduction

Independent GPT-2 small (124M) reproduction of selected results from [Aswal et al., arXiv:2606.12689v2](https://arxiv.org/abs/2606.12689v2). The experiments compare how Coconut and Pause-as-thought represent graph frontiers, how much predictions depend on six thought positions, and how the loss-sensitive parts of recurrent states affect answers.

## Training recipes

| Recipe | Epoch indices | Curriculum | Effective batch |
| --- | --- | --- | ---: |
| `prosqa-coconut` | 0–49 | One thought per stage, five epochs per stage, up to six | 256 |
| `prosqa-pat` | 0–49 | The same stages with a shared learned pause embedding | 128 |
| `gsm-cot` | 0–24 | Explicit rationale supervision | 128 |
| `gsm-coconut` | 3–24 | Two thoughts per stage, three epochs per stage, up to six | 128 |

All runs use AdamW with learning rate `1e-4`, weight decay `0.01`, FP32 parameters and loss, and TF32 matrix multiplications on supported GPUs. The optimizer starts fresh when the curriculum changes. At each stage, thought slots replace the corresponding leading rationale steps. After the final stage, training drops the remaining rationale. The GSM Coconut run starts from the GSM CoT checkpoint with the highest validation accuracy and initializes the newly added embeddings from that checkpoint's `<<` token. Every run keeps the highest-scoring validation checkpoint, choosing the earliest epoch on a tie.

## Data

Set `DATA_ROOT` to a shared directory containing `manifest.json` and the six JSON splits below. The loader verifies each split's SHA‑256 and row count before use. The files came from the [authors' dataset directory at revision a179b9719266](https://github.com/darpanaswal/InterpretingLatents/tree/a179b97192667b7d4c64b50b736b6d276cf82d86/data).

| Task | Files | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| ProsQA | `prosqa_{train,valid,test}.json` | 17,886 | 300 | 500 |
| GSM8K-Aug | `gsm_{train,valid,test}.json` | 385,620 | 500 | 1,319 |

The [split manifest](data/manifest.json) records the source revision, row counts, and SHA-256 hashes used in the experiments. To stage the data on shared storage, run the following from the repository root.

```bash
export DATA_ROOT=/path/to/verified/splits
mkdir -p "$DATA_ROOT"
cp data/manifest.json "$DATA_ROOT/manifest.json"
data_source=$(python -c 'import json; print(json.load(open("data/manifest.json"))["source"])')
for task in prosqa gsm; do
  for split in train valid test; do
    file="${task}_${split}.json"
    curl --fail --location --retry 2 "$data_source/$file" --output "$DATA_ROOT/$file.part" &&
      mv "$DATA_ROOT/$file.part" "$DATA_ROOT/$file"
  done
done
```

## Run

Install into an active Python 3.12 environment with CUDA-enabled PyTorch. The reproduced runs used PyTorch 2.15.0+cu132 and Transformers 5.22.1 on A100 GPUs. Use paths on shared storage for `DATA_ROOT`, `RUN_ROOT`, and the model cache. The default pretrained model is [public GPT-2 revision 607a30d783df](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). Set `BASE_MODEL` to a local copy of that snapshot for offline execution.

```bash
python -m pip install -e '.[dev]'
pre-commit install
pre-commit run --all-files

export RUN_ROOT=/path/to/run/artifacts
export HF_HOME="$RUN_ROOT/hub"
```

The following commands are the worker entry points for four GPUs on one node. Submit the full recipes through the configured `expctl` research profile with medium priority. Start with the two ProsQA runs. The GSM CoT run must finish before launching GSM Coconut.

```bash
torchrun --standalone --nproc-per-node=4 -m reproduction.train prosqa-coconut \
  --output "$RUN_ROOT/prosqa-coconut"
torchrun --standalone --nproc-per-node=4 -m reproduction.train prosqa-pat \
  --output "$RUN_ROOT/prosqa-pat"
torchrun --standalone --nproc-per-node=4 -m reproduction.train gsm-cot \
  --output "$RUN_ROOT/gsm-cot"
torchrun --standalone --nproc-per-node=4 -m reproduction.train gsm-coconut \
  --initial "$RUN_ROOT/gsm-cot/best.pt" --output "$RUN_ROOT/gsm-coconut"
```

An interrupted run resumes at the first unsaved epoch when relaunched with the same configuration. `latest.pt` stores model, optimizer and per-rank PyTorch RNG states. `best.pt` contains the validation-selected weights and data provenance. `history.json` records validation scores, padded training tokens and elapsed training time. To check a single GPU before submission, run `REPRO_TEST_DEVICE=cuda python -m pytest -q`.

## Held-out evaluation

```bash
for run in prosqa-coconut prosqa-pat gsm-coconut; do
  python -m reproduction.analysis --checkpoint "$RUN_ROOT/$run/best.pt" \
    --output "$RUN_ROOT/results/$run"
done
python -m reproduction.report --results "$RUN_ROOT/results" --output "$RUN_ROOT/report"
```

- **BFS profiles.** At steps 0–4, score names on the shortest-path frontier after the ` Every` prefix. Step zero uses direct children. Match the reference script by including examples with at least two candidates at the requested depth. Normalize within each frontier for entropy, and use raw sequence probabilities for both probability-mass metrics. The output includes example counts at each depth.
- **Thought removal.** Compare greedy answers on the same held-out items with six and zero thought slots. Both settings keep the start and end markers. Report accuracy and its paired difference with 1,000 percentile bootstrap resamples, plus the exact two-sided McNemar p-value and counts of discordant pairs.
- **Gradient subspaces.** Fit uncentered SVDs to the partial gradients of summed gold-answer token NLL, using a separate basis for each of the six recurrent inputs. Keep the smallest rank that covers at least 95% of squared singular values. Compare with rank-matched Gaussian QR bases at `α = 0, 1, 25, 100`. The paper protocol fits on the test items. The validation-fit check also evaluates on the complete test split. Adjacent-step overlap is the mean squared cosine of principal angles.

The report command writes four SVG figures and a Markdown table. Use `--recipes prosqa-coconut prosqa-pat` to render only the two ProsQA runs. Per-example predictions, per-depth BFS measurements, basis ranks, intervention metrics and bootstrap intervals are recorded alongside the report inputs.

## ProsQA held-out results

Both models completed 50 epochs with seed 0. Coconut used the best validation checkpoint from epoch index 39 (93.0% validation accuracy). PaT used epoch index 36 (98.0%). The paired test uses all 500 test examples. The paper's GPT-2 reference scores come from [Table 17](https://arxiv.org/pdf/2606.12689v2).

| Run | Six thoughts | Zero thoughts | Paired difference [95% CI], pp | Exact McNemar p | Paper six / zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| ProsQA Coconut | 91.2% | 91.0% | +0.2 [0.0, +0.6] | 1.0 | 98.0% / 97.8% |
| ProsQA PaT | 96.2% | 96.4% | −0.2 [−0.6, 0.0] | 1.0 | 95.4% / 95.6% |

Thought removal changes correctness on one example per model. The paired differences match the paper. Coconut's absolute accuracies are 6.8 percentage points below the paper in both conditions. PaT's are 0.8 percentage points above.

![Paired test accuracy change after thought removal](figures/prosqa/thought-removal.svg)

### Graph frontiers

Both models assign more probability to target-reaching nodes and show lower normalized entropy at the deeper frontiers. PaT reproduces the broad BFS-like pattern. It also shows a sharper change from step 3 to step 4. Among the 170 examples with eligible frontiers at both depths, target-reaching mass rises by 0.451 for PaT and by 0.016 for Coconut. The paired 95% intervals are [0.368, 0.526] and [−0.090, 0.128], respectively. Compare [Figure 1a](https://arxiv.org/pdf/2606.12689v2).

![Frontier entropy and probability mass by thought step](figures/prosqa/bfs.svg)

### Gradient-subspace interventions

On the ProsQA Coconut test set, ablation and the identity condition preserve all answers with the test-fitted basis. At α = 100, answer flip rates are 35.6% with the gradient basis and 19.0% with the rank-matched random basis. The corresponding accuracies are 58.4% and 76.0%. The gradient flip rate is close to the paper's 34.4%. The random control is more disruptive than its 1.2% reference. See [Table 24](https://arxiv.org/pdf/2606.12689v2).

![Interventions with gradient bases fitted on test](figures/prosqa/subspaces-test.svg)

With bases fitted on validation and evaluated on test, α = 100 flips 5.4% of answers for the gradient basis and 1.2% for the random control. Test accuracies are 87.4% and 90.4%. In both fits, adjacent-step overlap is at least 0.79 for gradient bases and at most 0.05 for random bases. Compare [Figure 5](https://arxiv.org/pdf/2606.12689v2).

![Interventions with gradient bases fitted on validation](figures/prosqa/subspaces-valid.svg)

<!-- gsm-results:start -->

## GSM8K-Aug held-out results

The CoT initializer was selected at epoch index 15 (45.4% validation accuracy). The Coconut checkpoint was selected at epoch index 22 (36.6% validation accuracy). The selected GPT-2 Coconut checkpoint achieved **34.12%** with six thoughts and **8.49%** with zero on all 1,319 test examples. The paired change was **+25.63 percentage points** (95% CI [+23.12, +28.21]). The exact McNemar p-value was 3.109e-76.

The paper reports 35.7% and 7.7%, respectively. The reproduced six-thought accuracy is 1.58 percentage points lower and the zero-thought accuracy is 0.79 points higher. [Paper, Table 17](https://arxiv.org/pdf/2606.12689v2)

At α = 0, removing the gradient projection reduces GSM8K-Aug accuracy from 34.12% to 9.93% with a test-fitted basis and to 11.52% with a validation-fitted basis. Rank-matched random ablation yields 31.99% and 33.43%, respectively. The paper's test-fitted comparison is 9.2% and 34.6%. At α = 100, both test-fitted bases are disruptive. The gradient and random bases flip 83.7% and 85.2% of answers, compared with 85.7% and 85.4% in the paper. Validation-fitted bases give 83.7% and 85.1%. See [Tables 23–24](https://arxiv.org/pdf/2606.12689v2).

Adjacent-step gradient-subspace overlap ranges from 0.41 to 0.51 across the two fits on GSM8K-Aug, compared with 0.79 to 1.00 on ProsQA. This reproduces the relative stability across tasks. See [Figure 5](https://arxiv.org/pdf/2606.12689v2) and the [combined results and figures](figures/full/results.md).

![Gradient-subspace tests with bases fitted on validation](figures/full/subspaces-valid.svg)

<!-- gsm-results:end -->

## Training compute

The four training loops consumed **66.57 A100-hours** based on the logged duration of each epoch. The throughput below uses padded tokens.

| Run | A100-hours | Padded tokens/s/GPU |
| --- | ---: | ---: |
| ProsQA Coconut | 5.60 | 21,277 |
| ProsQA PaT | 2.27 | 52,473 |
| GSM8K-Aug CoT | 9.55 | 30,845 |
| GSM8K-Aug Coconut | 49.14 | 4,104 |
