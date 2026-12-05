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

## Run

Install into an active Python 3.12 environment with CUDA-enabled PyTorch. Use paths on shared storage for `DATA_ROOT`, `RUN_ROOT`, and the model cache. The default pretrained model is [public GPT-2 revision 607a30d783df](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). Set `BASE_MODEL` to a local copy of that snapshot for offline execution.

```bash
python -m pip install -e '.[dev]'
pre-commit install
pre-commit run --all-files

export DATA_ROOT=/path/to/verified/splits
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

The report command writes four SVG figures and a Markdown table. Per-example predictions, per-depth BFS measurements, basis ranks, intervention metrics and bootstrap intervals are recorded alongside the report inputs.

## Results status

The following values are the paper's GPT-2 references. Reproduced figures and accuracy estimates depend on completion of the full runs. [Paper, Table 17](https://arxiv.org/pdf/2606.12689v2)

| Run | Six thoughts | Zero thoughts |
| --- | ---: | ---: |
| ProsQA Coconut | 98.0% | 97.8% |
| ProsQA PaT | 95.4% | 95.6% |
| GSM8K-Aug Coconut | 35.7% | 7.7% |
