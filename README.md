# MMView

Companion code for [**Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning**](https://arxiv.org/pdf/2612.40043).

MMView assigns eight views of a multimodal table to members of a tabular ensemble.
The first K views use independently fine-tuned LoRA adapters. The other views use
frozen encoder layers. The paper compares the four-adapter mix with both endpoints
and varies K from 0 to 8.

**[Precomputed embeddings on Hugging Face](https://huggingface.co/datasets/mrsergazinov/multabench-mmview-embeddings)** cover all 80 datasets, both encoder sizes and all six official folds.
One download per dataset, size and fold supports every K from 0 to 8. The head
selects views at run time. [Try one fold](REPRODUCE.md#try-one-fold) without
fine-tuning an encoder.

## Rebuild the paper results on CPU

From the repository root, with Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/), run

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements-figures.txt
python tests/test_results.py
python bin/make_figures.py
```

This checks the run grid and the six-fold mean errors, then writes six plots and five
LaTeX tables to `figures/`. It requires only the included CSVs. The two method
illustrations in the manuscript are separate artwork. Use `--out DIR` to change the
destination or `--results DIR` to read another set of analyses.

The single-column arXiv version uses Matplotlib 3.11.2. To reproduce its
rendering in a separate environment, run

```bash
uv run --isolated --no-project --python 3.12 --with matplotlib==3.11.2 \
  --with numpy==2.3.1 --with pandas==2.3.1 --with scipy==1.16.0 \
  python bin/make_figures.py --layout single --out figures/arxiv
```

## Code and evidence

| Question | Code | Saved results |
| --- | --- | --- |
| How are views selected, fitted and pooled? | [MMView](bin/multabench/interfaces/mmview.py), [Kumo](bin/multabench/baselines/kumo_tabular.py) | [Per-run errors](exp/replay/data.csv) |
| How are adapters trained together? | [Packed LoRA](bin/multabench/finetune/packed_lora.py), [embedding pipeline](bin/multabench/embeddings/compute.py) | [Cost](exp/cost_front/data.csv) |
| Does mixing help? | [Paired comparisons](bin/analysis/mix.py), [baselines](bin/analysis/baselines.py) | [Mix](exp/mix/data.csv), [baselines](exp/baselines-k4/data.csv) |
| How much does K matter? | [Budget and slot ablation](bin/analysis/k_curve.py) | [K curves](exp/k_curve/curve.csv) |
| How much do adapters memorize? | [Probes](bin/analysis/probe.py), [gain vs. gap](bin/analysis/gain_vs_overfit.py) | [Probe scores](exp/probe/data.csv), [gain](exp/gain_vs_overfit/data.csv) |
| What changes with cross-fitting? | [Experiment](bin/crossfit.py), [half context](bin/analysis/crossfit_effect.py), [full context](bin/analysis/oof_effect.py), [shift](bin/analysis/oof_shift.py) | [Half](exp/crossfit_effect/data.csv), [full](exp/oof_effect/data.csv), [shift](exp/oof_shift/data.csv) |
| Where does MMView rank? | [Boards](bin/analysis/boards.py), [cost](bin/analysis/cost_front.py) | [Ratings](exp/boards/data.csv), [timings](exp/cost_front/data.csv) |

See [Reproducing the experiments](REPRODUCE.md) for GPU setup, commands and data requirements.

## Attribution

MMView is released under the [MIT license](LICENSE).
This repository includes modified files from [MulTaBench](https://github.com/alanarazi7/MulTaBench/tree/89fa285f1118b14302d3a6339d6b0ecbbdc4e352)
under its [MIT license](LICENSE-MulTaBench). The experiment environment uses the remaining files
from that revision. Datasets, model weights and their respective terms are supplied
by their original providers.
