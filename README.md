<div align="center">

# Heavy-Tailed Memory Traces in Long-Horizon Language Agents

**Xinyuan Song · Zekun Cai**

<p align="center">
  <a href="https://arxiv.org/abs/2610.00010"><img src="https://img.shields.io/badge/arXiv-2610.00010-b31b1b.svg" alt="arXiv:2610.00010"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+"></a>
</p>

<p align="center">
  <a href="#-key-contributions"><b>Key Contributions</b></a> &nbsp;·&nbsp;
  <a href="#-paper-figures"><b>Paper Figures</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#-reproduction-scripts"><b>Reproduction Scripts</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

Official code for **Heavy-Tailed Memory Traces in Long-Horizon Language Agents**.

This repository studies heavy-tailed memory usage in long-horizon language agents. Repeated retrieval produces policy-dependent concentration: random-walk traces are primarily log-normal-compatible, while semantic LLM policies produce the strongest truncated-power-law-compatible traces. Core–Tail Memory Controller (CTMC) uses a single rank exponent `tau` to allocate a finite prompt budget between individual core records and a summarized tail, without retraining the base model.

## 📌 At A Glance

| Artifact review question | Entry point |
| :-- | :-- |
| **Research question** | How is memory usage concentrated across stored information, and can that concentration guide finite-budget allocation? |
| **Core method** | The project studies random-walk, LLM-policy, retriever, and Core–Tail Memory Controller regimes under controlled comparisons. |
| **Included artifacts** | Figures, retrieval ladders, reproduction scripts, expected artifacts, and key reported results. |
| **Fast validation** | `python scripts/run_random_walk_scaling.py --out_dir results/quick --graph_types scale_free --n_nodes 100 --seeds 42 --n_steps 1000` |
| **Paper-scale reproduction** | Random-walk, LLM-policy, CTMC, tau sweep, topology control, seed CI, replay, and ALFWorld scripts. |

## ✨ Key Contributions

- **Synthetic graph-world generator** for controlled topology, scale, and payload semantics.
- **LLM-policy walker experiments** with an OpenAI-compatible chat-completions API.
- **Memory baselines** including full history, sliding window, flat retrieval, frequency cache, recency cache, hierarchical summary, graph memory, and CTMC.
- **Distribution-analysis artifacts** for log-normal, power-law, truncated power-law, and temporal PSD checks.
- **ALFWorld external-validity script** for task-level token and tail-retrieval behavior.

## 🎨 Paper Figures

<p align="center">
  <img src="assets/figures/figure1_ctmc_agent_loop.svg" alt="Core–Tail Memory Controller agent loop" width="100%">
</p>

<div align="center">

<sub>**Figure 1. CTMC agent loop.** Retrieve and rank candidates from structured memory, allocate context between individual core records and a summarized tail, and serialize the context for a frozen LLM. Next-state predictions are evaluated before the new transition is written back to memory. The loop records state-prediction error, retrieval counts, and API prompt tokens.</sub>

<sub>[Figure 1: selectable-text PDF](assets/figures/figure1_ctmc_agent_loop.pdf) · [SVG](assets/figures/figure1_ctmc_agent_loop.svg)</sub>

</div>

<p align="center">
  <img src="assets/figures/figure2_ctmc_memory_audit.svg" alt="Memory audit and CTMC allocation pipeline" width="100%">
</p>

<div align="center">

<sub>**Figure 2. Memory audit and CTMC allocation pipeline.** Memory-access traces from random-walk and semantic LLM policies are audited for tail-family compatibility. The observed concentration motivates CTMC: retrieve and rank candidates, allocate the prompt budget according to `ω_t(r; τ) ∝ r^(−τ)`, and combine a compact core with summarized lower-priority evidence.</sub>

<sub>[Figure 2: selectable-text PDF](assets/figures/figure2_ctmc_memory_audit.pdf) · [SVG](assets/figures/figure2_ctmc_memory_audit.svg)</sub>

</div>

## 📁 Repository Structure

```text
world-model-self-organized-criticality/
├── assets/figures/
├── data/toy_graph.json
├── scripts/
│   ├── run_random_walk_scaling.py
│   ├── run_llm_policy.py
│   ├── run_method_comparison.py
│   ├── run_ctwm_comparison.py
│   ├── run_tau_sweep.py
│   ├── run_topology_control.py
│   ├── run_seed_ci.py
│   ├── run_frozen_replay.py
│   ├── run_sanity.py
│   └── run_alfworld.py
├── src/worldmodelsoc/
│   ├── env/
│   ├── memory/
│   └── pipeline/
├── tests/
├── requirements.txt
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

## 💻 Installation

```bash
git clone https://github.com/Hik289/world-model-self-organized-criticality.git
cd world-model-self-organized-criticality
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

For ALFWorld:

```bash
pip install -e ".[alfworld]"
```

## 🔑 API Configuration

LLM-based scripts use an OpenAI-compatible chat-completions endpoint. For the
OpenAI API, set:

```bash
export LLM_API_KEY="your-api-key"
export LLM_MODEL="gpt-4o-mini"
```

Set `LLM_API_BASE_URL` when using another compatible provider. The standard
`OPENAI_API_KEY` variable is also accepted.

Alternatively, place the key at `.secrets/llm.key` and keep `.secrets/` untracked:

```bash
mkdir -p .secrets
printf '%s\n' "your-api-key" > .secrets/llm.key
```

## 🚀 Quick Start

Run a CPU-only random-walk scaling smoke test:

```bash
python scripts/run_random_walk_scaling.py \
  --n_steps 1000 \
  --n_nodes 100 \
  --seeds 42 \
  --graph_types scale_free \
  --out_dir results/random_walk_scaling_smoke
```

Run an LLM-policy walk:

```bash
python scripts/run_llm_policy.py \
  --graph_type scale_free \
  --n_nodes 100 \
  --n_steps 2000 \
  --seed 42 \
  --budget_usd 1.0 \
  --out_dir results/llm_policy
```

Compare memory methods (the existing `B8_CTWM` identifier invokes the method now named CTMC in the paper):

```bash
python scripts/run_ctwm_comparison.py \
  --n_nodes 100 \
  --n_steps 2000 \
  --seed 42 \
  --tau 1.0 \
  --methods B7_GraphMemory B8_CTWM \
  --out_dir results/ctwm_comparison
```

Sweep the tail coefficient:

```bash
python scripts/run_tau_sweep.py \
  --tau 1.0 \
  --n_steps 2000 \
  --seed 42 \
  --budget_usd 1.0 \
  --out_dir results/tau_sweep
```

## 🧪 Reproduction Scripts

| Script | Purpose |
| :-- | :-- |
| `scripts/run_random_walk_scaling.py` | Random-walk graph scaling across topologies, sizes, and seeds. |
| `scripts/run_llm_policy.py` | Replace random walk with LLM semantic policy on the same graph-world setup. |
| `scripts/run_method_comparison.py` | Compare standard memory baselines under true prompt concatenation. |
| `scripts/run_ctwm_comparison.py` | Compare compact CTMC against graph-memory and cache baselines. |
| `scripts/run_tau_sweep.py` | Study how `tau` changes memory concentration and tail retrieval. |
| `scripts/run_topology_control.py` | Run LLM-policy controls on non-scale-free graph families. |
| `scripts/run_seed_ci.py` | Compute seed confidence intervals for graph memory and CTMC. |
| `scripts/run_frozen_replay.py` | Replay frozen trajectories to separate encoding effects from path variance. |
| `scripts/run_sanity.py` | Run the API-backed five-state end-to-end pipeline check. |
| `scripts/run_alfworld.py` | External-validity run on ALFWorld tasks. |

## 📤 Expected Artifacts

Each run writes JSON/JSONL artifacts under the requested `--out_dir`, typically:

- `*_mem_counts.json`: memory access frequency counts.
- `*_state_counts.json`: state visitation frequency counts.
- `*_trans_counts.json`: transition frequency counts.
- `*_mem_time.jsonl`: temporal memory-access sidecar for PSD analysis.
- `*_actions.jsonl`: Per-step LLM policy action log.
- `*_meta.json`: summary statistics, token accounting, and distribution-fit fields.

## 📊 Key Results Reported in the Paper

| Result | Summary |
| :-- | :-- |
| **Random-walk access** | Log-normal better explains random-walk memory access across controlled graph scales. |
| **LLM-policy access** | Semantically driven action choice yields truncated-power-law-compatible memory access. |
| **CTMC efficiency** | CTMC reduces prompt tokens and tail-state prediction error while preserving synthetic state and transition coverage. |
| **Tau control** | Increasing `tau` concentrates the rank-based allocation toward the core; lower-priority evidence remains represented by a tail summary. |
| **Cross-benchmark efficiency** | The paper reports prompt-token savings on ALFWorld and a 24.48% reduction on LongMemEval with aggregate accuracy parity. |

## 📦 Artifact Notes

Reproduction notes are in [docs/ARTIFACT.md](docs/ARTIFACT.md): environment files, smoke checks, data boundaries, and paper-scale entry points.

## 🔁 Reproducibility Notes

- **Release.** Source code, configuration files, and runnable entry points are tracked here.
- **Runs.** Start with the smoke or quick-start commands before full grids; record commit hash, Python version, model/backend identifiers, seeds, and command-line arguments.
- **Data.** Large datasets, benchmark downloads, generated outputs, and API keys are not tracked. Use the data/configuration notes above to recreate or point to local copies.
- **Reporting.** Keep raw run folders fixed for paper-scale runs and regenerate tables or figures from logged artifacts with the listed scripts.

## 📝 Citation

```bibtex
@misc{song2026heavytailedmemorytraces,
  title         = {Heavy-Tailed Memory Traces in Long-Horizon Language Agents},
  author        = {Xinyuan Song and Zekun Cai},
  year          = {2026},
  eprint        = {2610.00010},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2610.00010},
  url           = {https://arxiv.org/abs/2610.00010}
}
```

## 📜 License

This project is released under the MIT License. See [LICENSE](LICENSE).
