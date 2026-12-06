# Artifact Guide

Operational notes for reproducing `Heavy-Tailed Memory Traces in Long-Horizon Language Agents` from the public `world-model-self-organized-criticality` repository.

## Review Path

- `src/`: Core source code and reusable implementations.
- `scripts/`: Command-line entry points for experiments, analysis, or reproduction.
- `assets/`: README and paper-facing visual assets.

## Environment Files

- `requirements.txt`: Primary Python dependency list.
- `pyproject.toml`: Package metadata and optional extras when available.

## Smoke Checks

Run these checks before long jobs:

```bash
python -m unittest discover -s tests -v
python -m compileall -q .
```

After configuring an LLM endpoint, run the API-backed pipeline check with:

```bash
python scripts/run_sanity.py
```

## Reproduction Entry Points

Main tracked entry points for paper-scale or benchmark-scale runs:

- `python scripts/run_alfworld.py`
- `python scripts/run_ctwm_comparison.py`
- `python scripts/run_frozen_replay.py`
- `python scripts/run_llm_policy.py`
- `python scripts/run_method_comparison.py`
- `python scripts/run_random_walk_scaling.py`
- `python scripts/run_sanity.py`
- `python scripts/run_seed_ci.py`
- `python scripts/run_tau_sweep.py`
- `python scripts/run_topology_control.py`

## Figure Assets

- `assets/figures/figure1_ctmc_agent_loop.svg`: CTMC agent loop (Figure 1), with visible text labels.
- `assets/figures/figure1_ctmc_agent_loop.pdf`: Figure 1 with embedded fonts and selectable text.
- `assets/figures/figure1_vector_text/`: label manifest and reproduction script.
- `assets/figures/figure1_ctmc_agent_loop.png`: original Figure 1 artwork source. The PDF/SVG preserve the raster artwork; only the labels are replaced by text.
- `assets/figures/figure2_ctmc_memory_audit.svg`: memory audit and CTMC allocation (Figure 2), with visible text labels.
- `assets/figures/figure2_ctmc_memory_audit.pdf`: Figure 2 with embedded fonts and selectable text.
- `assets/figures/figure2_vector_text/`: label manifest and reproduction script.
- `assets/figures/figure2_ctmc_memory_audit.png`: original Figure 2 artwork source. The PDF/SVG preserve the raster artwork; only the labels are replaced by text.

## Data And Outputs

- API-backed runs read credentials from environment variables or the untracked
  key files documented in the README; never commit real keys.
- Record provider endpoint, model/deployment name, sampling parameters, and execution date for every API-backed table or figure.
- Treat generated JSONL files, logs, caches, model checkpoints, and benchmark downloads as local artifacts unless explicitly tracked as fixtures.
- For stochastic experiments, record seeds, task counts, dataset splits, and the exact git commit used for the run.

## Reporting Checklist

- `git rev-parse HEAD`
- Python version and dependency-install command
- Full command line for every table, figure, or benchmark cell
- Paths to raw outputs and aggregation scripts
- External data, benchmark, or API-backed steps that were intentionally skipped
