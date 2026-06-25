# HyGRAM — Hybrid Graph–Vector Memory for Multi-Session LLM Agents

**An empirical study (with a negative result).** HyGRAM stores multi-session
conversational memory as a temporally-annotated knowledge graph and retrieves it
by combining dense vector seeding with bounded graph traversal and temporal
consolidation. We test whether this beats plain vector retrieval for long-term
agent memory on the **LoCoMo** benchmark, using **entirely free / open tooling**
(open models via Ollama, sentence-transformers, NetworkX, a NumPy vector index).

**Headline finding:** across **two extractor scales (3B and 7B)**, the hybrid
graph memory did **not** outperform a flat vector baseline — and the stronger
7B extractor *widened* the gap rather than closing it. We trace this to lossy
triple extraction: turning dialogue into triples discards signal that flat
retrieval keeps. Full discussion is in the paper.

## Results at a glance (LoCoMo, single seed)

| Condition | 3B Accuracy (%) | 7B Accuracy (%) |
|---|---|---|
| no_memory | 0.0 | 0.0 |
| **vector_only** | **9.67** | **26.0** |
| graph_only | 2.33 | 6.0 |
| hygram (full) | 4.67 | 8.0 |
| hygram − temporal | 4.67 | 8.0 |

3B run: 300 questions/condition. 7B run: 50 questions/condition. See `results/`.
Per-category numbers and CIs are in `results/{3b,7b}/summary.md`.

## Repository structure

```
src/
  hygram.py          core: LLM client, embedder, temporal KG, hybrid retrieval, judging
  hg_data.py         LoCoMo / DMR loaders (normalized schema)
  run_experiment.py  CLI: build memory, evaluate all conditions, write tables
  selftest.py        offline logic test (no GPU/data needed)
notebooks/
  HyGRAM_Colab_7B.ipynb   one-click reproduction on a free Colab T4 GPU
results/
  3b/ , 7b/          measured summary.json / summary.md (+ 7b per_question.csv)
figures/
  fig1.(svg|png)     architecture;  fig2.(svg|png)  worked retrieval example
requirements.txt
```

## Reproduce

**Fastest (free Colab GPU):** open `notebooks/HyGRAM_Colab_7B.ipynb`, set
Runtime → T4 GPU, Run all. It installs Ollama + an open model, runs the
self-test, downloads LoCoMo, and runs the study.

**Local:**
```bash
pip install -r requirements.txt
python src/selftest.py                       # must print ALL CHECKS PASSED
# install Ollama, then:  ollama pull qwen2.5:7b-instruct
python src/run_experiment.py --dataset locomo --data locomo10.json \
    --embedder st --model qwen2.5:7b-instruct --seeds 0 --max-qa-per-conv 8 \
    --conditions no_memory vector_only graph_only hygram hygram_no_temporal \
    --out runs/locomo_7b
```

LoCoMo data: https://github.com/snap-research/locomo (cite the version/commit you use).

## Limitations (read before reusing)

Small, single-seed runs (10 public LoCoMo conversations; 7B per-category counts
as low as n=2); the same model does extraction, generation, and judging (the
judge is uncalibrated); NetworkX/NumPy stand in for Neo4j/ChromaDB. The reliable
signal is the consistent *direction* across both runs, not any single number.

## Citation

If you use this code or result, please cite the accompanying paper:
> M. Ismail and A. Akram, "When Does Graph-Structured Memory Help Multi-Session
> LLM Agents? An Empirical Study of HyGRAM," 2026.

## License

MIT — see `LICENSE`.
