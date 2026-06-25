"""
HyGRAM experiment runner.

Builds per-conversation memory, evaluates every condition on every QA pair,
and writes per-question rows (CSV) plus an aggregated summary (Markdown + JSON)
whose tables map directly onto Tables 4 and 5 of the paper.

Examples
--------
# Fast smoke test on a tiny slice (use this first to confirm everything works):
python run_experiment.py --dataset locomo --data locomo10.json \
    --model qwen2.5:7b-instruct --embedder st --smoke --out runs/smoke

# Scoped study (recommended for the paper): full file, 2 seeds.
python run_experiment.py --dataset locomo --data locomo10.json \
    --model qwen2.5:7b-instruct --embedder st --seeds 0 1 --out runs/locomo

Conditions: no_memory, full_context, vector_only, graph_only, hygram,
hygram_no_temporal, hygram_h1.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import statistics
from collections import defaultdict
from typing import Dict, List

import hygram as H
import hg_data as D


# ---------------------------------------------------------------------------
# Memory construction
# ---------------------------------------------------------------------------


def build_memory(conv: dict, llm, embedder, seed: int):
    """Return (kg, kg_raw, node_index, chunk_index, sessions_text, now)."""
    kg = H.TemporalKG()
    vocab: set = set()
    for sess in conv["sessions"]:
        ts = sess["idx"]
        triples = H.extract_triples(llm, D.session_text(sess), ts, vocab, seed=seed)
        kg.add_triples(triples, ts)
        vocab |= kg.relation_vocab
    kg_raw = copy.deepcopy(kg)          # pre-consolidation (for ablation)
    kg.consolidate()                    # temporal invalidation

    # entity node index (for dense seeding)
    node_index = H.VectorStore(embedder)
    node_ids = list(kg.g.nodes())
    if node_ids:
        node_index.add(node_ids, [kg.node_label(n) for n in node_ids])

    # flat chunk index (for vector-only baseline)
    chunk_index = H.VectorStore(embedder)
    chunks = D.turn_chunks(conv["sessions"])
    if chunks:
        chunk_index.add([c["id"] for c in chunks], [c["text"] for c in chunks],
                        [{"t": c["t"]} for c in chunks])

    sessions_text = [D.session_text(s) for s in conv["sessions"]]
    now = max((s["idx"] for s in conv["sessions"]), default=0)
    return kg, kg_raw, node_index, chunk_index, sessions_text, now


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------


def get_memory(condition: str, query: str, ctx, embedder) -> tuple:
    kg, kg_raw, node_index, chunk_index, sessions_text, now = ctx
    cfg = H.RetrievalConfig()
    if condition == "no_memory":
        return "", {"latency_ms": 0.0, "n_nodes": 0}
    if condition == "full_context":
        return H.full_context(sessions_text)
    if condition == "vector_only":
        return H.vector_only_retrieve(query, chunk_index)
    if condition == "graph_only":
        return H.graph_only_retrieve(query, kg, node_index, embedder, now, cfg)
    if condition == "hygram":
        return H.hygram_retrieve(query, kg, node_index, embedder, now, cfg)
    if condition == "hygram_h1":
        c = H.RetrievalConfig(hops=1)
        return H.hygram_retrieve(query, kg, node_index, embedder, now, c)
    if condition == "hygram_no_temporal":
        # use the un-consolidated graph and keep superseded facts
        ni = H.VectorStore(embedder)
        ids = list(kg_raw.g.nodes())
        if ids:
            ni.add(ids, [kg_raw.node_label(n) for n in ids])
        c = H.RetrievalConfig(valid_only=False, include_historical=True)
        return H.hygram_retrieve(query, kg_raw, ni, embedder, now, c)
    raise ValueError(f"unknown condition {condition}")


DEFAULT_CONDITIONS = ["no_memory", "full_context", "vector_only",
                      "graph_only", "hygram", "hygram_no_temporal", "hygram_h1"]


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------


def run(args):
    os.makedirs(args.out, exist_ok=True)

    if args.embedder == "st":
        embedder = H.STEmbedder()
    else:
        embedder = H.HashEmbedder()

    if args.mock:
        llm = H.MockLLM()
    else:
        llm = H.OllamaLLM(model=args.model, host=args.host)

    loader = D.load_locomo if args.dataset == "locomo" else D.load_dmr
    conversations = loader(args.data)
    if args.smoke:
        conversations = conversations[:args.smoke_convos]
    elif args.max_convos:
        conversations = conversations[:args.max_convos]

    rows = []
    for ci, conv in enumerate(conversations):
        for seed in args.seeds:
            ctx = build_memory(conv, llm, embedder, seed)
            kg = ctx[0]
            facts_all = kg.linearize(set(kg.g.nodes()))  # for contradiction check
            qa_items = conv["qa"]
            if args.smoke:
                qa_items = qa_items[:args.smoke_qa]
            elif args.max_qa_per_conv:
                qa_items = qa_items[:args.max_qa_per_conv]
            for qi, qa in enumerate(qa_items):
                for cond in args.conditions:
                    mem, info = get_memory(cond, qa["question"], ctx, embedder)
                    ans = H.generate_answer(llm, mem, qa["question"], seed=seed)
                    acc = H.judge_correct(llm, qa["question"], qa["answer"], ans, seed=seed)
                    hall = H.judge_contradiction(llm, facts_all, ans, seed=seed)
                    rows.append({
                        "conv": conv["id"], "seed": seed, "qi": qi,
                        "category": qa["category"], "condition": cond,
                        "accuracy": acc, "hallucination": hall,
                        "f1": round(H.token_f1(ans, qa["answer"]), 4),
                        "em": H.exact_match(ans, qa["answer"]),
                        "latency_ms": round(info["latency_ms"], 3),
                        "n_nodes": info["n_nodes"],
                        "answer": ans[:300],
                    })
        if (ci + 1) % 5 == 0:
            print(f"  ... {ci + 1}/{len(conversations)} conversations done")

    _write_rows(rows, os.path.join(args.out, "per_question.csv"))
    summary = _aggregate(rows, args.conditions)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    md = _summary_markdown(summary, args.conditions)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    print("\n" + md)
    print(f"\nWrote: {args.out}/per_question.csv, summary.json, summary.md")


def _write_rows(rows: List[dict], path: str):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _mean(xs):
    return round(100 * statistics.mean(xs), 2) if xs else float("nan")


def _ci95(xs):
    if len(xs) < 2:
        return 0.0
    sd = statistics.pstdev(xs)
    return round(100 * 1.96 * sd / (len(xs) ** 0.5), 2)


def _aggregate(rows: List[dict], conditions: List[str]) -> dict:
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    cats = sorted({r["category"] for r in rows})
    out = {"conditions": {}, "categories": cats, "n_rows": len(rows)}
    for cond in conditions:
        rs = by_cond.get(cond, [])
        if not rs:
            continue
        entry = {
            "accuracy": _mean([r["accuracy"] for r in rs]),
            "accuracy_ci95": _ci95([r["accuracy"] for r in rs]),
            "hallucination": _mean([r["hallucination"] for r in rs]),
            "f1": round(statistics.mean([r["f1"] for r in rs]), 4),
            "latency_ms": round(statistics.mean([r["latency_ms"] for r in rs]), 2),
            "per_category": {},
        }
        for cat in cats:
            cr = [r["accuracy"] for r in rs if r["category"] == cat]
            entry["per_category"][cat] = _mean(cr)
        out["conditions"][cond] = entry
    return out


def _summary_markdown(summary: dict, conditions: List[str]) -> str:
    cats = summary["categories"]
    lines = ["# HyGRAM results summary", "",
             f"Total scored (condition x question x seed) rows: {summary['n_rows']}",
             "", "## Main table (maps to paper Table 4)", "",
             "| Condition | Accuracy (%) | ±95% CI | Hallucination (%) | F1 | Latency (ms) |",
             "|---|---|---|---|---|---|"]
    for cond in conditions:
        e = summary["conditions"].get(cond)
        if not e:
            continue
        lines.append(f"| {cond} | {e['accuracy']} | {e['accuracy_ci95']} | "
                     f"{e['hallucination']} | {e['f1']} | {e['latency_ms']} |")
    lines += ["", "## Per-category accuracy (%) (maps to Table 4 sub-columns)", "",
              "| Condition | " + " | ".join(cats) + " |",
              "|---|" + "|".join(["---"] * len(cats)) + "|"]
    for cond in conditions:
        e = summary["conditions"].get(cond)
        if not e:
            continue
        cells = " | ".join(str(e["per_category"].get(c, "—")) for c in cats)
        lines.append(f"| {cond} | {cells} |")
    lines += ["", "_Paste these numbers into the paper. Do not edit by hand "
              "beyond rounding; report ±95% CI over seeds._"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="HyGRAM experiment runner")
    ap.add_argument("--dataset", choices=["locomo", "dmr"], default="locomo")
    ap.add_argument("--data", required=True, help="path to dataset JSON")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--embedder", choices=["st", "hash"], default="st")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--mock", action="store_true", help="use MockLLM (no server)")
    ap.add_argument("--smoke", action="store_true", help="tiny slice for debugging")
    ap.add_argument("--smoke-convos", type=int, default=2)
    ap.add_argument("--smoke-qa", type=int, default=10)
    ap.add_argument("--max-convos", type=int, default=0,
                    help="cap number of conversations (0 = all). Use to fit free Colab.")
    ap.add_argument("--max-qa-per-conv", type=int, default=0,
                    help="cap QA pairs per conversation (0 = all). Use to fit free Colab.")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
