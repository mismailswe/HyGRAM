"""
Offline self-test of the HyGRAM pipeline logic.

Runs with NO GPU, NO Ollama server, NO datasets: a MockLLM extracts triples via
simple keyword rules and a HashEmbedder provides deterministic embeddings.

It verifies, end to end:
  * graph construction from multi-session transcripts,
  * temporal consolidation (an old functional fact is invalidated by a newer one),
  * hybrid retrieval returns the CURRENTLY-VALID fact,
  * the no-temporal ablation still surfaces the superseded fact,
  * baselines run without error,
  * F1/EM helpers behave.

Exit code 0 = all assertions passed.
"""
import re
import sys

import hygram as H
import hg_data as D


# --- a tiny rule-based "extractor" standing in for the LLM ------------------
def rule_triples(prompt: str):
    text = prompt.lower()
    triples = []
    if "tensorflow" in text and ("use" in text or "using" in text or "started" in text):
        triples.append({"subject": "User", "relation": "currently_uses",
                        "object": "TensorFlow"})
    if "switched to pytorch" in text or "moved to pytorch" in text or "now use pytorch" in text:
        triples.append({"subject": "User", "relation": "currently_uses",
                        "object": "PyTorch"})
    if "langchain" in text:
        triples.append({"subject": "User", "relation": "current_project",
                        "object": "RAG system in LangChain"})
    if "neo4j" in text:
        triples.append({"subject": "RAG system in LangChain", "relation": "stores_data_in",
                        "object": "Neo4j"})
    return triples


def make_conversation():
    return {
        "id": "synthetic_1",
        "sessions": [
            {"idx": 1, "turns": [
                {"speaker": "User", "text": "I started using TensorFlow for my models."},
                {"speaker": "Assistant", "text": "Nice, TensorFlow is solid."},
            ]},
            {"idx": 2, "turns": [
                {"speaker": "User", "text": "I'm building a RAG system in LangChain."},
                {"speaker": "Assistant", "text": "Great, what store?"},
                {"speaker": "User", "text": "It stores data in Neo4j."},
            ]},
            {"idx": 3, "turns": [
                {"speaker": "User", "text": "Update: I switched to PyTorch this week."},
                {"speaker": "Assistant", "text": "Got it, PyTorch now."},
            ]},
        ],
        "qa": [
            {"question": "Which deep learning framework does the user currently use?",
             "answer": "PyTorch", "category": "temporal", "evidence": []},
            {"question": "What database does the user's LangChain project store data in?",
             "answer": "Neo4j", "category": "multi_hop", "evidence": []},
        ],
    }


def main():
    llm = H.MockLLM(triples_fn=rule_triples)
    embedder = H.HashEmbedder()
    conv = make_conversation()

    kg, kg_raw, node_index, chunk_index, sessions_text, now = \
        __import__("run_experiment").build_memory(conv, llm, embedder, seed=0)

    checks = []

    # 1. graph built
    checks.append(("graph has nodes", kg.g.number_of_nodes() > 0))

    # 2. consolidation invalidated the TensorFlow edge
    tf_edges = [d for u, v, d in kg.g.edges(data=True)
                if v == H.normalize_entity("TensorFlow")]
    pt_edges = [d for u, v, d in kg.g.edges(data=True)
                if v == H.normalize_entity("PyTorch")]
    checks.append(("TensorFlow edge invalidated",
                   bool(tf_edges) and all(d["t_end"] is not None for d in tf_edges)))
    checks.append(("PyTorch edge still valid",
                   bool(pt_edges) and any(d["t_end"] is None for d in pt_edges)))

    # 3. hybrid retrieval surfaces PyTorch (current) and not as 'no longer current'
    mem, info = H.hygram_retrieve("which framework does the user use now?",
                                  kg, node_index, embedder, now, H.RetrievalConfig())
    checks.append(("hygram memory mentions PyTorch", "pytorch" in mem.lower()))
    checks.append(("hygram latency recorded", info["latency_ms"] >= 0))

    # 4. no-temporal ablation keeps the superseded TensorFlow fact visible
    ni = H.VectorStore(embedder)
    ids = list(kg_raw.g.nodes())
    ni.add(ids, [kg_raw.node_label(n) for n in ids])
    mem_nt, _ = H.hygram_retrieve(
        "framework", kg_raw, ni, embedder, now,
        H.RetrievalConfig(valid_only=False, include_historical=True))
    checks.append(("no-temporal ablation shows superseded TensorFlow",
                   "tensorflow" in mem_nt.lower()))

    # 5. baselines run
    vm, _ = H.vector_only_retrieve("framework", chunk_index)
    fc, _ = H.full_context(sessions_text)
    checks.append(("vector-only returns text", len(vm) > 0))
    checks.append(("full-context returns text", len(fc) > 0))

    # 6. metric helpers
    checks.append(("F1 perfect match == 1.0", H.token_f1("PyTorch", "pytorch") == 1.0))
    checks.append(("EM mismatch == 0.0", H.exact_match("torch", "pytorch") == 0.0))

    print("\nHyGRAM self-test")
    print("=" * 48)
    ok = True
    for name, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        ok = ok and passed
    print("=" * 48)

    print("\nRetrieved memory (hygram):\n" + (mem or "(empty)"))
    print(f"\nConsolidation invalidated {len(tf_edges)} TensorFlow edge(s); "
          f"graph: {kg.g.number_of_nodes()} nodes, {kg.g.number_of_edges()} edges.")

    if not ok:
        sys.exit(1)
    print("\nALL CHECKS PASSED ✓")


if __name__ == "__main__":
    main()
