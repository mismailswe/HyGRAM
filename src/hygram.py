"""
HyGRAM: Hybrid Graph Retrieval-Augmented Memory for multi-session LLM agents.

Zero-cost reference implementation using free / open components:
  - LLM (extraction, generation, judge): an open model served by Ollama
    (e.g. qwen2.5:7b-instruct, llama3.1:8b). Any object exposing
    .generate(prompt, system=None, seed=None) can be substituted.
  - Embeddings: sentence-transformers (all-MiniLM-L6-v2) by default.
  - Vector index: in-process NumPy cosine store (ChromaDB-compatible role).
  - Knowledge graph: NetworkX MultiDiGraph with temporal validity intervals.

The module is dependency-light at import time: heavy deps (requests,
sentence_transformers) are imported lazily so the pure logic can be unit-tested
with mock objects and no GPU. See selftest.py.

Author: (your name).  License: MIT (suggested).
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import networkx as nx

# ---------------------------------------------------------------------------
# 1. LLM backends
# ---------------------------------------------------------------------------


class OllamaLLM:
    """Thin client for a local Ollama server (free, runs on Colab GPU)."""

    def __init__(self, model: str = "qwen2.5:7b-instruct",
                 host: str = "http://localhost:11434",
                 temperature: float = 0.0, max_tokens: int = 512,
                 timeout: int = 600):  # generous: first 7B call must load the model
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(self, prompt: str, system: Optional[str] = None,
                 seed: Optional[int] = None) -> str:
        import requests  # lazy
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        options = {"temperature": self.temperature, "num_predict": self.max_tokens}
        if seed is not None:
            options["seed"] = int(seed)
        payload = {"model": self.model, "messages": messages,
                   "stream": False, "options": options, "keep_alive": "30m"}
        for attempt in range(3):
            try:
                r = requests.post(f"{self.host}/api/chat", json=payload,
                                  timeout=self.timeout)
                r.raise_for_status()
                return r.json()["message"]["content"]
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        return ""


class MockLLM:
    """Deterministic stand-in for tests. Returns canned, rule-based output."""

    def __init__(self, triples_fn: Optional[Callable[[str], List[dict]]] = None):
        self.triples_fn = triples_fn

    def generate(self, prompt: str, system: Optional[str] = None,
                 seed: Optional[int] = None) -> str:
        p = prompt.lower()
        if "extract" in (system or "").lower() or "triples" in p:
            tr = self.triples_fn(prompt) if self.triples_fn else []
            return json.dumps(tr)
        if "judge" in (system or "").lower():
            # naive: correct if any gold token appears in the answer
            return "YES" if "pytorch" in p or "yes" in p else "NO"
        return "I do not have enough information."


# ---------------------------------------------------------------------------
# 2. Embeddings + vector index
# ---------------------------------------------------------------------------


class STEmbedder:
    """sentence-transformers embedder (free, CPU/GPU)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.model.encode(list(texts), normalize_embeddings=True,
                                 show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class HashEmbedder:
    """Deterministic bag-of-tokens hashing embedder for offline tests."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, hash(tok) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class VectorStore:
    """In-process cosine-similarity store. Plays the ChromaDB role.

    Swap with chromadb by re-implementing add()/query() with the same signature.
    """

    def __init__(self, embedder):
        self.embedder = embedder
        self.ids: List[str] = []
        self.texts: List[str] = []
        self.meta: List[dict] = []
        self._mat: Optional[np.ndarray] = None

    def add(self, ids: Sequence[str], texts: Sequence[str],
            metas: Optional[Sequence[dict]] = None) -> None:
        metas = metas or [{} for _ in ids]
        vecs = self.embedder.encode(list(texts))
        self.ids.extend(ids)
        self.texts.extend(texts)
        self.meta.extend(metas)
        self._mat = vecs if self._mat is None else np.vstack([self._mat, vecs])

    def query(self, text: str, k: int = 5) -> List[Tuple[str, float, dict, str]]:
        if self._mat is None or len(self.ids) == 0:
            return []
        q = self.embedder.encode([text])[0]
        sims = self._mat @ q
        order = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i]), self.meta[i], self.texts[i])
                for i in order]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# 3. Memory extraction
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM = (
    "You are a precise information-extraction engine. From a conversation "
    "transcript you extract factual subject-relation-object triples about the "
    "speakers and the world. Extract durable facts (preferences, attributes, "
    "events, relationships), NOT small talk. Reuse relation names from the "
    "provided vocabulary when they fit; otherwise create a concise snake_case "
    "relation. Use canonical, normalized entity names. Return ONLY a JSON list "
    "of objects with keys: subject, relation, object. No prose."
)

EXTRACTION_USER_TEMPLATE = (
    "Known relation vocabulary (reuse when appropriate): {vocab}\n\n"
    "Conversation transcript (session at time {ts}):\n{transcript}\n\n"
    "Return the JSON list of triples now."
)


def _parse_json_list(text: str) -> List[dict]:
    """Robustly pull the first JSON array out of an LLM response."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start, depth, buf = None, 0, None
    for i, ch in enumerate(text):
        if ch == "[":
            if start is None:
                start = i
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0 and start is not None:
                buf = text[start:i + 1]
                break
    if buf is None:
        return []
    try:
        data = json.loads(buf)
    except json.JSONDecodeError:
        return []
    out = []
    for d in data:
        if isinstance(d, dict) and {"subject", "relation", "object"} <= set(d):
            out.append({"subject": str(d["subject"]).strip(),
                        "relation": str(d["relation"]).strip(),
                        "object": str(d["object"]).strip()})
    return out


def extract_triples(llm, transcript: str, ts: int,
                    vocab: Sequence[str], seed: Optional[int] = None) -> List[dict]:
    user = EXTRACTION_USER_TEMPLATE.format(
        vocab=", ".join(sorted(vocab)) if vocab else "(none yet)",
        ts=ts, transcript=transcript)
    raw = llm.generate(user, system=EXTRACTION_SYSTEM, seed=seed)
    return _parse_json_list(raw)


# ---------------------------------------------------------------------------
# 4. Temporal knowledge graph
# ---------------------------------------------------------------------------


def normalize_entity(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().lower())
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return s


# Relations that can hold at most one CURRENT value per subject. A new value
# supersedes (invalidates) the previous one during consolidation.
DEFAULT_FUNCTIONAL = {
    "currently_uses", "lives_in", "works_at", "current_role",
    "current_project", "prefers", "owns_pet", "marital_status",
}


@dataclass
class TemporalKG:
    functional_relations: set = field(default_factory=lambda: set(DEFAULT_FUNCTIONAL))
    g: nx.MultiDiGraph = field(default_factory=nx.MultiDiGraph)
    relation_vocab: set = field(default_factory=set)

    # ---- construction -----------------------------------------------------
    def _ensure_node(self, name: str) -> str:
        nid = normalize_entity(name)
        if nid not in self.g:
            self.g.add_node(nid, label=name, mentions=1)
        else:
            self.g.nodes[nid]["mentions"] += 1
        return nid

    def add_triple(self, subject: str, relation: str, obj: str, t_obs: int) -> None:
        s = self._ensure_node(subject)
        o = self._ensure_node(obj)
        rel = relation.strip().lower().replace(" ", "_")
        self.relation_vocab.add(rel)
        self.g.add_edge(s, o, key=f"{rel}:{t_obs}:{o}", relation=rel,
                        t_obs=t_obs, t_start=t_obs, t_end=None)

    def add_triples(self, triples: List[dict], t_obs: int) -> None:
        for t in triples:
            self.add_triple(t["subject"], t["relation"], t["object"], t_obs)

    # ---- temporal consolidation ------------------------------------------
    def consolidate(self) -> int:
        """Invalidate superseded functional edges. Returns #edges invalidated."""
        invalidated = 0
        # group valid functional edges by (subject, relation)
        groups: Dict[Tuple[str, str], List[tuple]] = {}
        for u, v, k, d in self.g.edges(keys=True, data=True):
            if d["relation"] in self.functional_relations and d["t_end"] is None:
                groups.setdefault((u, d["relation"]), []).append((u, v, k, d))
        for (_, _), edges in groups.items():
            if len(edges) < 2:
                continue
            edges.sort(key=lambda e: e[3]["t_obs"])
            latest = edges[-1]
            for u, v, k, d in edges[:-1]:
                if v != latest[1]:  # different object -> superseded
                    self.g.edges[u, v, k]["t_end"] = latest[3]["t_obs"]
                    invalidated += 1
        return invalidated

    # ---- retrieval helpers ------------------------------------------------
    def expand(self, seeds: Sequence[str], hops: int = 2,
               valid_only: bool = True) -> Dict[str, int]:
        """BFS from seed node-ids; return {node_id: min_hop_distance}."""
        seeds = [normalize_entity(s) for s in seeds if normalize_entity(s) in self.g]
        dist: Dict[str, int] = {s: 0 for s in seeds}
        frontier = list(seeds)
        for h in range(1, hops + 1):
            nxt = []
            for node in frontier:
                neigh = set(self.g.successors(node)) | set(self.g.predecessors(node))
                for m in neigh:
                    if valid_only and not self._has_valid_edge(node, m):
                        continue
                    if m not in dist:
                        dist[m] = h
                        nxt.append(m)
            frontier = nxt
        return dist

    def _has_valid_edge(self, a: str, b: str) -> bool:
        for _, _, d in list(self.g.edges(a, data=True)) + list(self.g.edges(b, data=True)):
            if d["t_end"] is None:
                return True
        return False

    def edges_among(self, node_ids: set, valid_only: bool = True) -> List[tuple]:
        out = []
        for u, v, k, d in self.g.edges(keys=True, data=True):
            if u in node_ids and v in node_ids:
                if valid_only and d["t_end"] is not None:
                    continue
                out.append((u, v, d))
        return out

    def linearize(self, node_ids: set, include_historical: bool = False) -> str:
        lines = []
        for u, v, k, d in self.g.edges(keys=True, data=True):
            if u not in node_ids or v not in node_ids:
                continue
            su = self.g.nodes[u].get("label", u)
            ov = self.g.nodes[v].get("label", v)
            rel = d["relation"].replace("_", " ")
            if d["t_end"] is None:
                lines.append(f"- (t={d['t_obs']}) {su} {rel} {ov}.")
            elif include_historical:
                lines.append(f"- (t={d['t_obs']}, no longer current as of "
                             f"t={d['t_end']}) {su} {rel} {ov}.")
        return "\n".join(lines)

    def node_label(self, nid: str) -> str:
        return self.g.nodes[nid].get("label", nid)


# ---------------------------------------------------------------------------
# 5. Retrieval policies (baselines + HyGRAM)
# ---------------------------------------------------------------------------


@dataclass
class RetrievalConfig:
    alpha: float = 0.55   # semantic weight
    beta: float = 0.30    # graph-proximity weight
    gamma: float = 0.15   # temporal-recency weight
    hops: int = 2
    k_seed: int = 6
    max_nodes: int = 25
    lam: float = 0.05     # recency decay per time unit
    valid_only: bool = True
    include_historical: bool = False


def _recency(t_obs: int, now: int, lam: float) -> float:
    return math.exp(-lam * max(0, now - t_obs))


def hygram_retrieve(query: str, kg: TemporalKG, node_index: VectorStore,
                    embedder, now: int, cfg: RetrievalConfig) -> Tuple[str, dict]:
    """Hybrid: dense seeding -> bounded traversal -> (alpha,beta,gamma) scoring."""
    t0 = time.perf_counter()
    seeds_hits = node_index.query(query, k=cfg.k_seed)
    seeds = [h[0] for h in seeds_hits]
    if not seeds:
        return "", {"latency_ms": (time.perf_counter() - t0) * 1000, "n_nodes": 0}
    dist = kg.expand(seeds, hops=cfg.hops, valid_only=cfg.valid_only)
    q_emb = embedder.encode([query])[0]
    scored = []
    for nid, d in dist.items():
        # latest observation time on any incident valid edge for recency
        t_latest = 0
        for _, _, ed in kg.g.edges(nid, data=True):
            if ed["t_end"] is None:
                t_latest = max(t_latest, ed["t_obs"])
        n_emb = embedder.encode([kg.node_label(nid)])[0]
        sim = cosine(q_emb, n_emb)
        prox = 1.0 / (1.0 + d)
        rec = _recency(t_latest, now, cfg.lam)
        score = cfg.alpha * sim + cfg.beta * prox + cfg.gamma * rec
        scored.append((score, nid))
    scored.sort(reverse=True)
    keep = {nid for _, nid in scored[:cfg.max_nodes]} | set(
        normalize_entity(s) for s in seeds if normalize_entity(s) in kg.g)
    mem = kg.linearize(keep, include_historical=cfg.include_historical)
    return mem, {"latency_ms": (time.perf_counter() - t0) * 1000,
                 "n_nodes": len(keep)}


def vector_only_retrieve(query: str, chunk_index: VectorStore,
                         k: int = 8) -> Tuple[str, dict]:
    t0 = time.perf_counter()
    hits = chunk_index.query(query, k=k)
    mem = "\n".join(f"- {h[3]}" for h in hits)
    return mem, {"latency_ms": (time.perf_counter() - t0) * 1000, "n_nodes": len(hits)}


def graph_only_retrieve(query: str, kg: TemporalKG, node_index: VectorStore,
                        embedder, now: int, cfg: RetrievalConfig) -> Tuple[str, dict]:
    g_cfg = RetrievalConfig(alpha=0.0, beta=0.65, gamma=0.35, hops=cfg.hops,
                            k_seed=cfg.k_seed, max_nodes=cfg.max_nodes,
                            lam=cfg.lam, valid_only=cfg.valid_only,
                            include_historical=cfg.include_historical)
    return hygram_retrieve(query, kg, node_index, embedder, now, g_cfg)


def full_context(sessions_text: List[str], budget_chars: int = 12000) -> Tuple[str, dict]:
    t0 = time.perf_counter()
    joined = "\n\n".join(sessions_text)
    return joined[:budget_chars], {"latency_ms": (time.perf_counter() - t0) * 1000,
                                   "n_nodes": len(sessions_text)}


# ---------------------------------------------------------------------------
# 6. Answer generation + judging
# ---------------------------------------------------------------------------

ANSWER_SYSTEM = (
    "You are a helpful assistant with access to memory about the user from "
    "previous conversations. Answer the question using ONLY the memory provided. "
    "If the memory does not contain the answer, say you do not know. Be concise."
)
ANSWER_TEMPLATE = "Memory:\n{memory}\n\nQuestion: {question}\nAnswer:"


def generate_answer(llm, memory: str, question: str,
                    seed: Optional[int] = None) -> str:
    mem = memory if memory.strip() else "(no memory available)"
    prompt = ANSWER_TEMPLATE.format(memory=mem, question=question)
    return llm.generate(prompt, system=ANSWER_SYSTEM, seed=seed).strip()


JUDGE_SYSTEM = (
    "You are a strict grader. You are given a question, the gold reference "
    "answer, and a candidate answer. Reply with exactly 'YES' if the candidate "
    "conveys the same factual answer as the gold reference (paraphrases are "
    "fine), otherwise reply 'NO'. Reply with only YES or NO."
)
JUDGE_TEMPLATE = ("Question: {q}\nGold answer: {gold}\nCandidate answer: {cand}\n"
                  "Is the candidate correct? Answer YES or NO.")


def judge_correct(llm, question: str, gold: str, candidate: str,
                  seed: Optional[int] = None) -> int:
    out = llm.generate(JUDGE_TEMPLATE.format(q=question, gold=gold, cand=candidate),
                       system=JUDGE_SYSTEM, seed=seed)
    return 1 if out.strip().upper().startswith("Y") else 0


CONTRADICT_SYSTEM = (
    "You check for contradictions. Given a set of known true facts and a "
    "candidate answer, reply 'YES' if the candidate asserts something that "
    "contradicts the known facts, otherwise 'NO'. Only YES or NO."
)
CONTRADICT_TEMPLATE = "Known facts:\n{facts}\n\nCandidate answer: {cand}\nContradiction?"


def judge_contradiction(llm, facts: str, candidate: str,
                        seed: Optional[int] = None) -> int:
    if not facts.strip():
        return 0
    out = llm.generate(CONTRADICT_TEMPLATE.format(facts=facts, cand=candidate),
                       system=CONTRADICT_SYSTEM, seed=seed)
    return 1 if out.strip().upper().startswith("Y") else 0


# ---------------------------------------------------------------------------
# 7. Token-level F1 / EM (cheap, reference-based secondary metric)
# ---------------------------------------------------------------------------


def _norm_tokens(s: str) -> List[str]:
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return [t for t in s.split() if t]


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm_tokens(pred), _norm_tokens(gold)
    if not p or not g:
        return float(p == g)
    common = {}
    for t in p:
        common[t] = min(p.count(t), g.count(t))
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred: str, gold: str) -> float:
    return float(" ".join(_norm_tokens(pred)) == " ".join(_norm_tokens(gold)))
