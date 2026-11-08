"""The three-phase orchestrator.

Phase 1  the model rates its confidence against retrieved context
Phase 2  if the rating is not "high", the model names what it needs and the pipeline
         retrieves those targets from the corpus (the gap -> retrieval loop)
Phase 3  the model answers over the combined context, with limitations

The retriever and the prompt set are both injected, so the same pipeline runs over any
corpus and under any domain lens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .confidence import gate, lexical_overlap, parse_confidence
from .domains import build_prompts

LLMCall = Callable[[str, str], str]


@dataclass
class CGPRun:
    query: str
    domain: str
    confidence: str
    self_reported: str
    overlap: float
    answer: str = ""
    limitations: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    context_requests: list[str] = field(default_factory=list)
    phases: list[dict] = field(default_factory=list)
    context_chars: int = 0
    abstained: bool = False

    def to_dict(self):
        return {
            "query": self.query,
            "domain": self.domain,
            "confidence": self.confidence,
            "self_reported": self.self_reported,
            "abstained": self.abstained,
            "overlap": round(self.overlap, 3),
            "context_chars": self.context_chars,
            "answer": self.answer,
            "limitations": self.limitations,
            "recommendations": self.recommendations,
            "context_requests": self.context_requests,
            "phases": self.phases,
        }


def _bullets(block):
    """Split a block into items. Bullet markers are optional; plain lines count too."""
    items = []
    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue
        stripped = re.sub(r"^(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if stripped:
            items.append(stripped)
    return items


def parse_context_needed(raw):
    match = re.search(r"CONTEXT_NEEDED\s*:\s*(.*)$", raw, re.IGNORECASE | re.DOTALL)
    if not match:
        return []
    return [item for item in _bullets(match.group(1)) if len(item) > 3][:5]


def parse_answer(raw):
    """Split a phase-3 response into answer, limitations, recommendations."""
    answer = limitations = recommendations = ""
    match = re.search(r"ANSWER\s*:\s*(.*?)(?=LIMITATIONS\s*:|RECOMMENDATIONS\s*:|$)",
                      raw, re.IGNORECASE | re.DOTALL)
    if match:
        answer = match.group(1).strip()
    match = re.search(r"LIMITATIONS\s*:\s*(.*?)(?=RECOMMENDATIONS\s*:|$)",
                      raw, re.IGNORECASE | re.DOTALL)
    if match:
        limitations = match.group(1)
    match = re.search(r"RECOMMENDATIONS\s*:\s*(.*)$", raw, re.IGNORECASE | re.DOTALL)
    if match:
        recommendations = match.group(1)
    if not answer:
        answer = raw.strip()
    return answer, _bullets(limitations), _bullets(recommendations)


def orchestrator(query, retriever, llm, domain="research", prompts=None,
                 max_retrievals=2, min_overlap=0.25, verbose=False):
    """Run the three phases. ``llm`` is called as ``llm(system, user) -> str``."""
    prompts = prompts or build_prompts(domain)
    run = CGPRun(query=query, domain=domain, confidence="low", self_reported="low", overlap=0.0)

    initial_context = retriever.retrieve(query)
    run.context_chars = len(initial_context)

    # Phase 1 -- confidence, cross-checked against an external signal.
    raw_1 = llm(prompts["phase1"],
                f"## CONTEXT\n{initial_context or '(no context retrieved)'}\n\n"
                f"## QUESTION\n{query}\n\nEvaluate your confidence in answering this question.")
    self_reported = parse_confidence(raw_1)
    overlap = lexical_overlap(query, initial_context)
    run.self_reported = self_reported
    run.overlap = overlap
    run.confidence = gate(self_reported, overlap, min_overlap=min_overlap)
    run.phases.append({"phase": 1, "self_reported": self_reported,
                       "gated": run.confidence, "overlap": round(overlap, 3),
                       "raw": raw_1})
    if verbose:
        print(f"phase1: self={self_reported} overlap={overlap:.2f} gated={run.confidence}")

    full_context = initial_context
    if run.confidence != "high":
        # Phase 2 -- the model names what it needs; the pipeline fetches it.
        raw_2 = llm(prompts["phase2"],
                    f"## QUESTION\n{query}\n\n"
                    f"## PREVIOUS ASSESSMENT\n{raw_1}\n\nName what you need to look up.")
        requests = parse_context_needed(raw_2)
        run.context_requests = requests
        run.phases.append({"phase": 2, "requests": requests, "raw": raw_2})
        if verbose:
            print(f"phase2: {len(requests)} retrieval targets")

        extra = []
        for request in requests[:max_retrievals]:
            chunk = retriever.retrieve(request)
            if chunk:
                extra.append(chunk)
                run.phases.append({"phase": 2, "retrieval": request,
                                   "chars": len(chunk)})
        if extra:
            full_context = initial_context + "\n\n## ADDITIONAL CONTEXT\n" + "\n\n".join(extra)
            run.context_chars = len(full_context)

    # Re-gate on everything retrieval actually produced. Phase 1 rated a context
    # that may have been empty; scoring the initial context only would make the
    # gap -> retrieval loop decorative, because the decision could never change.
    final_overlap = lexical_overlap(query, full_context)
    run.overlap = final_overlap
    run.confidence = gate(self_reported, final_overlap, min_overlap=min_overlap)
    run.phases.append({"phase": "gate", "self_reported": self_reported,
                       "initial_overlap": round(overlap, 3),
                       "final_overlap": round(final_overlap, 3),
                       "gated": run.confidence})
    if verbose:
        print(f"gate: self={self_reported} initial={overlap:.2f} "
              f"final={final_overlap:.2f} gated={run.confidence}")

    # Phase 3 -- answer over everything retrieved, unless the gate said "low".
    # At that level no generation call is made: the run is marked abstained and the
    # report is assembled from the assessment and the retrieval targets. A low
    # confidence answer would be exactly the confabulation this pipeline exists to
    # prevent, so it is never requested.
    if run.confidence == "low":
        run.abstained = True
        run.answer = (
            f"Abstained: the retrieved context does not support an answer "
            f"(confidence={run.confidence}, corpus overlap={run.overlap:.2f}). "
            f"No answer was generated."
        )
        run.limitations = [item for item in _bullets(run.phases[0]["raw"])
                           if not item.lower().startswith(("confidence", "reasons"))]
        run.recommendations = list(run.context_requests)
        return run

    raw_3 = llm(prompts["phase3"],
                f"## CONTEXT\n{full_context or '(no context retrieved)'}\n\n"
                f"## CONFIDENCE ASSESSMENT\n{raw_1}\n\n"
                f"## ADDITIONAL MATERIAL REQUESTED\n"
                f"{chr(10).join(run.context_requests) or '(none)'}\n\n"
                f"## QUESTION\n{query}\n\nAnswer the question.")
    answer, limitations, recommendations = parse_answer(raw_3)
    run.answer = answer
    run.limitations = limitations
    run.recommendations = recommendations
    run.phases.append({"phase": 3, "raw": raw_3})
    return run


def evaluate(task, retriever, llm, domain="research", **kwargs):
    """Convenience wrapper returning a plain dict."""
    return orchestrator(task, retriever, llm, domain=domain, **kwargs).to_dict()
