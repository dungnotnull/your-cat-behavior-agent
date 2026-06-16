"""
LLM-powered interpretation engine for feline behavioral classifications.
Retrieves relevant research papers from SECOND-KNOWLEDGE-BRAIN.md and uses
Claude API to produce natural-language owner guidance.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

BRAIN_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "SECOND-KNOWLEDGE-BRAIN.md")

INTERPRETATION_PROMPT = """You are a feline ethology expert trained in cat behavior science, bioacoustics, and companion animal welfare. Given a behavioral classification result and relevant research context, provide evidence-grounded interpretation and practical owner guidance in plain language suitable for cat owners.

Safety rules:
- If urgency_level is "high", explicitly recommend veterinary consultation
- Never diagnose specific medical conditions
- Never suggest specific medication or dosages
- Frame advice as supportive guidance, not medical diagnosis

Classification: {label} (confidence: {confidence:.0%})
Secondary: {secondary_label} (confidence: {secondary_confidence:.0%})
Audio features: F0={f0_mean:.0f}Hz, purr_detected={purr_detected}, duration={duration:.1f}s
Cat profile: {cat_profile}
Research context: {context}

Output JSON only (no markdown fences):
{{
  "narrative": "<2-3 sentence plain-language explanation of what your cat is likely communicating>",
  "breed_context": "<breed-specific behavioral context if breed is known, else 'General domestic cat'>",
  "guidance_steps": ["<specific action step 1>", "<specific action step 2>", "<specific action step 3>"],
  "urgency_level": "low|medium|high",
  "confidence_explanation": "<what acoustic features drove this classification and why>"
}}"""

FALLBACK_INTERPRETATIONS: Dict[str, Dict] = {
    "hunger_food_request": {
        "narrative": "Your cat is likely requesting food. The persistent, mid-toned meow pattern is characteristic of a food solicitation call. Cats often develop specific meow patterns to communicate hunger to their owners.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "Check if it is near your cat's regular feeding time",
            "Ensure fresh water is available alongside food",
            "Consider a consistent feeding schedule to reduce food-related vocalizations",
        ],
        "urgency_level": "low",
        "confidence_explanation": "Mid-range F0 (300-700 Hz), repetitive pattern, and absence of purr signal suggest food solicitation vocalization.",
    },
    "affection_greeting": {
        "narrative": "Your cat is greeting you with an affectionate trill or chirrup. This high-pitched, brief sound is a positive social signal indicating your cat is happy to see you and seeking connection.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "Respond with a gentle greeting to reinforce the positive interaction",
            "Allow your cat to approach and initiate physical contact on their terms",
            "Consider brief play or petting sessions to strengthen your bond",
        ],
        "urgency_level": "low",
        "confidence_explanation": "High F0 (>600 Hz), short duration, possible purr signal indicate affectionate trill vocalization.",
    },
    "distress_fear": {
        "narrative": "Your cat appears to be experiencing distress or fear. The elevated pitch and energy of the vocalization suggests your cat is in an uncomfortable or frightening situation and is seeking reassurance.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "Remove or reduce the perceived threat or stressor if possible",
            "Provide a safe hiding space (covered box, under bed) for your cat to retreat",
            "Avoid forcing interaction — let your cat approach when ready",
        ],
        "urgency_level": "medium",
        "confidence_explanation": "Mid-high F0 with high spectral energy and high RMS variance suggest distress/fear vocalization.",
    },
    "territorial_warning": {
        "narrative": "Your cat is issuing a territorial warning. The low-pitched, sustained growl or yowl indicates your cat perceives a threat to their territory — possibly another cat, unfamiliar person, or outdoor animal.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "Identify and address the perceived threat (block window view if triggered by outdoor cats)",
            "In multi-cat households, ensure separate resources (food bowls, litter boxes, sleeping spots)",
            "Consider Feliway diffuser to reduce territorial stress",
        ],
        "urgency_level": "high",
        "confidence_explanation": "Very low F0 (<300 Hz) and sustained duration indicate territorial growl or yowl.",
    },
    "mating_call": {
        "narrative": "Your cat is producing a mating call. This sustained, repetitive wailing yowl in unspayed/unneutered cats signals sexual readiness. In spayed/neutered cats, this pattern may indicate discomfort.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "If your cat is unspayed/unneutered, consult your vet about spaying/neutering to reduce stress and health risks",
            "For already spayed/neutered cats, consult a vet as unusual yowling may indicate pain or cognitive issues",
            "Ensure your cat cannot escape outdoors during this phase",
        ],
        "urgency_level": "medium",
        "confidence_explanation": "Long duration (>2s), cyclical F0 modulation, and low-mid F0 suggest mating vocalization.",
    },
    "pain": {
        "narrative": "Your cat may be in pain. The unusual vocalization pattern — a sharp, high-pitched cry or abnormal sound — is a signal that warrants immediate attention from you and potentially your veterinarian.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "Observe your cat carefully for other signs of discomfort: limping, hiding, changes in posture",
            "Gently check for any visible injuries, but do not force examination if your cat resists",
            "Contact your veterinarian promptly — pain vocalizations require professional assessment",
        ],
        "urgency_level": "high",
        "confidence_explanation": "High spectral centroid (>4000 Hz), short burst, elevated RMS — pattern consistent with pain vocalization.",
    },
    "play_solicitation": {
        "narrative": "Your cat is in a playful mood and is inviting you to play! The chirping or chattering pattern, often directed at moving objects or people, signals your cat is ready for interactive play.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "Engage with an interactive toy (wand, feather, laser pointer) for 10-15 minutes",
            "This is an excellent time for enrichment activities — puzzle feeders or new toys",
            "Rotate toys regularly to maintain novelty and interest",
        ],
        "urgency_level": "low",
        "confidence_explanation": "High F0, very short duration, high spectral centroid suggest play vocalization (chirp/chatter).",
    },
    "curiosity_exploration": {
        "narrative": "Your cat is in a curious, exploratory state. The trill or chirrup with rising pitch indicates your cat has noticed something interesting and is in a positive, inquisitive mood.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "Allow your cat to safely investigate what caught their attention",
            "Provide environmental enrichment: window perches, bird feeders outside windows",
            "This is a good time to introduce new enrichment items or rearrange furniture slightly",
        ],
        "urgency_level": "low",
        "confidence_explanation": "Rising F0 trajectory, trill-like pattern, moderate duration suggest curiosity/exploratory vocalization.",
    },
    "uncertain": {
        "narrative": "The audio features of this vocalization don't clearly match a single behavioral pattern. This could be due to audio quality, an unusual vocalization, or a combination of behavioral states.",
        "breed_context": "General domestic cat",
        "guidance_steps": [
            "Try recording again with the microphone closer to your cat in a quieter environment",
            "Observe your cat's body language for additional context: tail position, ear orientation, eye shape",
            "If your cat seems distressed or this is a new, unusual sound, consult your veterinarian",
        ],
        "urgency_level": "low",
        "confidence_explanation": "Classifier confidence below threshold — audio features do not clearly match any behavioral class.",
    },
}


@dataclass
class InterpretationResult:
    behavior_label: str
    confidence: float
    narrative: str
    breed_context: str
    guidance_steps: List[str]
    urgency_level: str
    confidence_explanation: str
    llm_provider: str = "fallback"
    papers_retrieved: int = 0


class InterpretationEngine:
    def __init__(self, brain_path: str = BRAIN_PATH, memory_manager=None):
        self.brain_path = brain_path
        self._papers: Optional[List[Dict]] = None
        self._hf: Optional[object] = None
        self._llm: Optional[object] = None
        self._faiss_index = None
        self._faiss_texts: List[str] = []
        self._memory = memory_manager
        self._use_bart = __import__("os").environ.get("DISABLE_BART", "false").lower() != "true"

    def _get_hf(self):
        if self._hf is None:
            try:
                from tools.hf_model_manager import HFModelManager
                self._hf = HFModelManager.instance()
            except Exception as e:
                logger.debug("HF manager init failed: %s", e)
        return self._hf

    def _get_llm(self):
        if self._llm is None:
            try:
                from tools.llm_client import UnifiedLLMClient
                self._llm = UnifiedLLMClient(self._memory)
            except Exception as e:
                logger.debug("LLM client init failed: %s", e)
        return self._llm

    def _load_papers_from_brain(self) -> List[Dict]:
        if self._papers is not None:
            return self._papers
        papers = []
        try:
            with open(self.brain_path, "r", encoding="utf-8") as f:
                content = f.read()
            in_table = False
            header_passed = False
            for line in content.split("\n"):
                line = line.strip()
                if line.startswith("| Title") and "Authors" in line:
                    in_table = True
                    header_passed = False
                    continue
                if in_table and line.startswith("|---"):
                    header_passed = True
                    continue
                if in_table and header_passed and line.startswith("|") and line.endswith("|"):
                    cols = [c.strip() for c in line.split("|")[1:-1]]
                    if len(cols) >= 7:
                        papers.append({
                            "title": cols[0],
                            "authors": cols[1],
                            "year": cols[2],
                            "venue": cols[3],
                            "doi": cols[4],
                            "key_finding": cols[5],
                            "relevance": cols[6],
                            "text": f"{cols[0]}. {cols[1]} ({cols[2]}). {cols[5]}"
                        })
                elif in_table and not line.startswith("|"):
                    in_table = False
                    header_passed = False
        except Exception as e:
            logger.warning("Brain load error: %s", e)
        self._papers = papers
        return papers

    def _build_faiss_index(self, papers: List[Dict]) -> None:
        try:
            import faiss
            hf = self._get_hf()
            if hf is None:
                return
            texts = [p["text"] for p in papers]
            embeddings = hf.encode_batch(texts)
            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
            normalized = embeddings / norms
            index.add(normalized.astype(np.float32))
            self._faiss_index = index
            self._faiss_texts = texts
        except Exception as e:
            logger.warning("FAISS build error: %s", e)

    def _retrieve_relevant_context(self, label: str, confidence: float) -> str:
        papers = self._load_papers_from_brain()
        if not papers:
            return f"No research papers available for {label} behavior."

        query = f"cat {label} vocalization behavior {label.replace('_', ' ')} acoustic"
        try:
            hf = self._get_hf()
            if hf is None:
                raise ValueError("HF unavailable")

            if self._faiss_index is None:
                self._build_faiss_index(papers)

            if self._faiss_index is not None:
                import faiss
                q_emb = hf.encode_batch([query])
                q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-10)
                D, I = self._faiss_index.search(q_norm.astype(np.float32), k=min(3, len(papers)))
                top_papers = [papers[i] for i in I[0] if i < len(papers)]
            else:
                top_papers = papers[:3]
            self._last_retrieved_count = len(top_papers)

            # Summarize top papers
            texts_to_summarize = " ".join([p["key_finding"] for p in top_papers])
            summary = texts_to_summarize[:500]
            if self._use_bart:
                try:
                    summary = hf.summarize(texts_to_summarize, max_length=200)
                except Exception as e:
                    logger.debug("BART summarization skipped: %s", e)

            return f"Research context ({len(top_papers)} papers): {summary}"
        except Exception as e:
            logger.debug("Retrieval error: %s", e)
            # Keyword fallback
            label_words = set(label.lower().split("_"))
            relevant = [
                p for p in papers
                if any(w in p["text"].lower() for w in label_words)
            ][:3]
            self._last_retrieved_count = len(relevant)
            if relevant:
                return " | ".join(p["key_finding"] for p in relevant)
            return f"Cat vocalization behavior: {FALLBACK_INTERPRETATIONS.get(label, {}).get('confidence_explanation', '')}"

    def interpret(
        self,
        classification,
        features,
        cat_profile: Optional[Dict] = None,
    ) -> InterpretationResult:
        label = classification.behavior_label
        confidence = classification.confidence

        # Apply safety gates before LLM call
        urgency = "low"
        if label == "pain" and confidence > 0.60:
            urgency = "high"
        elif label == "territorial_warning" and confidence > 0.65:
            urgency = "high"
        elif label == "distress_fear" and confidence > 0.70:
            urgency = "medium"

        cat_profile_str = json.dumps(cat_profile or {}, ensure_ascii=False)
        context = self._retrieve_relevant_context(label, confidence)
        papers_retrieved = getattr(self, "_last_retrieved_count", 0)

        # Try LLM
        llm = self._get_llm()
        if llm is not None:
            prompt = INTERPRETATION_PROMPT.format(
                label=label,
                confidence=confidence,
                secondary_label=classification.secondary_label,
                secondary_confidence=classification.secondary_confidence,
                f0_mean=features.f0_mean,
                purr_detected=features.purr_detected,
                duration=features.duration,
                cat_profile=cat_profile_str,
                context=context,
            )
            try:
                response = llm.complete(prompt)
                parsed = self._parse_json_response(response["text"])
                # Safety gate override
                if urgency == "high":
                    parsed["urgency_level"] = "high"
                    if not any("vet" in s.lower() for s in parsed.get("guidance_steps", [])):
                        parsed.setdefault("guidance_steps", []).append(
                            "Contact your veterinarian promptly for professional assessment."
                        )
                return InterpretationResult(
                    behavior_label=label,
                    confidence=confidence,
                    narrative=parsed.get("narrative", ""),
                    breed_context=parsed.get("breed_context", "General domestic cat"),
                    guidance_steps=parsed.get("guidance_steps", []),
                    urgency_level=parsed.get("urgency_level", urgency),
                    confidence_explanation=parsed.get("confidence_explanation", ""),
                    llm_provider=response.get("provider", "unknown"),
                    papers_retrieved=papers_retrieved,
                )
            except Exception as e:
                logger.warning("LLM interpretation failed: %s", e)

        # Fallback
        fb = FALLBACK_INTERPRETATIONS.get(label, FALLBACK_INTERPRETATIONS["uncertain"])
        if urgency == "high":
            fb = dict(fb)
            fb["urgency_level"] = "high"
            steps = list(fb.get("guidance_steps", []))
            if not any("vet" in s.lower() for s in steps):
                steps.append("Contact your veterinarian promptly for professional assessment.")
            fb["guidance_steps"] = steps

        return InterpretationResult(
            behavior_label=label,
            confidence=confidence,
            narrative=fb["narrative"],
            breed_context=fb["breed_context"],
            guidance_steps=fb["guidance_steps"],
            urgency_level=fb.get("urgency_level", urgency),
            confidence_explanation=fb["confidence_explanation"],
            llm_provider="fallback",
            papers_retrieved=papers_retrieved,
        )

    def _parse_json_response(self, text: str) -> Dict:
        # Strip markdown fences
        clean = re.sub(r"```(?:json)?\s*", "", text).strip().strip("`")
        # Find JSON object
        match = re.search(r"\{[\s\S]*\}", clean)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception as e:
                logger.debug("JSON parse failed: %s", e)
        return {}

    def format_result(self, result: InterpretationResult) -> str:
        urgency_marker = {"low": "✓", "medium": "⚠", "high": "🚨"}.get(result.urgency_level, "?")
        lines = [
            "┌─────────────────────────────────────────────┐",
            f"│ Cat Behavior: {result.behavior_label:<30}│",
            f"│ Confidence:   {result.confidence:.0%}  {urgency_marker} Urgency: {result.urgency_level:<10}│",
            "├─────────────────────────────────────────────┤",
            f"│ {result.narrative[:44]}│",
            "├─────────────────────────────────────────────┤",
        ]
        for i, step in enumerate(result.guidance_steps[:3], 1):
            lines.append(f"│ {i}. {step[:41]}│")
        lines.append("└─────────────────────────────────────────────┘")
        return "\n".join(lines)
