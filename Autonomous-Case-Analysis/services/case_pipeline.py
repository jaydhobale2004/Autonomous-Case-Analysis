from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

from openai import OpenAI

from services.legal_search import LegalResult, LegalSearchService
from services.rag_store import RAGStore


@dataclass
class PipelineResult:
    case_context: str
    answer_summary: str
    contradictions: List[str]
    prosecution_argument: str
    defense_argument: str
    argument_summary: str        # combined, used for RAG storage
    judgment_summary: str
    recommended_action: str
    confidence_score: int
    follow_up_questions: List[str]
    legal_results: List[LegalResult]


_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
_DEFAULT_MODEL = "meta/llama-3.1-70b-instruct"


class CasePipeline:
    def __init__(
        self,
        api_key: str | None = None,
        rag_store: Optional[RAGStore] = None,
        govinfo_api_key: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        self.client = OpenAI(base_url=_NVIDIA_BASE_URL, api_key=key or "none")
        self.legal_search = LegalSearchService(govinfo_api_key=govinfo_api_key)
        self.rag = rag_store

    # ------------------------------------------------------------------
    # Core LLM helper — injects RAG memory into the system prompt
    # ------------------------------------------------------------------

    def _chat(
        self,
        system: str,
        user: str,
        rag_context: str = "",
        max_tokens: int = 600,
    ) -> str:
        if rag_context:
            system = (
                f"{system}\n\n"
                "=== MEMORY: RELEVANT PAST CASES, LAWS & STRATEGIC INSIGHTS ===\n"
                f"{rag_context}\n"
                "=== END OF MEMORY ===\n"
                "Study the memory above. Apply any matching patterns, precedents, "
                "and strategic insights to make your response sharper and more informed."
            )
        response = self.client.chat.completions.create(
            model=_DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Pipeline orchestrator
    # ------------------------------------------------------------------

    def run(
        self,
        question: str,
        uploaded_context: list[dict],
        jurisdiction: str,
    ) -> PipelineResult:
        case_context = self._build_case_context(uploaded_context)

        # save uploaded documents to memory (jurisdiction-tagged)
        if self.rag:
            for doc in uploaded_context:
                if doc.get("text"):
                    self.rag.save_document(doc["filename"], doc["text"], jurisdiction)

        # live legal search — jurisdiction-filtered
        legal_results = self.legal_search.search(question, jurisdiction=jurisdiction)

        # save laws to memory
        if self.rag:
            for lr in legal_results:
                self.rag.save_legal_result(
                    question, lr.title, lr.snippet, lr.source, jurisdiction
                )

        # retrieve semantically relevant memory for this question + jurisdiction
        rag_context = (
            self.rag.retrieve_context(question, jurisdiction=jurisdiction)
            if self.rag else ""
        )

        # --- agents ---
        answer_summary = self._answer_agent(
            question, case_context, legal_results, jurisdiction, rag_context
        )
        contradictions = self._contradiction_agent(
            case_context, legal_results, jurisdiction, rag_context
        )
        prosecution_argument = self._prosecution_agent(
            question, case_context, legal_results, contradictions, jurisdiction, rag_context
        )
        defense_argument = self._defense_agent(
            question, case_context, legal_results, contradictions,
            prosecution_argument, jurisdiction, rag_context
        )
        judgment_summary, action, confidence = self._judge_agent(
            question, case_context, legal_results, contradictions,
            prosecution_argument, defense_argument, jurisdiction, rag_context
        )
        follow_ups = self._followup_agent(
            question, legal_results, contradictions, jurisdiction, rag_context
        )

        argument_summary = f"PROSECUTION\n{prosecution_argument}\n\nDEFENSE\n{defense_argument}"

        result = PipelineResult(
            case_context=case_context,
            answer_summary=answer_summary,
            contradictions=contradictions,
            prosecution_argument=prosecution_argument,
            defense_argument=defense_argument,
            argument_summary=argument_summary,
            judgment_summary=judgment_summary,
            recommended_action=action,
            confidence_score=confidence,
            follow_up_questions=follow_ups,
            legal_results=legal_results,
        )

        # save completed run + generate evolution insight
        if self.rag:
            self.rag.save_run(question, result, jurisdiction)
            insight = self._evolve_agent(question, result, jurisdiction, rag_context)
            if insight:
                self.rag.save_insight(insight, jurisdiction, confidence)

        return result

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------

    @staticmethod
    def _build_case_context(uploaded_context: list[dict]) -> str:
        if not uploaded_context:
            return "No supporting files uploaded. Analysis is based on the live legal search and the question only."
        excerpts = []
        for item in uploaded_context[:3]:
            text = " ".join(item["text"].split())
            excerpts.append(f"[{item['filename']}]\n{text[:600] if text else 'No readable text extracted.'}")
        return "\n\n".join(excerpts)

    def _answer_agent(
        self,
        question: str,
        case_context: str,
        legal_results: list[LegalResult],
        jurisdiction: str,
        rag_context: str,
    ) -> str:
        laws = "\n".join(f"- {r.title} ({r.source}): {r.snippet}" for r in legal_results[:5])
        return self._chat(
            system=(
                f"You are a senior legal analyst specializing in {jurisdiction} law with 25 years of experience. "
                "Provide a precise, well-structured answer that directly addresses the legal question. "
                "Cite specific statutory sections and case precedents where available. "
                "If memory contains similar past cases, reference their outcomes to support your analysis."
            ),
            user=(
                f"Legal question: {question}\n\n"
                f"Jurisdiction: {jurisdiction}\n\n"
                f"Case facts:\n{case_context}\n\n"
                f"Relevant laws retrieved for {jurisdiction}:\n{laws}\n\n"
                "Provide a clear, well-reasoned answer in 4-6 sentences, citing specific laws."
            ),
            rag_context=rag_context,
            max_tokens=500,
        )

    def _contradiction_agent(
        self,
        case_context: str,
        legal_results: list[LegalResult],
        jurisdiction: str,
        rag_context: str,
    ) -> List[str]:
        laws = "\n".join(f"- {r.title}: {r.snippet}" for r in legal_results[:5])
        raw = self._chat(
            system=(
                f"You are a sharp legal cross-examiner operating in {jurisdiction} courts. "
                "Your job is to identify every contradiction, factual gap, or legal inconsistency "
                "between the case facts and the applicable laws. Be thorough and unsparing. "
                "If memory shows recurring contradictions in similar cases, flag them too. "
                "Each contradiction must be a specific, actionable finding starting with '- '. "
                "Return exactly NONE if there are genuinely no contradictions."
            ),
            user=(
                f"Case facts:\n{case_context}\n\n"
                f"Applicable {jurisdiction} laws:\n{laws}\n\n"
                "List every contradiction and factual gap. Each on its own line starting with '- '."
            ),
            rag_context=rag_context,
            max_tokens=400,
        )
        if raw.strip().upper() == "NONE" or not raw.strip():
            return []
        return [
            line.lstrip("- ").strip()
            for line in raw.splitlines()
            if line.strip().startswith("-")
        ]

    def _prosecution_agent(
        self,
        question: str,
        case_context: str,
        legal_results: list[LegalResult],
        contradictions: list[str],
        jurisdiction: str,
        rag_context: str,
    ) -> str:
        laws = "\n".join(f"- {r.title}: {r.snippet}" for r in legal_results[:5])
        gaps = "\n".join(f"- {c}" for c in contradictions) if contradictions else "None."
        return self._chat(
            system=(
                f"You are a seasoned prosecutor with 20+ years in {jurisdiction} courts. "
                "Build the most compelling, airtight prosecution argument possible. "
                "Structure your argument as follows:\n"
                "1. Opening charge — state the core legal violation clearly\n"
                "2. Evidence analysis — connect each fact to a specific law\n"
                "3. Statutory violations — cite exact provisions breached\n"
                "4. Exploit the defense's weak points — use the contradictions\n"
                "5. Closing — demand a specific outcome\n\n"
                "Be aggressive, specific, and legally precise. "
                "If memory contains similar cases where prosecution succeeded, apply those strategies."
            ),
            user=(
                f"Legal question: {question}\n"
                f"Jurisdiction: {jurisdiction}\n\n"
                f"Case facts:\n{case_context}\n\n"
                f"Laws to prosecute with:\n{laws}\n\n"
                f"Defense weaknesses (contradictions):\n{gaps}\n\n"
                "Build the strongest prosecution argument following the 5-point structure."
            ),
            rag_context=rag_context,
            max_tokens=650,
        )

    def _defense_agent(
        self,
        question: str,
        case_context: str,
        legal_results: list[LegalResult],
        contradictions: list[str],
        prosecution_argument: str,
        jurisdiction: str,
        rag_context: str,
    ) -> str:
        laws = "\n".join(f"- {r.title}: {r.snippet}" for r in legal_results[:5])
        gaps = "\n".join(f"- {c}" for c in contradictions) if contradictions else "None."
        return self._chat(
            system=(
                f"You are a brilliant defense attorney with 20+ years in {jurisdiction} courts. "
                "Your job is to dismantle the prosecution's case and build the strongest possible defense. "
                "Structure your argument as follows:\n"
                "1. Defense theory — your central narrative of innocence or mitigation\n"
                "2. Challenge prosecution — rebut their strongest points with evidence or legal principles\n"
                "3. Procedural defenses — highlight any rights violations, improper procedures\n"
                "4. Mitigating factors — context that reduces liability or culpability\n"
                "5. Closing — argue for acquittal, reduced charge, or lighter outcome\n\n"
                "Be creative, assertive, and exploit every legal protection available. "
                "If memory contains cases where similar defenses succeeded, use them."
            ),
            user=(
                f"Legal question: {question}\n"
                f"Jurisdiction: {jurisdiction}\n\n"
                f"Case facts:\n{case_context}\n\n"
                f"Laws in play:\n{laws}\n\n"
                f"Prosecution's argument to rebut:\n{prosecution_argument[:600]}\n\n"
                f"Factual gaps you can exploit:\n{gaps}\n\n"
                "Build the strongest defense argument following the 5-point structure."
            ),
            rag_context=rag_context,
            max_tokens=650,
        )

    def _judge_agent(
        self,
        question: str,
        case_context: str,
        legal_results: list[LegalResult],
        contradictions: list[str],
        prosecution_argument: str,
        defense_argument: str,
        jurisdiction: str,
        rag_context: str,
    ) -> tuple[str, str, int]:
        laws = "\n".join(f"- {r.title}: {r.snippet}" for r in legal_results[:5])
        raw = self._chat(
            system=(
                f"You are a senior judge in a {jurisdiction} court. "
                "You have heard both sides. Weigh the prosecution and defense arguments carefully. "
                "Reference applicable laws and any similar past rulings from memory. "
                "Your ruling must be balanced, legally grounded, and clearly reasoned. "
                "Respond in EXACTLY this format — no deviations:\n"
                "JUDGMENT: <your full ruling with legal reasoning>\n"
                "ACTION: <concrete next step for the case>\n"
                "CONFIDENCE: <integer 0-100 reflecting strength of the legal basis>"
            ),
            user=(
                f"Legal question: {question}\n"
                f"Jurisdiction: {jurisdiction}\n\n"
                f"Case facts:\n{case_context}\n\n"
                f"Applicable {jurisdiction} laws:\n{laws}\n\n"
                f"Contradictions:\n{chr(10).join('- ' + c for c in contradictions) or 'None.'}\n\n"
                f"Prosecution's argument:\n{prosecution_argument[:500]}\n\n"
                f"Defense's argument:\n{defense_argument[:500]}\n\n"
                "Render your judgment."
            ),
            rag_context=rag_context,
            max_tokens=600,
        )
        return self._parse_judgment(raw)

    @staticmethod
    def _parse_judgment(raw: str) -> tuple[str, str, int]:
        judgment = action = ""
        confidence = 70
        for line in raw.splitlines():
            s = line.strip()
            if s.startswith("JUDGMENT:"):
                judgment = s[len("JUDGMENT:"):].strip()
            elif s.startswith("ACTION:"):
                action = s[len("ACTION:"):].strip()
            elif s.startswith("CONFIDENCE:"):
                digits = "".join(c for c in s[len("CONFIDENCE:"):] if c.isdigit())
                try:
                    confidence = int(digits[:3])
                except ValueError:
                    pass
        if not judgment:
            judgment = raw.strip()
        if not action:
            action = "Review the case facts and rerun the analysis with more supporting documents."
        return judgment, action, max(35, min(95, confidence))

    def _followup_agent(
        self,
        question: str,
        legal_results: list[LegalResult],
        contradictions: list[str],
        jurisdiction: str,
        rag_context: str,
    ) -> List[str]:
        laws = ", ".join(r.title for r in legal_results[:3])
        tension = "\n".join(f"- {c}" for c in contradictions) if contradictions else "None."
        raw = self._chat(
            system=(
                f"You are a strategic legal advisor for {jurisdiction}. "
                "Generate sharp follow-up questions that would materially strengthen or resolve the case. "
                "Focus on evidence gaps, unresolved legal issues, and procedural requirements. "
                "If memory shows recurring unresolved questions in similar cases, include them."
            ),
            user=(
                f"Original question: {question}\n"
                f"Jurisdiction: {jurisdiction}\n"
                f"Laws: {laws}\n"
                f"Contradictions: {tension}\n\n"
                "Generate 4 high-value follow-up questions (each on its own line starting with '- ')."
            ),
            rag_context=rag_context,
            max_tokens=300,
        )
        questions = [
            line.lstrip("- ").strip()
            for line in raw.splitlines()
            if line.strip().startswith("-")
        ]
        return questions[:4] if questions else [raw.strip()]

    def _evolve_agent(
        self,
        question: str,
        result: PipelineResult,
        jurisdiction: str,
        rag_context: str,
    ) -> str:
        """Generate a strategic insight from this run to improve future analyses."""
        return self._chat(
            system=(
                f"You are a legal AI that learns and evolves from every case it analyzes in {jurisdiction}. "
                "After each case, you extract one precise, reusable strategic insight. "
                "This insight will be stored in memory and applied to future cases automatically. "
                "Format it as:\n"
                "PATTERN: [type of case/situation]\n"
                "STRATEGY: [what approach works best here]\n"
                "WATCH: [what to watch out for or avoid]\n"
                "Keep it under 5 sentences total. Be specific and actionable."
            ),
            user=(
                f"Case question: {question}\n"
                f"Jurisdiction: {jurisdiction}\n"
                f"Confidence score: {result.confidence_score}%\n"
                f"Key judgment: {result.judgment_summary[:300]}\n"
                f"Prosecution strategy used: {result.prosecution_argument[:200]}\n"
                f"Defense strategy used: {result.defense_argument[:200]}\n"
                f"Contradictions found: {'; '.join(result.contradictions) or 'None'}\n\n"
                "Extract one strategic insight for future cases."
            ),
            rag_context=rag_context,
            max_tokens=200,
        )
