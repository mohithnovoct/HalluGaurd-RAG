"""
M4 — Self-Repair Loop (CLNLV-SR)
==================================
Novel Contribution 3: Claim-Level NLI Verification with Self-Repair.

After generation, every factual claim is individually verified via NLI.
Non-entailed claims trigger targeted regeneration:

- ENTAILED → passed through unchanged
- NEUTRAL → re-prompt with passage for confirmation/replacement (max 2 iters)
- CONTRADICTED → re-prompt with contradiction highlighted for correction;
  if correction fails, replaced with uncertainty statement

Novelty
-------
Prior works (RARR, FActScoring, SelfCheckGPT) produce a verification
verdict and surface it to the user or discard the answer. CLNLV-SR is
the first system to feed the NLI verdict back into a *targeted,
claim-specific repair generation step*, producing a corrected answer
rather than a flagged-but-unchanged one.
"""

from __future__ import annotations

from typing import Optional
from dataclasses import dataclass, field

from loguru import logger

from src.config import settings
from src.verification.claim_extractor import ClaimExtractor
from src.verification.nli_classifier import NLIClassifier, NLILabel, NLIResult


UNCERTAINTY_STATEMENT = "The available evidence does not confirm this."


@dataclass
class RepairResult:
    """Result of the self-repair process for a single claim."""
    original_claim: str
    final_claim: str
    nli_label: NLILabel
    was_repaired: bool
    repair_iterations: int
    repair_history: list[dict] = field(default_factory=list)


@dataclass
class VerificationReport:
    """Complete verification and repair report for an answer."""
    original_answer: str
    repaired_answer: str
    claims: list[RepairResult]
    total_claims: int = 0
    entailed_count: int = 0
    neutral_count: int = 0
    contradicted_count: int = 0
    repaired_count: int = 0
    convergence_rate: float = 0.0


class SelfRepairLoop:
    """
    Claim-Level NLI Verification with Self-Repair — Novel Contribution 3.

    Pipeline
    --------
    1. **Claim Extraction**: FLAN-T5 decomposes answer into atomic claims.
    2. **NLI Classification**: DeBERTa NLI labels each (passage, claim)
       pair as ENTAILED / NEUTRAL / CONTRADICTED.
    3. **Self-Repair**:
       - ENTAILED claims pass through unchanged.
       - NEUTRAL claims: LLM re-prompted with the specific passage to
         confirm or replace the claim. Max 2 iterations.
       - CONTRADICTED claims: LLM re-prompted with the contradiction
         highlighted. If correction fails after 2 iterations, the claim
         is replaced with an explicit uncertainty statement.

    Parameters
    ----------
    claim_extractor : ClaimExtractor, optional
        Pre-initialized claim extractor.
    nli_classifier : NLIClassifier, optional
        Pre-initialized NLI classifier.
    llm_wrapper : optional
        Pre-initialized LLM wrapper for repair generation.
    max_iterations : int, optional
        Maximum repair iterations per claim.
    """

    def __init__(
        self,
        claim_extractor: Optional[ClaimExtractor] = None,
        nli_classifier: Optional[NLIClassifier] = None,
        llm_wrapper=None,
        max_iterations: Optional[int] = None,
    ):
        self.claim_extractor = claim_extractor or ClaimExtractor()
        self.nli_classifier = nli_classifier or NLIClassifier()
        self.llm_wrapper = llm_wrapper
        self.max_iterations = (
            max_iterations or settings.verification.max_repair_iterations
        )

    def verify_and_repair(
        self,
        answer: str,
        question: str,
        passages: list[dict],
    ) -> VerificationReport:
        """
        Full verification and repair pipeline.

        Parameters
        ----------
        answer : str
            Generated answer to verify.
        question : str
            Original question.
        passages : list[dict]
            Retrieved passages with ``text`` and ``passage_id``.

        Returns
        -------
        VerificationReport
            Complete report with original and repaired answer.
        """
        # Step 1: Extract atomic claims
        claims = self.claim_extractor.extract_claims(answer, question)
        logger.info("Extracted {} claims from answer", len(claims))

        # Step 2 & 3: Verify and repair each claim
        repair_results: list[RepairResult] = []
        entailed = 0
        neutral = 0
        contradicted = 0
        repaired = 0

        for claim in claims:
            # Classify the claim
            nli_result = self.nli_classifier.verify_claims([claim], passages)[0]

            if nli_result.label == NLILabel.ENTAILED:
                # Passes through unchanged
                entailed += 1
                repair_results.append(RepairResult(
                    original_claim=claim,
                    final_claim=claim,
                    nli_label=NLILabel.ENTAILED,
                    was_repaired=False,
                    repair_iterations=0,
                ))

            elif nli_result.label == NLILabel.NEUTRAL:
                neutral += 1
                repaired_claim = self._repair_neutral(
                    claim, nli_result, question, passages
                )
                was_repaired = repaired_claim != claim
                if was_repaired:
                    repaired += 1
                repair_results.append(RepairResult(
                    original_claim=claim,
                    final_claim=repaired_claim,
                    nli_label=NLILabel.NEUTRAL,
                    was_repaired=was_repaired,
                    repair_iterations=self.max_iterations if was_repaired else 0,
                ))

            elif nli_result.label == NLILabel.CONTRADICTED:
                contradicted += 1
                repaired_claim = self._repair_contradicted(
                    claim, nli_result, question, passages
                )
                was_repaired = repaired_claim != claim
                if was_repaired:
                    repaired += 1
                repair_results.append(RepairResult(
                    original_claim=claim,
                    final_claim=repaired_claim,
                    nli_label=NLILabel.CONTRADICTED,
                    was_repaired=was_repaired,
                    repair_iterations=self.max_iterations if was_repaired else 0,
                ))

        # Assemble repaired answer
        repaired_answer = " ".join(r.final_claim for r in repair_results)

        # Compute convergence rate
        non_entailed = neutral + contradicted
        convergence_rate = repaired / non_entailed if non_entailed > 0 else 1.0

        report = VerificationReport(
            original_answer=answer,
            repaired_answer=repaired_answer,
            claims=repair_results,
            total_claims=len(claims),
            entailed_count=entailed,
            neutral_count=neutral,
            contradicted_count=contradicted,
            repaired_count=repaired,
            convergence_rate=convergence_rate,
        )

        logger.info(
            "Verification complete: {} claims — {} entailed, {} neutral, "
            "{} contradicted, {} repaired (convergence={:.1%})",
            len(claims), entailed, neutral, contradicted,
            repaired, convergence_rate,
        )
        return report

    def _repair_neutral(
        self,
        claim: str,
        nli_result: NLIResult,
        question: str,
        passages: list[dict],
    ) -> str:
        """
        Repair a NEUTRAL claim by re-prompting the LLM.

        Re-prompts with the specific passage and asks the model to
        confirm the claim or replace it with a passage-supported
        equivalent.
        """
        if self.llm_wrapper is None:
            return claim  # Cannot repair without LLM

        current_claim = claim
        for iteration in range(self.max_iterations):
            repair_passages = [{
                "text": (
                    f"The following claim could not be verified as ENTAILED "
                    f"by the source passage. Please rewrite the claim to be "
                    f"directly supported by the passage, or confirm it if "
                    f"it is actually correct.\n\n"
                    f"Passage: {nli_result.best_passage}\n\n"
                    f"Claim to verify: {current_claim}"
                ),
                "passage_id": "repair_context",
                "source": "repair",
            }]

            result = self.llm_wrapper.generate(
                question=(
                    f"Rewrite this claim to be supported by the evidence: "
                    f"{current_claim}"
                ),
                passages=repair_passages,
                max_new_tokens=128,
            )

            new_claim = result["answer"].strip()
            if new_claim and len(new_claim) > 5:
                # Re-verify the repaired claim
                new_nli = self.nli_classifier.verify_claims(
                    [new_claim], passages
                )[0]
                if new_nli.label == NLILabel.ENTAILED:
                    logger.debug(
                        "Repair succeeded at iteration {}: '{}'",
                        iteration + 1, new_claim[:60],
                    )
                    return new_claim
                current_claim = new_claim

        return current_claim

    def _repair_contradicted(
        self,
        claim: str,
        nli_result: NLIResult,
        question: str,
        passages: list[dict],
    ) -> str:
        """
        Repair a CONTRADICTED claim.

        Re-prompts with the contradiction highlighted and asks the
        model to correct it. Falls back to an uncertainty statement
        if correction fails after max iterations.
        """
        if self.llm_wrapper is None:
            return UNCERTAINTY_STATEMENT

        current_claim = claim
        for iteration in range(self.max_iterations):
            repair_passages = [{
                "text": (
                    f"The following claim CONTRADICTS the source passage. "
                    f"Please correct the claim to align with the evidence.\n\n"
                    f"Passage: {nli_result.best_passage}\n\n"
                    f"Contradicted claim: {current_claim}\n\n"
                    f"Provide a corrected version that is supported by the "
                    f"passage."
                ),
                "passage_id": "repair_context",
                "source": "repair",
            }]

            result = self.llm_wrapper.generate(
                question=(
                    f"Correct this factually incorrect claim based on the "
                    f"evidence: {current_claim}"
                ),
                passages=repair_passages,
                max_new_tokens=128,
            )

            new_claim = result["answer"].strip()
            if new_claim and len(new_claim) > 5:
                new_nli = self.nli_classifier.verify_claims(
                    [new_claim], passages
                )[0]
                if new_nli.label == NLILabel.ENTAILED:
                    logger.debug(
                        "Contradiction repair succeeded at iteration {}: '{}'",
                        iteration + 1, new_claim[:60],
                    )
                    return new_claim
                current_claim = new_claim

        # Fallback: explicit uncertainty statement
        logger.warning(
            "Failed to repair contradicted claim after {} iterations: '{}'",
            self.max_iterations, claim[:60],
        )
        return UNCERTAINTY_STATEMENT
