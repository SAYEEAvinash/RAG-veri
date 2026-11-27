
import re
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def extract_claims(answer):

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        answer.strip()
    )

    claims = []

    for sentence in sentences:

        sentence = sentence.strip(" \t-•")

        if len(sentence) < 12:
            continue

        if sentence.endswith(":") and len(sentence.split()) < 12:
            continue

        claims.append(sentence)

    return claims


def numeric_values(text):

    pattern = (
        r"(?:₹|Rs\.?|INR|\$|€|£)?\s*"
        r"\d[\d,]*(?:\.\d+)?\s*"
        r"(?:%|crore|cr|lakh|million|billion)?"
    )

    return re.findall(pattern, text, re.I)


def numeric_consistency(claim, evidence):

    claim_numbers = [
        x.replace(" ", "").lower()
        for x in numeric_values(claim)
        if re.search(r"\d", x)
    ]

    evidence_numbers = [
        x.replace(" ", "").lower()
        for x in numeric_values(evidence)
        if re.search(r"\d", x)
    ]

    if not claim_numbers:
        return "No numeric values detected"

    if not evidence_numbers:
        return "Evidence contains no numeric values"

    missing = [
        x for x in claim_numbers
        if x not in evidence_numbers
    ]

    if missing:

        return (
            "Potential numeric mismatch: "
            + ", ".join(missing)
        )

    return "Numeric values match"


class ClaimVerifier:

    def __init__(
        self,
        retriever,
        ollama,
        top_k=4,
        use_hf=False,
        hf_model="cross-encoder/nli-deberta-v3-small"
    ):

        self.retriever = retriever
        self.ollama = ollama
        self.top_k = top_k
        self.use_hf = use_hf
        self.hf_model_name = hf_model
        self.hf = None

    def load_hf(self):

        if self.hf is None:

            import torch

            from transformers import (
                AutoTokenizer,
                AutoModelForSequenceClassification
            )

            tokenizer = AutoTokenizer.from_pretrained(
                self.hf_model_name
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                self.hf_model_name
            )

            model.eval()

            self.hf = (tokenizer, model, torch)

        return self.hf

    def classify_pair(self, claim, evidence):

        if self.use_hf:

            tokenizer, model, torch = self.load_hf()

            inputs = tokenizer(
                evidence,
                claim,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )

            with torch.no_grad():

                logits = model(**inputs).logits[0]

                probabilities = torch.softmax(
                    logits,
                    dim=-1
                ).cpu().numpy()

            labels = model.config.id2label

            scores = {}

            for index, probability in enumerate(probabilities):

                label = str(
                    labels.get(index, "")
                ).lower()

                if "entail" in label:
                    scores["entailment"] = float(probability)

                elif "contrad" in label:
                    scores["contradiction"] = float(probability)

                elif "neutral" in label:
                    scores["neutral"] = float(probability)

            if len(scores) != 3:

                scores = {
                    "contradiction": float(probabilities[0]),
                    "entailment": float(probabilities[1]),
                    "neutral": float(probabilities[2])
                }

        else:

            prompt = f"""
            Determine the relationship between the evidence and claim.

            Return ONLY JSON:

            {{
                "label": "entailment",
                "confidence": 0.95
            }}

            Allowed labels:

            entailment = evidence supports the claim

            contradiction = evidence conflicts with the claim

            neutral = evidence does not establish the claim

            EVIDENCE:
            {evidence}

            CLAIM:
            {claim}
            """

            response = self.ollama.chat(
                prompt,
                system="You are a cautious NLI classification system. Return valid JSON only."
            )

            match = re.search(
                r"\{.*\}",
                response,
                re.S
            )

            if not match:
                raise ValueError("Invalid NLI response")

            data = json.loads(match.group())

            label = data.get(
                "label",
                "neutral"
            ).lower()

            if label not in [
                "entailment",
                "contradiction",
                "neutral"
            ]:
                label = "neutral"

            confidence = float(
                data.get("confidence", 0.5)
            )

            scores = {
                "entailment": 0.0,
                "contradiction": 0.0,
                "neutral": 0.0
            }

            scores[label] = confidence

        label = max(
            scores,
            key=scores.get
        )

        status = {
            "entailment": "Supported",
            "contradiction": "Contradicted",
            "neutral": "Unsupported"
        }[label]

        return {
            "status": status,
            "nli_label": label,
            "confidence": scores[label]
        }

    def verify_answer(self, answer):

        claims = extract_claims(answer)

        citation_names = re.findall(
            r"\[Source:\s*([^|\]]+)",
            answer,
            re.I
        )

        cited_sources = [
            name.strip()
            for name in citation_names
        ]

        results = []

        for claim in claims:

            evidence_items = self.retriever.search(
                claim,
                k=self.top_k,
                preferred_sources=cited_sources
            )

            if not evidence_items:
                continue

            pair_results = []

            for evidence in evidence_items:

                verdict = self.classify_pair(
                    claim,
                    evidence["text"]
                )

                pair_results.append(
                    (evidence, verdict)
                )

            priority = {
                "Supported": 2,
                "Contradicted": 2,
                "Unsupported": 1
            }

            pair_results.sort(
                key=lambda x: (
                    priority[x[1]["status"]],
                    x[1]["confidence"],
                    x[0]["similarity"]
                ),
                reverse=True
            )

            best_evidence, verdict = pair_results[0]

            numeric_check = numeric_consistency(
                claim,
                best_evidence["text"]
            )

            explanations = {
                "Supported":
                    "The selected evidence appears to support this claim.",

                "Contradicted":
                    "The selected evidence conflicts with this claim.",

                "Unsupported":
                    "The available evidence does not establish this claim."
            }

            explanation = explanations[
                verdict["status"]
            ]

            if "Potential numeric mismatch" in numeric_check:

                explanation += (
                    " A numerical inconsistency was also detected."
                )

            results.append({

                "claim": claim,

                "status": verdict["status"],

                "nli_label": verdict["nli_label"],

                "confidence": verdict["confidence"],

                "similarity": best_evidence["similarity"],

                "numeric_check": numeric_check,

                "citation_status": (
                    "Citation present"
                    if cited_sources
                    else "No explicit citation found"
                ),

                "explanation": explanation,

                "evidence": [
                    {
                        "source": ev["source"],
                        "chunk_id": ev["chunk_id"],
                        "text": ev["text"]
                    }
                    for ev, _ in pair_results[:3]
                ]

            })

        return results
