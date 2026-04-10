"""
Module 3 - Conversation Classifier
------------------------------------
Looks at all the transcription records from a session and decides:
  - Is this a "private" conversation (personal, sensitive)?
  - Or a "topic_based" conversation (meeting, lecture, tech support)?

Also extracts:
  - Top 3 topics discussed
  - Privacy signals (personal names, addresses, etc.)
  - Dominant topic
  - Overall sentiment (positive / neutral / negative)
  - Number of speakers
  - Total duration

Approach chosen: LLM-based (Approach 1 from the spec)
  - We send the full transcript text to GPT and ask it to classify.
  - We use temperature=0 for consistent results.
  - If no API key is set, we fall back to a simple keyword-based classifier.

Why LLM over classical NLP?
  - Works in both Czech and English without language-specific models
  - Can understand context (e.g., "diagnóza" = private, "agenda" = topic-based)
  - Easy to improve just by updating the prompt
  - Trade-off: costs money, slightly slow (~0.5s), needs internet

The heuristic fallback is always available and costs nothing.
"""

import json
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Heuristic classifier (Approach 2, used as fallback)
# ---------------------------------------------------------------------------

# Keywords that suggest a private/personal conversation
PRIVATE_KEYWORDS = [
    # Czech
    "diagnóza", "nemoc", "zdraví", "rodina", "manžel", "manželka", "dcera", "syn",
    "osobní", "důvěrné", "tajné", "adresa", "telefon", "dluh", "peníze", "lékař",
    # English
    "diagnosis", "medical", "personal", "private", "confidential", "family",
    "address", "debt", "doctor", "secret", "password", "credit",
]

# Keywords that suggest a structured, topic-based conversation
TOPIC_KEYWORDS = [
    # Czech
    "agenda", "projekt", "schůzka", "meeting", "technologie", "implementace",
    "rozpočet", "strategie", "plán", "výsledky", "zpráva", "analytika", "nasazení",
    # English
    "agenda", "project", "meeting", "technology", "budget", "strategy",
    "roadmap", "deployment", "release", "pipeline", "report", "analytics",
]

# Positive and negative sentiment words
POSITIVE_WORDS = [
    "skvělý", "výborný", "dobře", "perfektní", "úspěch", "zlepšení",
    "great", "excellent", "good", "perfect", "success", "improvement", "amazing",
]
NEGATIVE_WORDS = [
    "špatný", "problém", "chyba", "selhání", "špatně", "obava", "strach",
    "bad", "problem", "error", "failure", "concern", "worry", "issue", "broken",
]


def classify_with_heuristics(all_text: str, records: list[dict]) -> dict:
    """
    Simple rule-based classifier.
    Counts keyword matches to decide private vs topic_based.
    """
    text_lower = all_text.lower()

    # Count how many private/topic keywords appear
    private_score = sum(1 for kw in PRIVATE_KEYWORDS if kw in text_lower)
    topic_score = sum(1 for kw in TOPIC_KEYWORDS if kw in text_lower)

    # Look for personal names (capitalized words that aren't at start of sentence)
    # Simple pattern: word after a space that starts with capital letter
    name_pattern = re.compile(r"(?<= )[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]{2,}")
    found_names = name_pattern.findall(all_text)

    # Look for addresses (Czech postal codes like "110 00" or "Praha 1")
    address_pattern = re.compile(r"\b\d{3}\s\d{2}\b|\bPraha\s\d\b", re.IGNORECASE)
    found_addresses = address_pattern.findall(all_text)

    # Names and addresses increase the private score
    private_score += len(found_names) * 2
    private_score += len(found_addresses) * 3

    # Decide classification
    if private_score > topic_score:
        classification = "private"
        confidence = min(0.9, 0.5 + private_score * 0.04)
        privacy_signals = []
        if found_names:
            privacy_signals.append(f"osobní jméno ({', '.join(set(found_names[:3]))})")
        if found_addresses:
            privacy_signals.append(f"adresa ({found_addresses[0]})")
        # Add any keyword signals
        matched_private = [kw for kw in PRIVATE_KEYWORDS if kw in text_lower]
        privacy_signals.extend(matched_private[:3])
    else:
        classification = "topic_based"
        confidence = min(0.9, 0.5 + topic_score * 0.04)
        privacy_signals = []

    # Extract top 3 topics (topic keywords that actually appeared in the text)
    topics_found = [kw for kw in TOPIC_KEYWORDS if kw in text_lower]
    top_topics = topics_found[:3]

    # Sentiment
    pos_count = sum(1 for w in POSITIVE_WORDS if w in text_lower)
    neg_count = sum(1 for w in NEGATIVE_WORDS if w in text_lower)
    if pos_count > neg_count:
        sentiment = "positive"
    elif neg_count > pos_count:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return {
        "classification": classification,
        "confidence": round(confidence, 4),
        "topics": top_topics,
        "privacy_signals": privacy_signals,
        "dominant_topic": top_topics[0] if top_topics else None,
        "sentiment": sentiment,
        "model_used": "heuristic-keywords",
    }


# ---------------------------------------------------------------------------
# LLM-based classifier (Approach 1, main approach)
# ---------------------------------------------------------------------------

# System prompt that tells the LLM exactly what to do
CLASSIFIER_SYSTEM_PROMPT = """You are a conversation analysis assistant. 
You receive a conversation transcript and must classify it.

Respond ONLY with a valid JSON object. No explanation, no markdown, no code fences.

Required JSON format:
{
  "classification": "private" OR "topic_based",
  "confidence": <float between 0.0 and 1.0>,
  "topics": [<list of up to 3 topic strings>],
  "privacy_signals": [<list of privacy signals found, empty if topic_based>],
  "dominant_topic": <string or null>,
  "sentiment": "neutral" OR "positive" OR "negative"
}

Definitions:
- "private": personal, sensitive or confidential exchange 
  (personal names, medical info, family matters, emotional content)
- "topic_based": structured discussion around a clear agenda 
  (meetings, presentations, tech support, lectures)

Be accurate. Respond in the same language as the transcript where possible.
"""


async def classify_with_llm(all_text: str) -> dict:
    """
    Sends the transcript to GPT for classification.
    Returns the same dict shape as the heuristic classifier.
    """
    try:
        import openai
    except ImportError:
        raise RuntimeError("Please install openai: pip install openai")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    client = openai.AsyncOpenAI(api_key=api_key)
    model = os.getenv("CLASSIFIER_MODEL", "gpt-4o-mini")

    # Limit the text to 3000 characters to keep costs low
    text_to_classify = all_text[-3000:] if len(all_text) > 3000 else all_text

    user_message = f"Please classify this conversation:\n\n{text_to_classify}"

    response = await client.chat.completions.create(
        model=model,
        temperature=0,  # we want consistent, deterministic results
        max_tokens=300,
        messages=[
            {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    raw_response = response.choices[0].message.content.strip()

    # Sometimes the model wraps the JSON in ```json ... ``` — strip that
    raw_response = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_response, flags=re.MULTILINE)

    result = json.loads(raw_response)
    result["model_used"] = f"{model}+prompt"
    return result


# ---------------------------------------------------------------------------
# Main class: ConversationClassifier
# ---------------------------------------------------------------------------

class ConversationClassifier:
    """
    Classifies a conversation session based on its transcription records.

    Usage:
        classifier = ConversationClassifier()
        classifier.add_record(record)   # call for each new record
        result = await classifier.classify(session_id)  # call at the end

    If OPENAI_API_KEY is set → uses GPT (LLM approach)
    Otherwise → uses keyword heuristics (fallback)

    For the bonus incremental mode, call classify() after every record
    instead of just at the end.
    """

    def __init__(self):
        self._records: list[dict] = []

    def add_record(self, record: dict):
        """Add a new transcription record to the session."""
        self._records.append(record)

    def _get_full_text(self) -> str:
        """Combines all transcribed text into one big string."""
        lines = []
        for record in self._records:
            speaker = record.get("speaker_id") or "UNKNOWN"
            text = record.get("text", "")
            lines.append(f"[{speaker}] {text}")
        return "\n".join(lines)

    def _count_unique_speakers(self) -> int:
        """Counts how many different speakers appear in the session."""
        speakers = set()
        for record in self._records:
            if record.get("speaker_id"):
                speakers.add(record["speaker_id"])
        return max(1, len(speakers))

    def _get_total_duration(self) -> float:
        """Total duration from first record start to last record end."""
        if not self._records:
            return 0.0
        first_start = self._records[0]["timestamp_start"]
        last_end = self._records[-1]["timestamp_end"]
        return round(last_end - first_start, 2)

    async def classify(self, session_id: str) -> dict:
        """
        Classifies the session.
        Tries LLM first, falls back to heuristics if LLM is not available.

        Returns the full classification result dict matching the spec schema.
        """
        if not self._records:
            logger.warning("No records to classify for session %s", session_id)
            return {
                "session_id": session_id,
                "classification": "topic_based",
                "confidence": 0.0,
                "topics": [],
                "privacy_signals": [],
                "dominant_topic": None,
                "sentiment": "neutral",
                "participants_count": 0,
                "total_duration_s": 0.0,
                "model_used": "none",
            }

        full_text = self._get_full_text()
        participants = self._count_unique_speakers()
        duration = self._get_total_duration()

        # Try LLM first
        use_llm = bool(os.getenv("OPENAI_API_KEY")) and os.getenv("CLASSIFIER_BACKEND") != "heuristic"

        if use_llm:
            try:
                logger.info("Classifying with LLM...")
                classification_data = await classify_with_llm(full_text)
            except Exception as e:
                logger.warning("LLM classification failed: %s — falling back to heuristics", e)
                classification_data = classify_with_heuristics(full_text, self._records)
        else:
            logger.info("Classifying with heuristics (no API key set)...")
            classification_data = classify_with_heuristics(full_text, self._records)

        # Build the final result matching the required JSON schema
        result = {
            "session_id": session_id,
            "classification": classification_data["classification"],
            "confidence": classification_data["confidence"],
            "topics": classification_data["topics"],
            "privacy_signals": classification_data["privacy_signals"],
            "dominant_topic": classification_data["dominant_topic"],
            "sentiment": classification_data["sentiment"],
            "participants_count": participants,
            "total_duration_s": duration,
            "model_used": classification_data["model_used"],
        }

        return result
