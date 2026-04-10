"""
Modul 2 - Transkripční engine
--------------------------------
Přebírá audio chunky (z Modulu 1) a převádí je na text pomocí modelu Whisper.

Klíčové vlastnosti:
  - Podporuje OpenAI Whisper API, lokální Whisper model nebo mock (pro testování).
  - Sliding window (posuvné okno): uchovává posledních několik slov jako kontext pro další chunk,
    aby Whisper neztratil přehled o tom, co bylo řečeno.
  - Jednoduchá detekce mluvčího: pokud je mezi chunky dlouhá pauza, 
    předpokládáme, že se mluvčí změnil.
  - Ukládá každý záznam do souboru .jsonl (jeden JSON na řádek).
  - Každý záznam také vypisuje do terminálu v reálném čase.

Backend pro Whisper se volí pomocí proměnné prostředí WHISPER_BACKEND:
  - "mock"        → falešné odpovědi, není potřeba API klíč (výchozí).
  - "openai_api"  → volá OpenAI REST API (vyžaduje OPENAI_API_KEY).
  - "local"       → spouští openai-whisper lokálně (vyžaduje: pip install openai-whisper).
"""

import asyncio
import base64
import json
import logging
import os
import random
import struct
import uuid
from pathlib import Path
from typing import AsyncIterator, Optional

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16_000


# ---------------------------------------------------------------------------
# Detektor mluvčího — jednoduchá heuristika založená na mezerách
# ---------------------------------------------------------------------------

class SpeakerDetector:
    """
    Pokouší se detekovat změnu mluvčího sledováním pauz v řeči.

    Logika: pokud je mezera mezi koncem posledního bloku a začátkem
    aktuálního bloku větší než `gap_threshold_s` sekund, předpokládáme,
    že se mluvčí změnil, a inkrementujeme ID mluvčího.

    Jedná se o velmi základní heuristiku. Pro produkční systém by bylo
    vhodnější použít pyannote.audio nebo podobný model.
    """

    def __init__(self, gap_threshold_s: float = 1.5):
        self.gap_threshold_s = gap_threshold_s
        self.current_speaker = "SPEAKER_01"
        self.speaker_number = 1  # pro zjednodušení střídáme mezi 1 a 2
        self.last_chunk_end: Optional[float] = None

    def get_speaker(self, chunk_start: float, chunk_end: float) -> str:
        """
        Volá se pro každý nový chunk.
        Vrací ID mluvčího ("SPEAKER_01" nebo "SPEAKER_02").
        """
        if self.last_chunk_end is None:
            # První chunk — začínáme mluvčím č. 1
            self.last_chunk_end = chunk_end
            return self.current_speaker

        gap = chunk_start - self.last_chunk_end

        if gap > self.gap_threshold_s:
            # Dlouhá pauza — přepnout mluvčího
            self.speaker_number = 2 if self.speaker_number == 1 else 1
            self.current_speaker = f"SPEAKER_{self.speaker_number:02d}"
            logger.debug("Detekována změna mluvčího (mezera=%.2fs) → %s", gap, self.current_speaker)

        self.last_chunk_end = chunk_end
        return self.current_speaker


# ---------------------------------------------------------------------------
# Whisper wrapper — obsluhuje všechny tři backendy
# ---------------------------------------------------------------------------

class WhisperTranscriber:
    """
    Obaluje Whisper do jednoduchého rozhraní bez ohledu na použitý backend.
    Metoda `transcribe(audio_data_b64)` vždy vrací stejnou strukturu slovníku.
    """

    def __init__(self):
        self.backend = os.getenv("WHISPER_BACKEND", "mock")
        self._openai_client = None
        self._local_model = None

        if self.backend == "openai_api":
            self._setup_openai()
        elif self.backend == "local":
            self._setup_local()
        else:
            logger.info("Používám MOCK Whisper — nebudou prováděna žádná volání API.")

    def _setup_openai(self):
        """Připojení k OpenAI API."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Proměnná prostředí OPENAI_API_KEY není nastavena. "
                "Nastavte ji v souboru .env nebo použijte WHISPER_BACKEND=mock pro testování."
            )
        try:
            import openai
            self._openai_client = openai.AsyncOpenAI(api_key=api_key)
            logger.info("OpenAI Whisper API klient je připraven.")
        except ImportError:
            raise RuntimeError("Nainstalujte prosím balíček openai: pip install openai")

    def _setup_local(self):
        """Načtení lokálního modelu Whisper."""
        try:
            import whisper
            model_name = os.getenv("WHISPER_MODEL", "base")
            logger.info("Načítám lokální Whisper model '%s'... (může to chvíli trvat)", model_name)
            self._local_model = whisper.load_model(model_name)
            logger.info("Lokální Whisper model byl načten.")
        except ImportError:
            raise RuntimeError("Nainstalujte prosím openai-whisper: pip install openai-whisper")

    async def transcribe(self, audio_data_b64: str, context_prompt: str = "") -> dict:
        """
        Transkribuje PCM chunk kódovaný v base64.
        Vrací slovník s klíči: text, language, confidence, words, model_used.
        """
        if self.backend == "openai_api":
            return await self._transcribe_openai(audio_data_b64, context_prompt)
        elif self.backend == "local":
            return await self._transcribe_local(audio_data_b64)
        else:
            return self._transcribe_mock()

    async def _transcribe_openai(self, audio_data_b64: str, prompt: str) -> dict:
        """Zavolá OpenAI Whisper API s audiem zabaleným do WAV kontejneru."""
        import io

        # Dekódování base64 → syrové PCM bajty → zabalení do WAV
        pcm_bytes = base64.b64decode(audio_data_b64)
        wav_bytes = _pcm_to_wav(pcm_bytes, TARGET_SAMPLE_RATE)

        # OpenAI vyžaduje objekt podobný souboru (file-like) s názvem
        audio_file = io.BytesIO(wav_bytes)
        audio_file.name = "chunk.wav"

        response = await self._openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
            prompt=prompt or None,
        )

        # Extrakce časových značek slov, pokud jsou k dispozici
        words = []
        if hasattr(response, "words") and response.words:
            for w in response.words:
                words.append({"word": w.word, "start": w.start, "end": w.end})
        elif hasattr(response, "segments") and response.segments:
            # Fallback na časové značky na úrovni segmentů
            for seg in response.segments:
                words.append({"word": seg.text.strip(), "start": seg.start, "end": seg.end})

        # Převod avg_logprob na skóre spolehlivosti (confidence) 0–1
        confidence = 0.0
        if hasattr(response, "segments") and response.segments:
            avg_logprob = sum(s.avg_logprob for s in response.segments) / len(response.segments)
            # logprob je obvykle mezi -1 (špatné) a 0 (perfektní)
            confidence = round(max(0.0, min(1.0, 1.0 + avg_logprob)), 4)

        return {
            "text": response.text.strip(),
            "language": getattr(response, "language", "unknown"),
            "confidence": confidence,
            "words": words,
            "model_used": "whisper-1",
        }

    async def _transcribe_local(self, audio_data_b64: str) -> dict:
        """Spustí lokální model Whisper ve vlákně (aby se neblokoval event loop)."""
        pcm_bytes = base64.b64decode(audio_data_b64)
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self._local_model.transcribe(
                samples,
                fp16=False,
                word_timestamps=True,
            ),
        )

        # Posbírání časových značek slov ze všech segmentů
        words = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                words.append({
                    "word": w["word"].strip(),
                    "start": w["start"],
                    "end": w["end"],
                })

        # Převod avg_logprob na spolehlivost
        segments = result.get("segments", [])
        confidence = 0.0
        if segments:
            avg_logprob = sum(s.get("avg_logprob", -1.0) for s in segments) / len(segments)
            confidence = round(max(0.0, min(1.0, 1.0 + avg_logprob)), 4)

        model_name = os.getenv("WHISPER_MODEL", "base")
        return {
            "text": result.get("text", "").strip(),
            "language": result.get("language", "unknown"),
            "confidence": confidence,
            "words": words,
            "model_used": f"whisper-local-{model_name}",
        }

    def _transcribe_mock(self) -> dict:
        """
        Vrací falešný výsledek transkripce pro testovací účely.
        Obsahuje směs českých a anglických vět pro otestování klasifikátoru.
        """
        fake_sentences = [
            ("Dobrý den, jak se máte? Máme schůzku ohledně nového projektu AI.", "cs", 0.92),
            ("Potřebujeme mluvit o vaší diagnóze, je to důvěrné.", "cs", 0.88),
            ("Zavolej mi prosím večer, mám důležité zprávy pro rodinu.", "cs", 0.85),
            ("Náš Q3 rozpočet vypadá dobře, AI implementace je na dobré cestě.", "cs", 0.91),
            ("The quarterly budget review is on today's meeting agenda.", "en", 0.95),
            ("Hello everyone, let's cover the three main topics on today's agenda.", "en", 0.97),
            ("The deployment pipeline needs fixing before the release next week.", "en", 0.93),
            ("I need to talk to you about something personal and private.", "en", 0.87),
        ]
        text, lang, conf = random.choice(fake_sentences)

        # Generování falešných časových značek pro slova
        words = []
        current_time = 0.0
        for word in text.split():
            word_duration = 0.2 + len(word) * 0.04  # delší slova trvají déle
            words.append({
                "word": word,
                "start": round(current_time, 2),
                "end": round(current_time + word_duration, 2),
            })
            current_time += word_duration + 0.05  # malá mezera mezi slovy

        return {
            "text": text,
            "language": lang,
            "confidence": conf,
            "words": words,
            "model_used": "mock",
        }


# ---------------------------------------------------------------------------
# Pomocná funkce: zabalení PCM bajtů do WAV hlavičky pro OpenAI API
# ---------------------------------------------------------------------------

def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int) -> bytes:
    """
    Vytvoří minimální WAV soubor ze syrových PCM s16le bajtů.
    WAV je v podstatě hlavička následovaná syrovými daty audia.
    """
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = len(pcm_bytes)

    # "<" znamená little-endian; formátovací řetězec popisuje hlavičku WAV
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,               # velikost fmt bloku
        1,                # formát PCM
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header + pcm_bytes


# ---------------------------------------------------------------------------
# Kontextový buffer s plovoucím oknem (sliding window)
# ---------------------------------------------------------------------------

class ContextBuffer:
    """
    Udržuje rotující okno posledních N slov z transkripcí.
    Toto předáváme jako "prompt" modelu Whisper, aby si pamatoval kontext
    přes hranice bloků (např. vlastní jména, odborné termíny).
    """

    def __init__(self, max_words: int = 20):
        self.max_words = max_words
        self._words: list[str] = []

    def add(self, text: str):
        """Přidá nová slova do bufferu."""
        new_words = text.split()
        self._words.extend(new_words)
        # Zachovat pouze posledních max_words slov
        self._words = self._words[-self.max_words:]

    def get_prompt(self) -> str:
        """Vrací aktuální kontext jako řetězec pro Whisper."""
        return " ".join(self._words)


# ---------------------------------------------------------------------------
# Hlavní třída: TranscriptionEngine
# ---------------------------------------------------------------------------

class TranscriptionEngine:
    """
    Přijímá audio chunky ze streameru, transkribuje je a zapisuje
    výsledky do souboru .jsonl a zároveň je vypisuje na stdout.

    Parametry:
        output_file     - cesta k výstupnímu souboru .jsonl
        print_to_stdout - zda vypisovat každý záznam do terminálu
    """

    def __init__(
        self,
        output_file: str = "output/transcriptions.jsonl",
        print_to_stdout: bool = True,
    ):
        self.output_file = Path(output_file)
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        self.print_to_stdout = print_to_stdout

        self.transcriber = WhisperTranscriber()
        self.speaker_detector = SpeakerDetector(gap_threshold_s=1.5)
        self.context_buffer = ContextBuffer(max_words=20)

    async def process(self, chunk_stream: AsyncIterator[dict]) -> AsyncIterator[dict]:
        """
        Hlavní metoda. Přebírá asynchronní iterátor audio chunků,
        každý transkribuje a generuje záznamy transkripce.

        Každý záznam také zapíše do souboru .jsonl.
        """
        # Otevření výstupního souboru v režimu append (přidávání)
        with open(self.output_file, "a", encoding="utf-8") as jsonl_file:

            async for chunk in chunk_stream:
                # Získání aktuálního kontextu pro Whisper
                prompt = self.context_buffer.get_prompt()

                # Transkripce chunku
                try:
                    result = await self.transcriber.transcribe(chunk["audio_data"], prompt)
                except Exception as e:
                    logger.error("Transkripce selhala pro chunk %s: %s", chunk["chunk_id"], e)
                    continue

                # Přeskočení prázdných transkripcí
                if not result["text"]:
                    logger.debug("Prázdná transkripce pro chunk %s — přeskakuji", chunk["chunk_id"])
                    continue

                # Aktualizace kontextu novými slovy
                self.context_buffer.add(result["text"])

                # Detekce, kdo mluví
                speaker = self.speaker_detector.get_speaker(
                    chunk["timestamp_start"],
                    chunk["timestamp_end"],
                )

                # Sestavení slovníku záznamu podle požadovaného schématu
                record = {
                    "record_id": str(uuid.uuid4()),
                    "chunk_id": chunk["chunk_id"],
                    "session_id": chunk["session_id"],
                    "speaker_id": speaker,
                    "text": result["text"],
                    "language": result["language"],
                    "timestamp_start": chunk["timestamp_start"],
                    "timestamp_end": chunk["timestamp_end"],
                    "confidence": result["confidence"],
                    "words": result["words"],
                }

                # Zápis do .jsonl (jeden JSON objekt na řádek)
                jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                jsonl_file.flush()  # zajistí okamžitý zápis na disk

                # Výpis na stdout pro sledování v reálném čase
                if self.print_to_stdout:
                    print(json.dumps(record, ensure_ascii=False), flush=True)

                yield record