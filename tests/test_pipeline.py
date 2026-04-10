"""
tests/test_pipeline.py
-----------------------
Unit testy pro FutuGen audio pipeline.

Pokrývá:
  1. JSON schéma AudioChunk
  2. Normalizaci zvuku a detekci ticha
  3. Mock výstup AudioStreamer
  4. JSON schéma TranscriptionRecord
  5. Logiku SpeakerDetector
  6. Chování ContextBuffer
  7. Mock odpovědi WhisperTranscriber
  8. TranscriptionEngine end-to-end (mock)
  9. Heuristický klasifikátor
  10. ConversationClassifier

Spuštění pomocí: pytest tests/ -v
"""

import asyncio
import base64
import json
import sys
import os
import uuid

import numpy as np
import pytest

# Ujistěte se, že Python najde naše moduly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from streamer.audio_streamer import (
    AudioStreamer,
    TARGET_SAMPLE_RATE,
    build_chunk,
    encode_audio_to_base64,
    generate_mock_audio,
    is_silent,
    normalize_audio,
)
from transcription.engine import (
    ContextBuffer,
    SpeakerDetector,
    TranscriptionEngine,
    WhisperTranscriber,
    _pcm_to_wav,
)
from classifier.classifier import (
    ConversationClassifier,
    classify_with_heuristics,
)


# ─────────────────────────────────────────────────────────────────────────────
# Pomocné funkce používané ve více testech
# ─────────────────────────────────────────────────────────────────────────────

def make_int16_samples(n: int = 16000, amplitude: float = 0.3) -> np.ndarray:
    """Vytvoří jednoduchý zvukový signál jako int16 numpy pole."""
    signal = amplitude * np.sin(np.linspace(0, 2 * np.pi * 10, n))
    return (signal * 32767).astype(np.int16)


def make_chunk(duration_ms: int = 2000, session_id: str = "test-session") -> dict:
    """Vytvoří platný slovník zvukového bloku (chunk)."""
    samples = make_int16_samples(int(TARGET_SAMPLE_RATE * duration_ms / 1000))
    return build_chunk(session_id, samples, timestamp_start=1000.0)


def make_record(
    text: str = "Ahoj světe",
    ts_start: float = 0.0,
    ts_end: float = 2.0,
    speaker: str = "SPEAKER_01",
    session_id: str = "test-session",
) -> dict:
    """Vytvoří platný slovník záznamu transkripce."""
    return {
        "record_id": str(uuid.uuid4()),
        "chunk_id": str(uuid.uuid4()),
        "session_id": session_id,
        "speaker_id": speaker,
        "text": text,
        "language": "cs",
        "timestamp_start": ts_start,
        "timestamp_end": ts_end,
        "confidence": 0.9,
        "words": [
            {"word": w, "start": i * 0.3, "end": (i + 1) * 0.3}
            for i, w in enumerate(text.split())
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. Schéma AudioChunk
# ─────────────────────────────────────────────────────────────────────────────

class TestAudioChunkSchema:
    def test_has_all_required_fields(self):
        """Slovník bloku musí mít přesně tato pole podle specifikace."""
        chunk = make_chunk()
        required_fields = {
            "chunk_id", "session_id", "timestamp_start", "timestamp_end",
            "sample_rate", "duration_ms", "audio_data",
        }
        assert set(chunk.keys()) == required_fields

    def test_chunk_id_is_valid_uuid(self):
        chunk = make_chunk()
        # Toto by nemělo vyvolat výjimku
        uuid.UUID(chunk["chunk_id"])

    def test_sample_rate_is_16000(self):
        chunk = make_chunk()
        assert chunk["sample_rate"] == 16_000

    def test_audio_data_is_valid_base64(self):
        chunk = make_chunk()
        decoded = base64.b64decode(chunk["audio_data"])
        assert len(decoded) > 0

    def test_timestamps_are_rounded(self):
        chunk = make_chunk()
        # Časové značky by měly mít maximálně 3 desetinná místa
        assert chunk["timestamp_start"] == round(chunk["timestamp_start"], 3)
        assert chunk["timestamp_end"] == round(chunk["timestamp_end"], 3)

    def test_timestamp_end_is_after_start(self):
        chunk = make_chunk()
        assert chunk["timestamp_end"] > chunk["timestamp_start"]

    def test_duration_ms_matches_timestamps(self):
        chunk = make_chunk(duration_ms=2000)
        expected_duration = (chunk["timestamp_end"] - chunk["timestamp_start"]) * 1000
        assert abs(chunk["duration_ms"] - expected_duration) < 10  # povolení tolerance 10 ms


# ─────────────────────────────────────────────────────────────────────────────
# 2. Normalizace zvuku
# ─────────────────────────────────────────────────────────────────────────────

class TestNormalization:
    def test_resample_48k_to_16k(self):
        """Vstup 48 kHz by měl být převzorkován na 16 kHz."""
        src = np.random.randn(48000).astype(np.float32)  # 1 sekunda při 48 kHz
        result = normalize_audio(src, source_rate=48000, source_channels=1)
        assert len(result) == TARGET_SAMPLE_RATE  # mělo by být 16000 vzorků

    def test_stereo_to_mono(self):
        """Stereo vstup by měl být smíchán na mono."""
        # 2 sekundy sterea při 16 kHz = 32000 prokládaných vzorků
        stereo = np.random.randn(32000).astype(np.float32)
        result = normalize_audio(stereo, source_rate=16000, source_channels=2)
        assert result.dtype == np.int16
        assert len(result) == 16000  # polovina vzorků po smíchání na mono

    def test_output_dtype_is_int16(self):
        src = np.random.randn(16000).astype(np.float32)
        result = normalize_audio(src, source_rate=16000, source_channels=1)
        assert result.dtype == np.int16

    def test_clipping_prevents_overflow(self):
        """Hodnoty výrazně nad 1.0 by měly být oříznuty, nikoli přetéct int16."""
        loud = np.ones(16000, dtype=np.float32) * 100.0
        result = normalize_audio(loud, source_rate=16000, source_channels=1)
        assert np.all(result <= 32767)
        assert np.all(result >= -32768)


class TestSilenceDetection:
    def test_zeros_are_silent(self):
        silent = np.zeros(16000, dtype=np.int16)
        assert is_silent(silent) is True

    def test_loud_signal_is_not_silent(self):
        loud = np.ones(16000, dtype=np.int16) * 10000
        assert is_silent(loud) is False

    def test_very_quiet_signal_is_silent(self):
        quiet = (np.random.randn(16000) * 10).astype(np.int16)  # RMS << 400
        assert is_silent(quiet) is True


# ─────────────────────────────────────────────────────────────────────────────
# 3. AudioStreamer mock
# ─────────────────────────────────────────────────────────────────────────────

class TestAudioStreamer:
    def test_mock_produces_chunks(self):
        """Streamer v režimu mock by měl vyprodukovat alespoň jeden blok."""
        streamer = AudioStreamer(num_mock_chunks=5)
        chunks = []

        async def collect():
            async for chunk in streamer.stream():
                chunks.append(chunk)

        asyncio.run(collect())
        assert len(chunks) > 0

    def test_all_chunks_have_correct_session_id(self):
        session_id = "moje-relace-123"
        streamer = AudioStreamer(session_id=session_id, num_mock_chunks=4)
        chunks = []

        async def collect():
            async for chunk in streamer.stream():
                chunks.append(chunk)

        asyncio.run(collect())
        for chunk in chunks:
            assert chunk["session_id"] == session_id

    def test_all_chunks_have_correct_sample_rate(self):
        streamer = AudioStreamer(num_mock_chunks=4)
        chunks = []

        async def collect():
            async for chunk in streamer.stream():
                chunks.append(chunk)

        asyncio.run(collect())
        for chunk in chunks:
            assert chunk["sample_rate"] == TARGET_SAMPLE_RATE

    def test_invalid_source_raises_error(self):
        streamer = AudioStreamer(source="neznamy_zdroj", num_mock_chunks=2)

        async def collect():
            async for _ in streamer.stream():
                pass

        with pytest.raises(ValueError, match="Neznámý zdroj"):
            asyncio.run(collect())


# ─────────────────────────────────────────────────────────────────────────────
# 4. Schéma TranscriptionRecord
# ─────────────────────────────────────────────────────────────────────────────

class TestTranscriptionRecordSchema:
    def test_has_all_required_fields(self):
        """Slovník záznamu musí přesně odpovídat schématu specifikace."""
        record = make_record()
        required_fields = {
            "record_id", "chunk_id", "session_id", "speaker_id",
            "text", "language", "timestamp_start", "timestamp_end",
            "confidence", "words",
        }
        assert set(record.keys()) == required_fields

    def test_record_id_is_valid_uuid(self):
        record = make_record()
        uuid.UUID(record["record_id"])

    def test_confidence_is_between_0_and_1(self):
        record = make_record()
        assert 0.0 <= record["confidence"] <= 1.0

    def test_words_is_a_list(self):
        record = make_record("Ahoj světe")
        assert isinstance(record["words"], list)

    def test_each_word_has_required_keys(self):
        record = make_record("Ahoj světe")
        for word_entry in record["words"]:
            assert "word" in word_entry
            assert "start" in word_entry
            assert "end" in word_entry


# ─────────────────────────────────────────────────────────────────────────────
# 5. Detektor mluvčího
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeakerDetector:
    def test_first_chunk_is_speaker_01(self):
        detector = SpeakerDetector()
        speaker = detector.get_speaker(chunk_start=0.0, chunk_end=2.0)
        assert speaker == "SPEAKER_01"

    def test_no_change_on_short_gap(self):
        """Krátká mezera (0,3 s) by měla zachovat stejného mluvčího."""
        detector = SpeakerDetector(gap_threshold_s=1.5)
        detector.get_speaker(0.0, 2.0)       # první blok končí v 2.0
        speaker = detector.get_speaker(2.3, 4.0)  # začíná v 2.3 — mezera je 0.3 s
        assert speaker == "SPEAKER_01"

    def test_change_on_long_gap(self):
        """Dlouhá mezera (2,5 s) by měla přepnout na mluvčího 02."""
        detector = SpeakerDetector(gap_threshold_s=1.5)
        detector.get_speaker(0.0, 2.0)
        speaker = detector.get_speaker(4.5, 6.5)  # mezera je 2.5 s > 1.5 s práh
        assert speaker == "SPEAKER_02"

    def test_switch_back_after_another_long_gap(self):
        """Po dvou dlouhých mezerách by se mělo přepnout zpět na mluvčího 01."""
        detector = SpeakerDetector(gap_threshold_s=1.0)
        detector.get_speaker(0.0, 1.0)
        detector.get_speaker(3.0, 4.0)   # přepnutí na 02
        speaker = detector.get_speaker(7.0, 8.0)  # přepnutí zpět na 01
        assert speaker == "SPEAKER_01"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Context buffer (sliding window)
# ─────────────────────────────────────────────────────────────────────────────

class TestContextBuffer:
    def test_empty_buffer_returns_empty_string(self):
        buffer = ContextBuffer(max_words=10)
        assert buffer.get_prompt() == ""

    def test_returns_last_n_words(self):
        buffer = ContextBuffer(max_words=3)
        buffer.add("jedna dva tři čtyři pět")
        prompt = buffer.get_prompt()
        # Mělo by zachovat pouze poslední 3 slova
        assert prompt == "tři čtyři pět"

    def test_add_multiple_times(self):
        buffer = ContextBuffer(max_words=5)
        buffer.add("ahoj světe")
        buffer.add("jak se máš")
        prompt = buffer.get_prompt()
        words = prompt.split()
        assert len(words) <= 5


# ─────────────────────────────────────────────────────────────────────────────
# 7. Whisper mock klient
# ─────────────────────────────────────────────────────────────────────────────

class TestWhisperMock:
    def test_mock_returns_all_required_fields(self):
        """Mock by měl vracet stejný tvar jako skutečný Whisper."""
        transcriber = WhisperTranscriber()
        result = transcriber._transcribe_mock()
        assert "text" in result
        assert "language" in result
        assert "confidence" in result
        assert "words" in result
        assert "model_used" in result

    def test_mock_confidence_is_in_valid_range(self):
        transcriber = WhisperTranscriber()
        for _ in range(20):
            result = transcriber._transcribe_mock()
            assert 0.0 <= result["confidence"] <= 1.0

    def test_mock_words_have_correct_format(self):
        transcriber = WhisperTranscriber()
        result = transcriber._transcribe_mock()
        for word_entry in result["words"]:
            assert "word" in word_entry
            assert "start" in word_entry
            assert "end" in word_entry
            assert word_entry["end"] >= word_entry["start"]

    def test_mock_text_is_not_empty(self):
        transcriber = WhisperTranscriber()
        result = transcriber._transcribe_mock()
        assert len(result["text"]) > 0


# ─────────────────────────────────────────────────────────────────────────────
# 8. Převod PCM na WAV
# ─────────────────────────────────────────────────────────────────────────────

class TestPCMToWAV:
    def test_wav_starts_with_riff_header(self):
        pcm = bytes(3200)
        wav = _pcm_to_wav(pcm, 16000)
        assert wav[:4] == b"RIFF"

    def test_wav_contains_wave_marker(self):
        pcm = bytes(3200)
        wav = _pcm_to_wav(pcm, 16000)
        assert wav[8:12] == b"WAVE"

    def test_wav_size_is_header_plus_data(self):
        pcm = bytes(6400)
        wav = _pcm_to_wav(pcm, 16000)
        assert len(wav) == 44 + len(pcm)  # 44bajtová WAV hlavička + data


# ─────────────────────────────────────────────────────────────────────────────
# 9. TranscriptionEngine (end-to-end s mockem)
# ─────────────────────────────────────────────────────────────────────────────

class TestTranscriptionEngine:
    def test_engine_yields_records(self, tmp_path):
        """Kompletní pipeline: mock streamer → engine → záznamy."""
        output = str(tmp_path / "test_vystup.jsonl")
        engine = TranscriptionEngine(output_file=output, print_to_stdout=False)

        async def run():
            streamer = AudioStreamer(num_mock_chunks=4)
            records = []
            async for record in engine.process(streamer.stream()):
                records.append(record)
            return records

        records = asyncio.run(run())
        assert len(records) > 0

    def test_records_are_written_to_jsonl(self, tmp_path):
        """Každý záznam by měl být jeden platný JSON řádek ve výstupním souboru."""
        output = str(tmp_path / "test_vystup.jsonl")
        engine = TranscriptionEngine(output_file=output, print_to_stdout=False)

        async def run():
            streamer = AudioStreamer(num_mock_chunks=4)
            async for _ in engine.process(streamer.stream()):
                pass

        asyncio.run(run())

        with open(output, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        assert len(lines) > 0
        for line in lines:
            obj = json.loads(line)  # nemělo by vyvolat chybu
            assert "record_id" in obj
            assert "text" in obj

    def test_each_record_has_a_speaker_id(self, tmp_path):
        output = str(tmp_path / "test_vystup.jsonl")
        engine = TranscriptionEngine(output_file=output, print_to_stdout=False)

        async def run():
            streamer = AudioStreamer(num_mock_chunks=4)
            records = []
            async for record in engine.process(streamer.stream()):
                records.append(record)
            return records

        records = asyncio.run(run())
        for record in records:
            assert record["speaker_id"] in ("SPEAKER_01", "SPEAKER_02")


# ─────────────────────────────────────────────────────────────────────────────
# 10. Heuristický klasifikátor
# ─────────────────────────────────────────────────────────────────────────────

class TestHeuristicClassifier:
    def test_detects_private_conversation(self):
        """Konverzace s osobními/lékařskými klíčovými slovy by měla být soukromá."""
        text = "[SPEAKER_01] Potřebujeme mluvit o vaší diagnóze. Je to osobní a důvěrné."
        result = classify_with_heuristics(text, [])
        assert result["classification"] == "private"
        assert result["confidence"] > 0.5

    def test_detects_topic_based_conversation(self):
        """Konverzace o meetingu/agendě by měla být tématická."""
        text = "[SPEAKER_01] Dnešní agenda schůzky pokrývá rozpočet projektu a plán implementace AI."
        result = classify_with_heuristics(text, [])
        assert result["classification"] == "topic_based"
        assert result["confidence"] > 0.5

    def test_positive_sentiment(self):
        text = "Toto je skvělý projekt s vynikajícími výsledky a úžasným zlepšením."
        result = classify_with_heuristics(text, [])
        assert result["sentiment"] == "positive"

    def test_negative_sentiment(self):
        text = "Vyskytl se vážný problém s chybami a selháním pipeline."
        result = classify_with_heuristics(text, [])
        assert result["sentiment"] == "negative"

    def test_topics_list_is_returned(self):
        text = "Agenda schůzky zahrnuje rozpočet projektu a strategii."
        result = classify_with_heuristics(text, [])
        assert isinstance(result["topics"], list)

    def test_dominant_topic_is_first_topic(self):
        text = "Dnešní agenda schůzky pokrývá rozpočet projektu."
        result = classify_with_heuristics(text, [])
        if result["topics"]:
            assert result["dominant_topic"] == result["topics"][0]

    def test_result_has_all_required_fields(self):
        """Výstup klasifikátoru musí odpovídat schématu specifikace."""
        text = "Pojďme probrat agendu schůzky a strategii projektu."
        result = classify_with_heuristics(text, [])
        required = {"classification", "confidence", "topics", "privacy_signals",
                    "dominant_topic", "sentiment", "model_used"}
        assert required.issubset(set(result.keys()))

    def test_confidence_is_in_valid_range(self):
        text = "Nějaký náhodný text pro testování."
        result = classify_with_heuristics(text, [])
        assert 0.0 <= result["confidence"] <= 1.0

    def test_classification_is_valid_value(self):
        text = "Pojďme si promluvit o projektu."
        result = classify_with_heuristics(text, [])
        assert result["classification"] in ("private", "topic_based")


# ─────────────────────────────────────────────────────────────────────────────
# 11. ConversationClassifier
# ─────────────────────────────────────────────────────────────────────────────

class TestConversationClassifier:
    def test_empty_session_returns_valid_result(self):
        """I bez záznamů by měl klasifikátor vrátit platný slovník."""
        classifier = ConversationClassifier()

        async def run():
            return await classifier.classify("prazdna-relace")

        result = asyncio.run(run())
        assert result["session_id"] == "prazdna-relace"
        assert result["classification"] in ("private", "topic_based")
        assert result["confidence"] == 0.0

    def test_classify_with_records_returns_valid_schema(self):
        """Se záznamy musí výstup odpovídat požadovanému JSON schématu."""
        classifier = ConversationClassifier()
        classifier.add_record(make_record("Agenda schůzky pokrývá rozpočet projektu a strategii."))
        classifier.add_record(make_record("Pojďme zkontrolovat nasazení pipeline pro novou verzi."))

        async def run():
            return await classifier.classify("test-relace")

        result = asyncio.run(run())

        required = {
            "session_id", "classification", "confidence", "topics",
            "privacy_signals", "dominant_topic", "sentiment",
            "participants_count", "total_duration_s", "model_used",
        }
        assert required == set(result.keys())
        assert result["classification"] in ("private", "topic_based")
        assert 0.0 <= result["confidence"] <= 1.0
        assert isinstance(result["topics"], list)
        assert result["sentiment"] in ("neutral", "positive", "negative")

    def test_participants_count_is_correct(self):
        """Měl by správně spočítat unikátní ID mluvčích."""
        classifier = ConversationClassifier()
        classifier.add_record(make_record("Ahoj", speaker="SPEAKER_01"))
        classifier.add_record(make_record("Zdravím", speaker="SPEAKER_02"))
        classifier.add_record(make_record("Jak se máš?", speaker="SPEAKER_01"))

        assert classifier._count_unique_speakers() == 2

    def test_total_duration_calculation(self):
        """Doba trvání by měla být od začátku prvního po konec posledního záznamu."""
        classifier = ConversationClassifier()
        classifier.add_record(make_record("Začátek", ts_start=10.0, ts_end=12.0))
        classifier.add_record(make_record("Střed", ts_start=12.5, ts_end=14.5))
        classifier.add_record(make_record("Konec", ts_start=15.0, ts_end=120.0))

        assert classifier._get_total_duration() == pytest.approx(110.0, abs=0.1)

    def test_full_text_includes_all_records(self):
        """Kombinovaný text by měl obsahovat slova ze všech přidaných záznamů."""
        classifier = ConversationClassifier()
        classifier.add_record(make_record("Ahoj světe"))
        classifier.add_record(make_record("Dobré ráno všem"))
        full_text = classifier._get_full_text()
        assert "Ahoj" in full_text
        assert "Dobré" in full_text