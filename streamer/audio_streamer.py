"""
Modul 1 - Audio Streamer
-------------------------
Tento modul zajišťuje čtení zvukových dat a jejich rozdělení na malé bloky (chunky),
které může transkripční engine zpracovávat jeden po druhém.

Podporuje tři zdroje:
  - "mock"  → generuje umělý zvuk (sinusoida + šum), není vyžadován žádný hardware
  - "file"  → čte reálný .wav soubor z disku
  - "mic"   → zachytává zvuk z mikrofonu v reálném čase

Každý blok (chunk) je slovník (dict), který odpovídá požadovanému JSON schématu.
"""

import asyncio
import base64
import logging
import time
import uuid
from typing import AsyncIterator, Optional

import numpy as np

# Transkripční engine očekává 16 kHz mono zvuk
TARGET_SAMPLE_RATE = 16_000

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pomocná funkce: generování umělého zvuku pro testování
# ---------------------------------------------------------------------------

def generate_mock_audio(duration_seconds: float, is_silent: bool = False) -> np.ndarray:
    """
    Vytvoří umělý zvukový signál jako numpy float32 pole.
    Pokud je is_silent=True, vrátí nuly (ticho).
    V opačném případě vrátí jednoduchou sinusoidu s příměsí šumu.
    """
    num_samples = int(duration_seconds * TARGET_SAMPLE_RATE)

    if is_silent:
        return np.zeros(num_samples, dtype=np.float32)

    t = np.linspace(0, duration_seconds, num_samples, endpoint=False)
    # Tón 300 Hz — zní jako hluboký hlas
    signal = 0.4 * np.sin(2 * np.pi * 300 * t)
    # Přidání trochy šumu, aby to nevypadalo příliš čistě
    signal += 0.02 * np.random.randn(num_samples)
    return signal.astype(np.float32)


# ---------------------------------------------------------------------------
# Pomocná funkce: normalizace zvuku na 16 kHz mono int16
# ---------------------------------------------------------------------------

def normalize_audio(samples: np.ndarray, source_rate: int, source_channels: int) -> np.ndarray:
    """
    Převede jakýkoli zvuk na 16 kHz mono signed 16-bit PCM.
    Kroky:
      1. Smíchání sterea na mono zprůměrováním obou kanálů
      2. Převzorkování na 16 kHz pomocí lineární interpolace
      3. Oříznutí hodnot na [-1, 1] a převod na int16
    """
    # Krok 1: stereo → mono
    if source_channels == 2:
        # samples je prokládané [L, R, L, R, ...], změníme na (N, 2) a zprůměrujeme
        samples = samples.reshape(-1, 2).mean(axis=1)

    # Krok 2: převzorkování na TARGET_SAMPLE_RATE, pokud je potřeba
    if source_rate != TARGET_SAMPLE_RATE:
        original_duration = len(samples) / source_rate
        num_target_samples = int(original_duration * TARGET_SAMPLE_RATE)
        old_x = np.linspace(0, 1, len(samples))
        new_x = np.linspace(0, 1, num_target_samples)
        samples = np.interp(new_x, old_x, samples).astype(np.float32)

    # Krok 3: oříznutí (clip) a převod na int16
    samples = np.clip(samples, -1.0, 1.0)
    return (samples * 32767).astype(np.int16)


# ---------------------------------------------------------------------------
# Pomocná funkce: detekce ticha kontrolou energie signálu (RMS)
# ---------------------------------------------------------------------------

def is_silent(samples_int16: np.ndarray, rms_threshold: int = 400) -> bool:
    """
    Vrátí True, pokud je zvukový blok v podstatě tichý.
    Vypočítáme RMS (kvadratický průměr) energie — nízká hodnota znamená ticho.
    """
    rms = np.sqrt(np.mean(samples_int16.astype(np.float32) ** 2))
    return float(rms) < rms_threshold


# ---------------------------------------------------------------------------
# Pomocná funkce: kódování raw PCM bajtů do base64 řetězce
# ---------------------------------------------------------------------------

def encode_audio_to_base64(samples_int16: np.ndarray) -> str:
    """Převede int16 numpy pole → syrové bajty → base64 řetězec."""
    return base64.b64encode(samples_int16.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Pomocná funkce: sestavení slovníku bloku podle JSON schématu
# ---------------------------------------------------------------------------

def build_chunk(
    session_id: str,
    samples_int16: np.ndarray,
    timestamp_start: float,
) -> dict:
    """
    Sestaví slovník bloku (chunk), který odpovídá schématu specifikace:
    {
        chunk_id, session_id, timestamp_start, timestamp_end,
        sample_rate, duration_ms, audio_data
    }
    """
    duration_ms = int(len(samples_int16) / TARGET_SAMPLE_RATE * 1000)
    timestamp_end = timestamp_start + duration_ms / 1000.0

    return {
        "chunk_id": str(uuid.uuid4()),
        "session_id": session_id,
        "timestamp_start": round(timestamp_start, 3),
        "timestamp_end": round(timestamp_end, 3),
        "sample_rate": TARGET_SAMPLE_RATE,
        "duration_ms": duration_ms,
        "audio_data": encode_audio_to_base64(samples_int16),
    }


# ---------------------------------------------------------------------------
# Hlavní třída: AudioStreamer
# ---------------------------------------------------------------------------

class AudioStreamer:
    """
    Produkuje zvukové bloky jako asynchronní iterátor.

    Parametry:
        session_id       - unikátní ID pro tuto nahrávací relaci
        chunk_duration_s - jak dlouhý má být každý blok (1–3 sekundy)
        overlap_s         - jak velký má být překryv mezi po sobě jdoucími bloky
        source           - "mock", "file", nebo "mic"
        file_path        - cesta k .wav souboru (vyžadováno pouze pro source="file")
        num_mock_chunks  - kolik bloků vygenerovat (pouze pro source="mock")
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        chunk_duration_s: float = 2.0,
        overlap_s: float = 0.2,
        source: str = "mock",
        file_path: Optional[str] = None,
        num_mock_chunks: int = 8,
    ):
        self.session_id = session_id or str(uuid.uuid4())
        self.chunk_duration_s = chunk_duration_s
        self.overlap_s = overlap_s
        self.source = source
        self.file_path = file_path
        self.num_mock_chunks = num_mock_chunks

    async def stream(self) -> AsyncIterator[dict]:
        """
        Hlavní vstupní bod. Generuje slovníky zvukových bloků připravené pro transkripci.
        Zpracovává ticho (přeskakuje tiché bloky) a přerušení streamu.
        """
        logger.info("Spouštím stream | relace=%s zdroj=%s", self.session_id, self.source)

        try:
            if self.source == "mock":
                async for chunk in self._stream_mock():
                    yield chunk
            elif self.source == "file":
                async for chunk in self._stream_file():
                    yield chunk
            elif self.source == "mic":
                async for chunk in self._stream_mic():
                    yield chunk
            else:
                raise ValueError(f"Neznámý zdroj '{self.source}'. Použijte: mock, file, nebo mic")
        except asyncio.CancelledError:
            logger.info("Stream byl zrušen — ukončuji čistě.")
        except Exception as e:
            logger.error("Chyba streamu: %s", e)
            raise

    # --- Mock zdroj ---

    async def _stream_mock(self) -> AsyncIterator[dict]:
        """Generuje syntetické zvukové bloky. Ideální pro testování bez mikrofonu či souboru."""
        session_start = time.time()

        for i in range(self.num_mock_chunks):
            # Nastavíme ~10 % bloků jako tiché pro otestování detekce ticha
            make_silent = (i % 10 == 0)
            raw_samples = generate_mock_audio(self.chunk_duration_s, is_silent=make_silent)
            samples_int16 = normalize_audio(raw_samples, TARGET_SAMPLE_RATE, 1)

            if is_silent(samples_int16):
                logger.debug("Přeskakuji tichý mock blok č. %d", i)
                # Vrátíme řízení event loopu i při přeskočení
                await asyncio.sleep(0)
                continue

            # Výpočet časové značky na základě kroku (trvání mínus překryv)
            stride = self.chunk_duration_s - self.overlap_s
            timestamp_start = session_start + i * stride

            chunk = build_chunk(self.session_id, samples_int16, timestamp_start)
            logger.debug("Generuji mock blok č. %d (chunk_id=%s)", i, chunk["chunk_id"])
            yield chunk
            await asyncio.sleep(0)  # dáme event loopu šanci spustit jiné úlohy

    # --- Souborový zdroj ---

    async def _stream_file(self) -> AsyncIterator[dict]:
        """Čte zvukový soubor (podporovaný soundfile) a dělí jej na bloky."""
        if not self.file_path:
            raise ValueError("file_path je vyžadován, pokud je zdroj='file'")

        try:
            import soundfile as sf
        except ImportError:
            raise RuntimeError("Nainstalujte prosím soundfile: pip install soundfile")

        loop = asyncio.get_running_loop()
        # Čtení souboru ve vlákně, abychom neblokovali event loop
        data, sample_rate = await loop.run_in_executor(None, sf.read, self.file_path)

        # soundfile vrací tvar (samples,) pro mono nebo (samples, channels) pro stereo
        if data.ndim == 1:
            channels = 1
        else:
            channels = data.shape[1]
            data = data.flatten()  # srovnáme pro normalizátor

        samples_per_chunk = int(self.chunk_duration_s * sample_rate)
        stride_samples = int((self.chunk_duration_s - self.overlap_s) * sample_rate)
        session_start = time.time()
        chunk_index = 0

        pos = 0
        while pos < len(data):
            raw_chunk = data[pos : pos + samples_per_chunk].astype(np.float32)

            # Doplníme poslední blok tichem, pokud je kratší, než se očekává
            if len(raw_chunk) < samples_per_chunk:
                padding = np.zeros(samples_per_chunk - len(raw_chunk), dtype=np.float32)
                raw_chunk = np.concatenate([raw_chunk, padding])

            samples_int16 = normalize_audio(raw_chunk, sample_rate, channels)

            if is_silent(samples_int16):
                logger.debug("Přeskakuji tichý blok souboru na pozici %d", pos)
                pos += stride_samples
                chunk_index += 1
                await asyncio.sleep(0)
                continue

            timestamp_start = session_start + chunk_index * (self.chunk_duration_s - self.overlap_s)
            chunk = build_chunk(self.session_id, samples_int16, timestamp_start)
            yield chunk

            pos += stride_samples
            chunk_index += 1
            await asyncio.sleep(0)

    # --- Mikrofonní zdroj ---

    async def _stream_mic(self) -> AsyncIterator[dict]:
        """Zachytává zvuk z výchozího mikrofonu pomocí PyAudio."""
        try:
            import pyaudio
        except ImportError:
            raise RuntimeError("Nainstalujte prosím pyaudio: pip install pyaudio")

        pa = pyaudio.PyAudio()
        frames_per_read = int(self.chunk_duration_s * TARGET_SAMPLE_RATE)
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=TARGET_SAMPLE_RATE,
            input=True,
            frames_per_buffer=frames_per_read,
        )
        logger.info("Mikrofon otevřen. Stiskněte Ctrl+C pro zastavení.")

        session_start = time.time()
        chunk_index = 0

        try:
            while True:
                loop = asyncio.get_running_loop()
                # Čtení zvuku ve vlákně, aby nedošlo k blokování
                raw_bytes = await loop.run_in_executor(
                    None, stream.read, frames_per_read, False
                )
                samples_int16 = np.frombuffer(raw_bytes, dtype=np.int16)

                if is_silent(samples_int16):
                    logger.debug("Přeskakuji tichý blok z mikrofonu")
                    chunk_index += 1
                    continue

                timestamp_start = session_start + chunk_index * (self.chunk_duration_s - self.overlap_s)
                chunk = build_chunk(self.session_id, samples_int16, timestamp_start)
                yield chunk
                chunk_index += 1

        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()
            logger.info("Mikrofon uzavřen.")