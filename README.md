# FutuGen — Audio Pipeline


Asynchronní 3-modulová pipeline pro zpracování zvuku v reálném čase, transkripci a klasifikaci konverzací.

## Architektura systému
Systém je navržen jako asynchronní řetězec (streaming chain), který zajišťuje neblokující I/O operace:

1.  **Modul 1: AudioStreamer** 
    * Podporuje zdroje: `mock`, `file` a `mic`.
    * [cite_start]Normalizace vstupu na **16kHz mono, 16-bit PCM**[cite: 16].
    * [cite_start]Implementace **VAD (Voice Activity Detection)** pro filtraci ticha a optimalizaci výkonu[cite: 18].

2.  **Modul 2: TranscriptionEngine** 
    * [cite_start]Integrace s **OpenAI Whisper** s využitím "sliding window" bufferu pro zachování kontextu[cite: 23, 26].
    * [cite_start]Výstup ve formátu **append-only .jsonl log** s word-level timestamps a identifikací mluvčích[cite: 24, 28].

3.  **Modul 3: Classifier** 
    * [cite_start]Rozlišuje mezi **soukromou konverzací** (citlivé/neformální) a **tématickou diskusí** (strukturovanou)[cite: 32].
    * [cite_start]Extrahuje sentiment, počet účastníků a dominantní témata[cite: 35].

##  Jak spustit (Windows PowerShell)

### 1. Nastavení prostředí
- powershell: 
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

2. Spuštění pipeline (Mock režim)Doporučeno pro ověření kompletní

 logiky:PowerShellpython main.py --source mock

3. Spuštění se souboremPowerShellpython main.py --source file --file-path test_audio.wav

4. Spuštění testůPowerShellpytest tests/test_pipeline.py

 Zvolený přístup a odůvodnění (Task 3)Pro úkol č. 3 jsem zvolil Přístup č. 2 (Klasické NLP / Heuristická pravidla) jako robustní základ:Trade-off: Zatímco LLM nabízí hlubší nuance, heuristický přístup zajišťuje 100% dostupnost, nulovou latenci API a ochranu soukromí (data neopouštějí lokální stroj).
 
 Diarizace: Implementoval jsem lehkou heuristiku založenou na detekci mezer v řeči, což je efektivní pro rozlišení typu konverzace v reálném čase. Známá omezení a technické poznámkyKompatibilita Python 3.14: Knihovna PyAudio (pro zdroj mic) vykazuje konflikt s bytecode v runtime Python 3.14 na Windows.
 
 Doporučení: Pro testování prosím použijte --source mock nebo --source file, které využívají soundfile a jsou nezávislé na C++ PortAudio. Validace54/54 Unit testů prošlo: Zahrnuje validaci schémat, normalizaci zvuku a logiku klasifikátoru.

 ![alt text](image.png)
 ![alt text](image-1.png)
 ![alt text](image-2.png)
 ![alt text](image-3.png)