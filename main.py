"""
main.py — Pipeline Entry Point
--------------------------------
Wires together all three modules and runs them as a streaming chain:

    AudioStreamer → TranscriptionEngine → ConversationClassifier

Run with:
    python main.py                          # mock audio, no API key needed
    python main.py --source file --file-path my_audio.wav
    python main.py --source mic
    python main.py --chunks 15 --chunk-duration 2.5

Environment variables (set in .env file):
    OPENAI_API_KEY      → enables real Whisper API + LLM classification
    WHISPER_BACKEND     → mock | openai_api | local  (default: mock)
    CLASSIFIER_BACKEND  → auto | heuristic           (default: auto)
    WHISPER_MODEL       → base | small | medium | large (for local backend)
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

# Load environment variables from .env file if it exists
from dotenv import load_dotenv
load_dotenv()

# Set up logging so we can see what's happening
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Import our three modules
from streamer.audio_streamer import AudioStreamer
from transcription.engine import TranscriptionEngine
from classifier.classifier import ConversationClassifier


async def run_pipeline(args: argparse.Namespace):
    """
    Runs the full audio → transcription → classification pipeline.
    """
    session_id = f"session-{os.urandom(4).hex()}"
    logger.info("=" * 50)
    logger.info("FutuGen Audio Pipeline")
    logger.info("Session ID : %s", session_id)
    logger.info("Source     : %s", args.source)
    logger.info("Whisper    : %s", os.getenv("WHISPER_BACKEND", "mock"))
    logger.info("=" * 50)

    # --- Module 1: Set up the audio streamer ---
    streamer = AudioStreamer(
        session_id=session_id,
        chunk_duration_s=args.chunk_duration,
        overlap_s=args.overlap,
        source=args.source,
        file_path=args.file_path,
        num_mock_chunks=args.chunks,
    )

    # --- Module 2: Set up the transcription engine ---
    engine = TranscriptionEngine(
        output_file=args.output_jsonl,
        print_to_stdout=not args.quiet,
    )

    # --- Module 3: Set up the classifier ---
    classifier = ConversationClassifier()

    # --- Run the pipeline ---
    all_records = []

    logger.info("Processing audio...")
    async for record in engine.process(streamer.stream()):
        all_records.append(record)
        classifier.add_record(record)

        # Bonus: incremental classification — classify after every 3 records
        if args.incremental and len(all_records) % 3 == 0:
            live_result = await classifier.classify(session_id)
            logger.info(
                "[Incremental] classification=%s confidence=%.2f",
                live_result["classification"],
                live_result["confidence"],
            )

    logger.info("Transcription done. Got %d records total.", len(all_records))

    if not all_records:
        logger.warning("No records were produced. Check your audio source.")
        return

    # --- Final classification ---
    logger.info("Running final classification...")
    final_result = await classifier.classify(session_id)

    # Save the classification result
    output_path = Path(args.output_classification)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(final_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Print the result nicely
    print("\n" + "=" * 50)
    print("FINAL CLASSIFICATION RESULT")
    print("=" * 50)
    print(json.dumps(final_result, ensure_ascii=False, indent=2))
    print("=" * 50)
    logger.info("Classification saved to: %s", args.output_classification)
    logger.info("Transcriptions saved to: %s", args.output_jsonl)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FutuGen Audio Pipeline — stream, transcribe, and classify conversations"
    )
    parser.add_argument(
        "--source",
        choices=["mock", "file", "mic"],
        default="mock",
        help="Audio source (default: mock)",
    )
    parser.add_argument(
        "--file-path",
        default=None,
        help="Path to audio file (required when --source=file)",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        default=8,
        help="Number of mock chunks to generate (default: 8)",
    )
    parser.add_argument(
        "--chunk-duration",
        type=float,
        default=2.0,
        help="Length of each chunk in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.2,
        help="Overlap between chunks in seconds (default: 0.2)",
    )
    parser.add_argument(
        "--output-jsonl",
        default="output/transcriptions.jsonl",
        help="Path for transcription output file (default: output/transcriptions.jsonl)",
    )
    parser.add_argument(
        "--output-classification",
        default="output/classification.json",
        help="Path for classification output file (default: output/classification.json)",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Enable incremental classification updates during the session",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Don't print each transcription record to stdout",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(run_pipeline(args))
    except KeyboardInterrupt:
        print("\nStopped by user.")
        sys.exit(0)
