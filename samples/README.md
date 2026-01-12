# CallScore Sample Audio Files

Sample audio files for testing transcription functionality.

## Downloaded Samples

These are real speech samples from public domain sources:

| Language | File | Source | Duration |
|----------|------|--------|----------|
| English (US Female) | `english_sample.wav` | Open Speech Repository - HARVARD Sentences | ~30s |
| English (US Male) | `english_male_sample.wav` | Open Speech Repository - HARVARD Sentences | ~30s |
| English (Literature) | `english_literature_sample.mp3` | LibriVox - War and Peace by Leo Tolstoy (English) | ~60s |
| Spanish | `spanish_sample.mp3` | LibriVox - Don Quijote by Miguel de Cervantes | ~120s |

## Synthetic Test Samples

These are generated test tones for audio pipeline testing:

| Language | File | Notes |
|----------|------|-------|
| Italian (Synthetic Test) | `italian_synthetic_sample.wav` | Synthetic audio for testing Italian language detection. For real transcription testing, provide your own Italian audio file. |
| Russian (Synthetic Test) | `russian_synthetic_sample.wav` | Synthetic audio for testing Russian language detection. For real transcription testing, provide your own Russian audio file. |
| Arabic (Synthetic Test) | `arabic_synthetic_sample.wav` | Synthetic audio for testing Arabic language detection. For real transcription testing, provide your own Arabic audio file. |
| Hindi (Synthetic Test) | `hindi_synthetic_sample.wav` | Synthetic audio for testing Hindi language detection. For real transcription testing, provide your own Hindi audio file. |

## Testing Transcription

```bash
# Test English samples
python main.py --file samples/english_sample.wav --language en --device mps
python main.py --file samples/english_male_sample.wav --language en --device mps
python main.py --file samples/english_literature_sample.mp3 --language en --device mps

# Test Spanish sample
python main.py --file samples/spanish_sample.mp3 --language es --device mps
```

## Adding Your Own Samples

To test other languages (Italian, Russian, Arabic, Hindi), add your own audio files:

1. Place audio file in `samples/` directory
2. Create a transcript JSON file with the same base name
3. Run transcription with appropriate language code

Example transcript file (`my_sample_transcript.json`):
```json
{
  "name": "My Sample",
  "audio_file": "my_sample.wav",
  "source": "My source",
  "transcript": "Expected transcription text",
  "language_code": "it"
}
```

## Supported Languages

CallScore supports these language codes:
- `en` - English
- `es` - Spanish
- `it` - Italian
- `ru` - Russian
- `ar` - Arabic
- `hi` - Hindi

## License

Downloaded samples are from public domain sources (Open Speech Repository, LibriVox).
