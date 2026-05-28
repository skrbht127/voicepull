---
title: Multilingual Voice Synthesis Pipeline
emoji: 🎙️
colorFrom: purple
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# 🎙️ Multilingual Voice Synthesis Pipeline

> Transcribe → Translate → Culturally Adapt → Synthesize — across English, Hindi, Korean & Urdu.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://python.org)
[![Whisper](https://img.shields.io/badge/OpenAI-Whisper-412991?logo=openai&logoColor=white)](https://github.com/openai/whisper)
[![Anthropic](https://img.shields.io/badge/Claude-API-orange?logo=anthropic)](https://anthropic.com)
[![ElevenLabs](https://img.shields.io/badge/ElevenLabs-TTS-black)](https://elevenlabs.io)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-MarianMT-yellow?logo=huggingface)](https://huggingface.co/Helsinki-NLP)
[![Colab](https://img.shields.io/badge/Run%20on-Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com)

---

## What This Does

An end-to-end voice synthesis pipeline that takes audio in any supported language, transcribes it using OpenAI Whisper, translates it via Helsinki-NLP MarianMT models, culturally adapts the translation for natural speech using Claude API, and synthesizes high-quality audio output using ElevenLabs TTS.

**Built for:** AI-audio research, multilingual content production, voice localization.

---

## Pipeline Architecture

```
Input Audio (.mp3 / .wav / .m4a)
        │
        ▼
┌───────────────────┐
│   OpenAI Whisper  │  ← Transcription + Language Detection
│   (medium, 307M)  │     Supports 99 languages
└────────┬──────────┘
         │  transcript + detected language
         ▼
┌───────────────────┐
│  Helsinki-NLP     │  ← Neural Machine Translation
│  MarianMT         │     EN↔HI  |  EN↔KO  |  EN↔UR
└────────┬──────────┘
         │  raw translation
         ▼
┌───────────────────┐
│   Claude API      │  ← Cultural Adaptation for TTS
│   (Sonnet)        │     Fixes robotic phrasing, adds
│                   │     honorifics, naturalises flow
└────────┬──────────┘
         │  adapted text + TTS notes
         ▼
┌───────────────────┐
│   ElevenLabs      │  ← Speech Synthesis
│   Multilingual v2 │     44.1kHz, 128kbps MP3
└────────┬──────────┘
         │
         ▼
  Output Audio (.mp3)  +  Pipeline Record (.json)
```

---

## Supported Language Pairs

| Pair | Direction | Model |
|------|-----------|-------|
| English ↔ Hindi | Both | `Helsinki-NLP/opus-mt-en-hi` |
| English ↔ Korean | Both | `Helsinki-NLP/opus-mt-tc-big-en-ko` |
| English ↔ Urdu | Both | `Helsinki-NLP/opus-mt-en-ur` |

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Transcription | OpenAI Whisper `medium` |
| Translation | Helsinki-NLP MarianMT (HuggingFace Transformers) |
| Cultural Adaptation | Anthropic Claude API (`claude-sonnet-4`) |
| Speech Synthesis | ElevenLabs `eleven_multilingual_v2` |
| Runtime | Google Colab (T4 GPU) |
| Language | Python 3.10 |

---

## Repository Structure

```
voice-pipeline/
├── notebooks/
│   ├── voice_pipeline_01.ipynb     # Day 1: Whisper ASR + language detection
│   └── voice_pipeline_day2_day3.ipynb  # Day 2+3: Translation + Claude + TTS
├── outputs/
│   └── *.json                      # Pipeline records (transcript → audio metadata)
├── audio_output/
│   └── *.mp3                       # Synthesized audio outputs
├── test_audio/
│   └── *.mp3                       # Input test files
└── README.md
```

---

## Quickstart

### 1. Clone the repo
```bash
git clone https://github.com/skrbht-127/voice-pipeline.git
cd voice-pipeline
```

### 2. Run on Colab (recommended)
Open `notebooks/voice_pipeline_day2_day3.ipynb` in Google Colab with a T4 GPU runtime.

### 3. Set API keys
In Colab, use **Secrets** (🔑 icon in left sidebar) to store:
- `ANTHROPIC_API_KEY` — [console.anthropic.com](https://console.anthropic.com)
- `ELEVENLABS_API_KEY` — [elevenlabs.io](https://elevenlabs.io)

Then in the notebook:
```python
from google.colab import userdata
ANTHROPIC_API_KEY  = userdata.get('ANTHROPIC_API_KEY')
ELEVENLABS_API_KEY = userdata.get('ELEVENLABS_API_KEY')
```

### 4. Run the pipeline
```python
result = run_full_pipeline(
    audio_path  = 'your_audio.mp3',
    target_lang = 'hi',   # 'hi' | 'ko' | 'ur' | 'en'
    context     = 'podcast introduction'
)
```

---

## Sample Pipeline Output (JSON)

```json
{
  "source_language": "en",
  "transcript": "Welcome to the multilingual voice pipeline.",
  "target_language": "hi",
  "translation": "बहुभाषी आवाज पाइपलाइन में आपका स्वागत है।",
  "adapted_text": "बहुभाषी वॉइस पाइपलाइन में आपका हार्दिक स्वागत है।",
  "tts_notes": "Natural pause after 'पाइपलाइन', warm tone",
  "changes_made": ["Added 'हार्दिक' for warmer register", "Adjusted word order for spoken flow"],
  "audio_output": "audio_output/out_en_to_hi_142301.mp3",
  "timestamp": "2026-04-13T14:23:01Z"
}
```

---

## Key Design Decisions

**Why Claude for adaptation?** Machine translation produces grammatically correct but often unnatural output, especially for spoken synthesis. Claude adds cultural nuance — Hindi honorifics, Korean speech levels (존댓말), Urdu register — that MarianMT cannot.

**Why MarianMT over GPT-4 for translation?** Cost and latency. MarianMT runs locally on the Colab GPU with no API cost. Claude handles the harder cultural reasoning where it actually adds value.

**Why Whisper medium?** Best balance of accuracy vs. speed on a T4 GPU. Supports all four target languages natively. The `large` model adds marginal accuracy gains at 2x inference time.

---

## Roadmap

- [ ] Day 4: Gradio UI + HuggingFace Spaces deployment
- [ ] Batch processing for long-form audio (podcast episodes)
- [ ] Speaker diarisation (multi-speaker audio)
- [ ] Korean TTS voice fine-tuning
- [ ] Real-time streaming mode

---

## About

Built as a portfolio project targeting AI-audio research internships.  
Focus area: multilingual speech processing, LLM-assisted localization, voice synthesis.

**Author:** [@skrbht-127](https://github.com/skrbht-127)
