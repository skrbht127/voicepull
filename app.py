"""
🎙️ Multilingual Voice Synthesis Pipeline
HuggingFace Spaces Deployment

Stack: Whisper → MarianMT → Groq/Llama → ElevenLabs
Author: skrbht (github.com/skrbht-127)
"""

import os
import json
import torch
import whisper
import gradio as gr
from datetime import datetime
from transformers import MarianMTModel, MarianTokenizer
from groq import Groq
from elevenlabs.client import ElevenLabs

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Keys from HuggingFace Space Secrets (set in Space Settings → Variables and Secrets)
GROQ_API_KEY       = os.environ.get("GROQ_API_KEY", "")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")

LANGUAGE_PAIRS = {
    "en-hi": "Helsinki-NLP/opus-mt-en-hi",
    "hi-en": "Helsinki-NLP/opus-mt-hi-en",
    "en-ko": "Helsinki-NLP/opus-mt-tc-big-en-ko",
    "ko-en": "Helsinki-NLP/opus-mt-ko-en",
    "en-ur": "Helsinki-NLP/opus-mt-en-ur",
    "ur-en": "Helsinki-NLP/opus-mt-ur-en",
}

LANG_NAMES = {"en": "English", "hi": "Hindi", "ko": "Korean", "ur": "Urdu"}
LANG_DISPLAY = {"Hindi": "hi", "Korean": "ko", "Urdu": "ur", "English": "en"}

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Model Loading (cached at startup) ─────────────────────────────────────────
print("Loading Whisper medium...")
whisper_model = whisper.load_model("medium", device=DEVICE)
print(f"✓ Whisper loaded on {DEVICE.upper()}")

_translation_cache = {}

def get_translation_model(src: str, tgt: str):
    pair = f"{src}-{tgt}"
    if pair not in LANGUAGE_PAIRS:
        raise ValueError(f"Unsupported language pair: {pair}")
    if pair not in _translation_cache:
        name = LANGUAGE_PAIRS[pair]
        print(f"Loading MarianMT: {name}")
        tok = MarianTokenizer.from_pretrained(name)
        mdl = MarianMTModel.from_pretrained(name).to(DEVICE)
        _translation_cache[pair] = (tok, mdl)
        print(f"✓ Loaded {pair}")
    return _translation_cache[pair]

# ── Pipeline Functions ─────────────────────────────────────────────────────────
def transcribe_audio(audio_path: str) -> dict:
    result = whisper_model.transcribe(
        audio_path,
        task="transcribe",
        verbose=False,
        fp16=(DEVICE == "cuda"),
        best_of=5,
        beam_size=5,
    )
    return {
        "source_language": result["language"],
        "transcript": result["text"].strip(),
        "duration_s": result["segments"][-1]["end"] if result["segments"] else 0,
    }


def translate_text(text: str, src: str, tgt: str) -> str:
    if src == tgt:
        return text
    tok, mdl = get_translation_model(src, tgt)
    inputs = tok(
        [text], return_tensors="pt", padding=True, truncation=True, max_length=512
    ).to(DEVICE)
    with torch.no_grad():
        ids = mdl.generate(**inputs, num_beams=4, max_length=512)
    return tok.decode(ids[0], skip_special_tokens=True)


def adapt_for_tts(text: str, target_lang: str) -> dict:
    lang = LANG_NAMES.get(target_lang, target_lang)
    groq_client = Groq(api_key=GROQ_API_KEY)

    prompt = f"""You are a localization expert preparing text for TTS synthesis.
Target language: {lang}

Text to adapt:
\"\"\"{text}\"\"\"

Make it sound natural when spoken aloud. Fix robotic phrasing. Add cultural nuance (honorifics, politeness, natural flow).

Respond ONLY with valid JSON, no markdown, no backticks:
{{
  "adapted_text": "<adapted text in {lang}>",
  "changes_made": ["<change 1>", "<change 2>"],
  "tts_notes": "<pronunciation or pacing notes>"
}}"""

    r = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000,
        temperature=0.3,
        response_format={"type": "json_object"},
    )
    raw = r.choices[0].message.content.strip()
    try:
        return json.loads(raw)
    except Exception:
        return {"adapted_text": text, "changes_made": [], "tts_notes": ""}


def synthesize_speech(text: str, target_lang: str, output_path: str) -> str:
    el = ElevenLabs(api_key=ELEVENLABS_API_KEY)
    audio = el.text_to_speech.convert(
        voice_id="EXAVITQu4vr4xnSDxMaL",
        text=text,
        model_id="eleven_multilingual_v2",
        output_format="mp3_44100_128",
        voice_settings={
            "stability": 0.6,
            "similarity_boost": 0.8,
            "style": 0.2,
            "use_speaker_boost": True,
        },
    )
    with open(output_path, "wb") as f:
        for chunk in audio:
            f.write(chunk)
    return output_path


# ── Main Pipeline ──────────────────────────────────────────────────────────────
def run_pipeline(audio_input, target_language_display):
    if audio_input is None:
        return None, "❌ No audio uploaded."

    target_lang = LANG_DISPLAY.get(target_language_display, "hi")
    ts = datetime.utcnow().strftime("%H%M%S")

    try:
        # 1. Transcribe
        print("[1/4] Transcribing...")
        t = transcribe_audio(audio_input)
        src = t["source_language"]
        print(f"  Detected: {src} | {t['transcript'][:60]}")

        # 2. Translate
        print(f"[2/4] Translating {src}→{target_lang}...")
        translated = translate_text(t["transcript"], src, target_lang)
        print(f"  {translated[:60]}")

        # 3. Claude/Groq adapt
        print("[3/4] Adapting for TTS...")
        adapted = adapt_for_tts(translated, target_lang)
        print(f"  {adapted['adapted_text'][:60]}")

        # 4. ElevenLabs TTS
        print("[4/4] Synthesizing...")
        out_path = os.path.join(OUTPUT_DIR, f"out_{src}_to_{target_lang}_{ts}.mp3")
        synthesize_speech(adapted["adapted_text"], target_lang, out_path)

        summary = f"""✅ Pipeline complete

🎤  Source language   :  {src.upper()}
📝  Transcript        :  {t['transcript'][:120]}

🌐  Target language   :  {target_language_display}
🔄  Translation       :  {translated[:120]}

✨  Adapted text      :  {adapted['adapted_text'][:120]}

🗒️  TTS notes        :  {adapted.get('tts_notes', '—')}
📋  Changes made      :  {', '.join(adapted.get('changes_made', [])) or '—'}
"""
        return out_path, summary

    except Exception as e:
        import traceback
        return None, f"❌ Error:\n{traceback.format_exc()}"


# ── Gradio UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(
    theme=gr.themes.Monochrome(),
    title="Multilingual Voice Synthesis Pipeline",
    css="""
    .gradio-container { max-width: 860px !important; margin: auto; }
    .title-block { text-align: center; padding: 24px 0 8px 0; }
    .title-block h1 { font-size: 1.8rem; font-weight: 700; letter-spacing: -0.02em; }
    .title-block p  { color: #888; font-size: 0.9rem; margin-top: 6px; }
    .arch-block     { font-family: monospace; font-size: 0.78rem;
                      background: #111; color: #aaa;
                      border-radius: 8px; padding: 12px 18px;
                      border: 1px solid #2a2a2a; }
    """
) as demo:

    gr.HTML("""
    <div class="title-block">
        <h1>🎙️ Multilingual Voice Synthesis Pipeline</h1>
        <p>Whisper &nbsp;→&nbsp; MarianMT &nbsp;→&nbsp; Llama 3.1 (Groq) &nbsp;→&nbsp; ElevenLabs</p>
    </div>
    """)

    gr.HTML("""
    <div class="arch-block">
    Input Audio → Whisper ASR → MarianMT Translation → Llama Adaptation → ElevenLabs TTS → Output Audio
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(any lang)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    (EN↔HI/KO/UR)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(cultural nuance)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    (multilingual v2)
    </div>
    """)

    gr.Markdown("&nbsp;")

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                type="filepath",
                label="Upload Audio (.mp3 / .wav / .m4a)",
            )
            target_lang = gr.Dropdown(
                choices=["Hindi", "Korean", "Urdu", "English"],
                value="Hindi",
                label="Target Language",
            )
            run_btn = gr.Button("▶  Run Pipeline", variant="primary", size="lg")

        with gr.Column(scale=1):
            audio_output = gr.Audio(label="Synthesized Output", type="filepath")
            summary_box  = gr.Textbox(
                label="Pipeline Summary",
                lines=14,
                interactive=False,
                placeholder="Output will appear here after processing..."
            )

    run_btn.click(
        fn      = run_pipeline,
        inputs  = [audio_input, target_lang],
        outputs = [audio_output, summary_box],
    )

    gr.Markdown("""
---
**Supported pairs:** EN↔HI &nbsp;|&nbsp; EN↔KO &nbsp;|&nbsp; EN↔UR  
**Built by:** [skrbht-127](https://github.com/skrbht-127) &nbsp;|&nbsp; 
[GitHub](https://github.com/skrbht-127/voice-pipeline)
""")

if __name__ == "__main__":
    demo.launch()
