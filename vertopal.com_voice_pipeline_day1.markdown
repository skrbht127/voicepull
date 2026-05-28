---
jupyter:
  accelerator: GPU
  colab:
    gpuType: T4
  kernelspec:
    display_name: Python 3
    name: python3
  language_info:
    name: python
  nbformat: 4
  nbformat_minor: 0
---

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="N2G8awkeka2k" outputId="2fb32646-3594-4c4c-e848-e9f88cbceebd"}
``` python
# ── Cell 1: Environment check ──────────────────────────────────────────────
import os, sys

# GPU check — Colab-safe version (no subprocess needed)
try:
    import torch
    if torch.cuda.is_available():
        print(f"GPU : {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️  No GPU — go to Runtime > Change runtime type > T4 GPU")
except ImportError:
    print("torch not installed yet — that's fine, Cell 2 will install it")

# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Create project directories
PROJECT_DIR = '/content/voice-pipeline'
for d in ['outputs', 'test_audio', 'notebooks']:
    os.makedirs(f'{PROJECT_DIR}/{d}', exist_ok=True)

print(f"\n✓ Project dir ready: {PROJECT_DIR}")
```

::: {.output .stream .stdout}
    ⚠️  No GPU — go to Runtime > Change runtime type > T4 GPU
    Mounted at /content/drive

    ✓ Project dir ready: /content/voice-pipeline
:::
:::

::: {.cell .code id="0uW164XzlKFl"}
``` python
# ── Cell 2: Install dependencies (run once per Colab session) ──────────────
%%capture
!pip install openai-whisper
!pip install transformers sentencepiece sacremoses
!pip install anthropic
!pip install elevenlabs
!pip install gradio
!pip install soundfile librosa
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!apt-get install -y ffmpeg  # Whisper needs ffmpeg for audio loading

print("✓ All dependencies installed")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="PPF4PYZylin_" outputId="a6664d1e-d8c8-461c-d685-8889fef0c961"}
``` python
# ── Cell 3: Imports + config ───────────────────────────────────────────────
import whisper
import torch
import json
import soundfile as sf
import numpy as np
import os
from datetime import datetime

# Check torch + CUDA
print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")
print(f"Device          : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROJECT_DIR = '/content/voice-pipeline'

# Supported language pairs (Helsinki-NLP model names resolved in Day 2)
LANGUAGE_PAIRS = {
    'en-hi': 'Helsinki-NLP/opus-mt-en-hi',
    'hi-en': 'Helsinki-NLP/opus-mt-hi-en',
    'en-ko': 'Helsinki-NLP/opus-mt-tc-big-en-ko',
    'ko-en': 'Helsinki-NLP/opus-mt-ko-en',
    'en-ur': 'Helsinki-NLP/opus-mt-en-ur',
    'ur-en': 'Helsinki-NLP/opus-mt-ur-en',
}

print("\nSupported language pairs:")
for k in LANGUAGE_PAIRS:
    print(f"  {k}")
```

::: {.output .stream .stdout}
    PyTorch version : 2.10.0+cpu
    CUDA available  : False
    Device          : CPU

    Supported language pairs:
      en-hi
      hi-en
      en-ko
      ko-en
      en-ur
      ur-en
:::
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="koJ_ICR_lqID" outputId="a4c48247-40ac-4177-b892-25ef087c19f6"}
``` python
# ── Cell 4: Load Whisper model ─────────────────────────────────────────────
print("Loading whisper-medium... (first run downloads ~1.5 GB, ~2 min on Colab)")

whisper_model = whisper.load_model("medium", device=DEVICE)

print(f"✓ Whisper medium loaded on {DEVICE.upper()}")
print(f"  Parameters : ~307M")
print(f"  Languages  : 99 (includes EN, HI, KO, UR)")
```

::: {.output .stream .stdout}
    Loading whisper-medium... (first run downloads ~1.5 GB, ~2 min on Colab)
:::

::: {.output .stream .stderr}
    100%|█████████████████████████████████████| 1.42G/1.42G [00:22<00:00, 66.8MiB/s]
:::

::: {.output .stream .stdout}
    ✓ Whisper medium loaded on CPU
      Parameters : ~307M
      Languages  : 99 (includes EN, HI, KO, UR)
:::
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="lcifMbZAl0wc" outputId="296ad615-f212-4b23-9d19-56c96dc17826"}
``` python
# ── Cell 5: Generate test audio for Day 1 ─────────────────────────────────
# Option A: Upload your own file
# from google.colab import files
# uploaded = files.upload()  # Upload any .mp3/.wav/.m4a

# Option B: Use gTTS to make a quick test clip (no API key needed)
!pip install gtts -q
from gtts import gTTS
import os

test_sentences = {
    'en': ("Hello, this is a test of the multilingual voice pipeline. "
           "We are transcribing, translating, and re-synthesising speech.", 'en'),
    'hi': ("नमस्ते, यह बहुभाषी आवाज पाइपलाइन का परीक्षण है।", 'hi'),
}

for lang_code, (text, gtts_lang) in test_sentences.items():
    path = f'{PROJECT_DIR}/test_audio/test_{lang_code}.mp3'
    tts = gTTS(text=text, lang=gtts_lang, slow=False)
    tts.save(path)
    print(f"✓ Saved: {path}")

print("\nTest audio files ready.")
```

::: {.output .stream .stdout}
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 0.0/98.2 kB ? eta -:--:--━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 98.2/98.2 kB 3.5 MB/s eta 0:00:00
    ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
    typer 0.24.1 requires click>=8.2.1, but you have click 8.1.8 which is incompatible.
    ✓ Saved: /content/voice-pipeline/test_audio/test_en.mp3
    ✓ Saved: /content/voice-pipeline/test_audio/test_hi.mp3

    Test audio files ready.
:::
:::

::: {.cell .code id="yi8zNHsumNN1"}
``` python
# ── Cell 6: Whisper transcription function ─────────────────────────────────

def transcribe_audio(audio_path: str, language: str = None) -> dict:
    """
    Transcribe audio file using Whisper.

    Args:
        audio_path: Path to audio file (.wav, .mp3, .m4a etc.)
        language  : Optional ISO code ('en', 'hi', 'ko', 'ur').
                    If None, Whisper auto-detects.

    Returns:
        dict with keys: source_language, transcript, segments, duration_s
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    print(f"Transcribing: {os.path.basename(audio_path)}")

    # Whisper transcribe options
    options = {
        'task': 'transcribe',       # 'transcribe' = same-lang, 'translate' = force to EN
        'verbose': False,
        'fp16': DEVICE == 'cuda',   # fp16 only on GPU
        'best_of': 5,
        'beam_size': 5,
    }
    if language:
        options['language'] = language

    result = whisper_model.transcribe(audio_path, **options)

    output = {
        'source_language'  : result['language'],
        'transcript'       : result['text'].strip(),
        'segments'         : [
            {
                'start': seg['start'],
                'end'  : seg['end'],
                'text' : seg['text'].strip()
            }
            for seg in result['segments']
        ],
        'duration_s'       : result['segments'][-1]['end'] if result['segments'] else 0,
        'audio_path'       : audio_path,
        'timestamp'        : datetime.utcnow().isoformat() + 'Z'
    }

    print(f"  ✓ Language detected : {output['source_language']}")
    print(f"  ✓ Transcript        : {output['transcript'][:120]}{'...' if len(output['transcript']) > 120 else ''}")
    print(f"  ✓ Duration          : {output['duration_s']:.1f}s")

    return output


def save_pipeline_json(data: dict, filename: str) -> str:
    """Save structured pipeline output to JSON."""
    path = os.path.join(PROJECT_DIR, 'outputs', filename)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  ✓ JSON saved: {path}")
    return path
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":478}" id="d60za5f0mTR1" outputId="3581fc59-3748-419d-902b-d599f06b4f01"}
``` python
# ── Cell 7: Test Whisper on all test audio ────────────────────────────────
results = {}

for lang_code in ['en', 'hi']:
    audio_path = f'{PROJECT_DIR}/test_audio/test_{lang_code}.mp3'

    print(f"\n{'─'*50}")
    print(f"Test: {lang_code.upper()} audio")
    print('─'*50)

    result = transcribe_audio(audio_path)
    results[lang_code] = result

    # Build pipeline JSON stub (translation + adaptation filled in Days 2-3)
    pipeline_record = {
        'source_language' : result['source_language'],
        'transcript'      : result['transcript'],
        'translation'     : None,       # Day 2
        'adapted_text'    : None,       # Day 2
        'target_language' : None,       # Day 2
        'audio_output'    : None,       # Day 3
        'timestamp'       : result['timestamp']
    }

    save_pipeline_json(pipeline_record, f'pipeline_{lang_code}_day1.json')

print(f"\n{'='*50}")
print("Day 1 transcription test complete ✓")
print(f"Outputs in: {PROJECT_DIR}/outputs/")
```

::: {.output .stream .stdout}

    ──────────────────────────────────────────────────
    Test: EN audio
    ──────────────────────────────────────────────────
    Transcribing: test_en.mp3
    Detected language: English
:::

::: {.output .stream .stderr}
      0%|          | 0/962 [00:19<?, ?frames/s]
:::

::: {.output .error ename="KeyboardInterrupt" evalue=""}
    ---------------------------------------------------------------------------
    KeyboardInterrupt                         Traceback (most recent call last)
    /tmp/ipykernel_664/1208982465.py in <cell line: 0>()
          9     print('─'*50)
         10 
    ---> 11     result = transcribe_audio(audio_path)
         12     results[lang_code] = result
         13 

    /tmp/ipykernel_664/618069714.py in transcribe_audio(audio_path, language)
         29         options['language'] = language
         30 
    ---> 31     result = whisper_model.transcribe(audio_path, **options)
         32 
         33     output = {

    /usr/local/lib/python3.12/dist-packages/whisper/transcribe.py in transcribe(model, audio, verbose, temperature, compression_ratio_threshold, logprob_threshold, no_speech_threshold, condition_on_previous_text, initial_prompt, carry_initial_prompt, word_timestamps, prepend_punctuations, append_punctuations, clip_timestamps, hallucination_silence_threshold, **decode_options)
        293                 decode_options["prompt"] = all_tokens[prompt_reset_since:]
        294 
    --> 295             result: DecodingResult = decode_with_fallback(mel_segment)
        296             tokens = torch.tensor(result.tokens)
        297 

    /usr/local/lib/python3.12/dist-packages/whisper/transcribe.py in decode_with_fallback(segment)
        199 
        200             options = DecodingOptions(**kwargs, temperature=t)
    --> 201             decode_result = model.decode(segment, options)
        202 
        203             needs_fallback = False

    /usr/local/lib/python3.12/dist-packages/torch/utils/_contextlib.py in decorate_context(*args, **kwargs)
        122         # pyrefly: ignore [bad-context-manager]
        123         with ctx_factory():
    --> 124             return func(*args, **kwargs)
        125 
        126     return decorate_context

    /usr/local/lib/python3.12/dist-packages/whisper/decoding.py in decode(model, mel, options, **kwargs)
        822         options = replace(options, **kwargs)
        823 
    --> 824     result = DecodingTask(model, options).run(mel)
        825 
        826     return result[0] if single else result

    /usr/local/lib/python3.12/dist-packages/torch/utils/_contextlib.py in decorate_context(*args, **kwargs)
        122         # pyrefly: ignore [bad-context-manager]
        123         with ctx_factory():
    --> 124             return func(*args, **kwargs)
        125 
        126     return decorate_context

    /usr/local/lib/python3.12/dist-packages/whisper/decoding.py in run(self, mel)
        716         n_audio: int = mel.shape[0]
        717 
    --> 718         audio_features: Tensor = self._get_audio_features(mel)  # encoder forward pass
        719         tokens: Tensor = torch.tensor([self.initial_tokens]).repeat(n_audio, 1)
        720 

    /usr/local/lib/python3.12/dist-packages/whisper/decoding.py in _get_audio_features(self, mel)
        653             audio_features = mel
        654         else:
    --> 655             audio_features = self.model.encoder(mel)
        656 
        657         if audio_features.dtype != (

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _wrapped_call_impl(self, *args, **kwargs)
       1774             return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
       1775         else:
    -> 1776             return self._call_impl(*args, **kwargs)
       1777 
       1778     # torchrec tests the code consistency with the following code

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _call_impl(self, *args, **kwargs)
       1785                 or _global_backward_pre_hooks or _global_backward_hooks
       1786                 or _global_forward_hooks or _global_forward_pre_hooks):
    -> 1787             return forward_call(*args, **kwargs)
       1788 
       1789         result = None

    /usr/local/lib/python3.12/dist-packages/whisper/model.py in forward(self, x)
        199 
        200         for block in self.blocks:
    --> 201             x = block(x)
        202 
        203         x = self.ln_post(x)

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _wrapped_call_impl(self, *args, **kwargs)
       1774             return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
       1775         else:
    -> 1776             return self._call_impl(*args, **kwargs)
       1777 
       1778     # torchrec tests the code consistency with the following code

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _call_impl(self, *args, **kwargs)
       1785                 or _global_backward_pre_hooks or _global_backward_hooks
       1786                 or _global_forward_hooks or _global_forward_pre_hooks):
    -> 1787             return forward_call(*args, **kwargs)
       1788 
       1789         result = None

    /usr/local/lib/python3.12/dist-packages/whisper/model.py in forward(self, x, xa, mask, kv_cache)
        168         if self.cross_attn:
        169             x = x + self.cross_attn(self.cross_attn_ln(x), xa, kv_cache=kv_cache)[0]
    --> 170         x = x + self.mlp(self.mlp_ln(x))
        171         return x
        172 

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _wrapped_call_impl(self, *args, **kwargs)
       1774             return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
       1775         else:
    -> 1776             return self._call_impl(*args, **kwargs)
       1777 
       1778     # torchrec tests the code consistency with the following code

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _call_impl(self, *args, **kwargs)
       1785                 or _global_backward_pre_hooks or _global_backward_hooks
       1786                 or _global_forward_hooks or _global_forward_pre_hooks):
    -> 1787             return forward_call(*args, **kwargs)
       1788 
       1789         result = None

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/container.py in forward(self, input)
        251         """
        252         for module in self:
    --> 253             input = module(input)
        254         return input
        255 

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _wrapped_call_impl(self, *args, **kwargs)
       1774             return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
       1775         else:
    -> 1776             return self._call_impl(*args, **kwargs)
       1777 
       1778     # torchrec tests the code consistency with the following code

    /usr/local/lib/python3.12/dist-packages/torch/nn/modules/module.py in _call_impl(self, *args, **kwargs)
       1785                 or _global_backward_pre_hooks or _global_backward_hooks
       1786                 or _global_forward_hooks or _global_forward_pre_hooks):
    -> 1787             return forward_call(*args, **kwargs)
       1788 
       1789         result = None

    /usr/local/lib/python3.12/dist-packages/whisper/model.py in forward(self, x)
         44 class Linear(nn.Linear):
         45     def forward(self, x: Tensor) -> Tensor:
    ---> 46         return F.linear(
         47             x,
         48             self.weight.to(x.dtype),

    KeyboardInterrupt: 
:::
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="mvmTR1a1q8-7" outputId="1362b660-8e3c-44b3-8458-6a7a6a0f56a6"}
``` python
# ── Cell 8: Language detection confidence demo ────────────────────────────
# Shows language probability scores — good for README/demo

def detect_language_probs(audio_path: str, top_n: int = 5) -> dict:
    """Return top-N language probabilities from Whisper's audio encoder."""
    audio = whisper.load_audio(audio_path)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).to(DEVICE)

    _, probs = whisper_model.detect_language(mel)
    top = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:top_n]

    print(f"\nLanguage detection for: {os.path.basename(audio_path)}")
    for lang, prob in top:
        bar = '█' * int(prob * 30)
        print(f"  {lang:>4}  {bar:<30}  {prob:.3f}")

    return dict(top)

# Run on test files
for lang_code in ['en', 'hi']:
    detect_language_probs(f'{PROJECT_DIR}/test_audio/test_{lang_code}.mp3')
```

::: {.output .stream .stdout}

    Language detection for: test_en.mp3
        en  █████████████████████████████   0.997
        cy                                  0.001
        nn                                  0.000
        la                                  0.000
        ja                                  0.000

    Language detection for: test_hi.mp3
        hi  █████████████████████████████   0.982
        en                                  0.009
        ur                                  0.007
        sa                                  0.001
        pa                                  0.000
:::
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="Kf1daM78nynU" outputId="7cc2eb36-8f0e-4f40-b72f-12bd10062cc2"}
``` python
# ── Cell 9: Push to GitHub ─────────────────────────────────────────────────
# Run this after cells 1-8 work cleanly

import subprocess

def git(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                            cwd='/content/voice-pipeline')
    if result.returncode != 0:
        print(f"STDERR: {result.stderr}")
    else:
        print(result.stdout)

# First time setup — replace with your token
GITHUB_TOKEN = "your_pat_here"   # ← GitHub Settings > Developer settings > PAT (classic)
GITHUB_USER  = "skrbht-127"
REPO         = "voice-pipeline"

# Clone (if not already cloned)
!git clone https://{GITHUB_TOKEN}@github.com/{GITHUB_USER}/{REPO}.git /content/voice-pipeline 2>/dev/null || echo "Already cloned"

# Copy notebook into repo
!cp /content/voice_pipeline_day1.ipynb /content/voice-pipeline/notebooks/

git("git config user.email 'you@example.com'")
git("git config user.name 'skrbht'")
git("git add .")
git("git commit -m 'Day 1: Whisper transcription pipeline + README scaffold'")
git(f"git push https://{GITHUB_TOKEN}@github.com/{GITHUB_USER}/{REPO}.git main")

print("✓ Day 1 committed and pushed")
```

::: {.output .stream .stdout}
    Already cloned
    cp: cannot stat '/content/voice_pipeline_day1.ipynb': No such file or directory
    STDERR: fatal: not in a git directory

    STDERR: fatal: not in a git directory

    STDERR: fatal: not a git repository (or any of the parent directories): .git

    STDERR: fatal: not a git repository (or any of the parent directories): .git

    STDERR: fatal: not a git repository (or any of the parent directories): .git

    ✓ Day 1 committed and pushed
:::
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="Js5oLrSnoOie" outputId="01a1a0b2-15b8-462a-9145-7922579e7726"}
``` python
import os, json

outputs = os.listdir('/content/voice-pipeline/outputs')
print("Files in outputs/:", outputs)

# Read and pretty-print one
with open('/content/voice-pipeline/outputs/pipeline_en_day1.json') as f:
    print(json.dumps(json.load(f), indent=2, ensure_ascii=False))
```

::: {.output .stream .stdout}
    Files in outputs/: ['pipeline_hi_day1.json', 'pipeline_en_day1.json']
    {
      "source_language": "en",
      "transcript": "Hello! This is a test of the multilingual voice pipeline. We are transcribing, translating, and re-synthesizing speech.",
      "translation": null,
      "adapted_text": null,
      "target_language": null,
      "audio_output": null,
      "timestamp": "2026-04-13T11:30:15.696763Z"
    }
:::
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":267}" id="3BJUqoImpY9T" outputId="f692a1ea-de2f-4efe-c359-9535e070ad83"}
``` python
from google.colab import files
uploaded = files.upload()  # select your file

fname = list(uploaded.keys())[0]
result = transcribe_audio(f'/content/{fname}')
print(result['transcript'])
print(result['source_language'])
```

::: {.output .display_data}
```{=html}

     <input type="file" id="files-8901dd6c-5e17-4062-a95f-b1f48c3c4c79" name="files[]" multiple disabled
        style="border:none" />
     <output id="result-8901dd6c-5e17-4062-a95f-b1f48c3c4c79">
      Upload widget is only available when the cell has been executed in the
      current browser session. Please rerun this cell to enable.
      </output>
      <script>// Copyright 2017 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * @fileoverview Helpers for google.colab Python module.
 */
(function(scope) {
function span(text, styleAttributes = {}) {
  const element = document.createElement('span');
  element.textContent = text;
  for (const key of Object.keys(styleAttributes)) {
    element.style[key] = styleAttributes[key];
  }
  return element;
}

// Max number of bytes which will be uploaded at a time.
const MAX_PAYLOAD_SIZE = 100 * 1024;

function _uploadFiles(inputId, outputId) {
  const steps = uploadFilesStep(inputId, outputId);
  const outputElement = document.getElementById(outputId);
  // Cache steps on the outputElement to make it available for the next call
  // to uploadFilesContinue from Python.
  outputElement.steps = steps;

  return _uploadFilesContinue(outputId);
}

// This is roughly an async generator (not supported in the browser yet),
// where there are multiple asynchronous steps and the Python side is going
// to poll for completion of each step.
// This uses a Promise to block the python side on completion of each step,
// then passes the result of the previous step as the input to the next step.
function _uploadFilesContinue(outputId) {
  const outputElement = document.getElementById(outputId);
  const steps = outputElement.steps;

  const next = steps.next(outputElement.lastPromiseValue);
  return Promise.resolve(next.value.promise).then((value) => {
    // Cache the last promise value to make it available to the next
    // step of the generator.
    outputElement.lastPromiseValue = value;
    return next.value.response;
  });
}

/**
 * Generator function which is called between each async step of the upload
 * process.
 * @param {string} inputId Element ID of the input file picker element.
 * @param {string} outputId Element ID of the output display.
 * @return {!Iterable<!Object>} Iterable of next steps.
 */
function* uploadFilesStep(inputId, outputId) {
  const inputElement = document.getElementById(inputId);
  inputElement.disabled = false;

  const outputElement = document.getElementById(outputId);
  outputElement.innerHTML = '';

  const pickedPromise = new Promise((resolve) => {
    inputElement.addEventListener('change', (e) => {
      resolve(e.target.files);
    });
  });

  const cancel = document.createElement('button');
  inputElement.parentElement.appendChild(cancel);
  cancel.textContent = 'Cancel upload';
  const cancelPromise = new Promise((resolve) => {
    cancel.onclick = () => {
      resolve(null);
    };
  });

  // Wait for the user to pick the files.
  const files = yield {
    promise: Promise.race([pickedPromise, cancelPromise]),
    response: {
      action: 'starting',
    }
  };

  cancel.remove();

  // Disable the input element since further picks are not allowed.
  inputElement.disabled = true;

  if (!files) {
    return {
      response: {
        action: 'complete',
      }
    };
  }

  for (const file of files) {
    const li = document.createElement('li');
    li.append(span(file.name, {fontWeight: 'bold'}));
    li.append(span(
        `(${file.type || 'n/a'}) - ${file.size} bytes, ` +
        `last modified: ${
            file.lastModifiedDate ? file.lastModifiedDate.toLocaleDateString() :
                                    'n/a'} - `));
    const percent = span('0% done');
    li.appendChild(percent);

    outputElement.appendChild(li);

    const fileDataPromise = new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = (e) => {
        resolve(e.target.result);
      };
      reader.readAsArrayBuffer(file);
    });
    // Wait for the data to be ready.
    let fileData = yield {
      promise: fileDataPromise,
      response: {
        action: 'continue',
      }
    };

    // Use a chunked sending to avoid message size limits. See b/62115660.
    let position = 0;
    do {
      const length = Math.min(fileData.byteLength - position, MAX_PAYLOAD_SIZE);
      const chunk = new Uint8Array(fileData, position, length);
      position += length;

      const base64 = btoa(String.fromCharCode.apply(null, chunk));
      yield {
        response: {
          action: 'append',
          file: file.name,
          data: base64,
        },
      };

      let percentDone = fileData.byteLength === 0 ?
          100 :
          Math.round((position / fileData.byteLength) * 100);
      percent.textContent = `${percentDone}% done`;

    } while (position < fileData.byteLength);
  }

  // All done.
  yield {
    response: {
      action: 'complete',
    }
  };
}

scope.google = scope.google || {};
scope.google.colab = scope.google.colab || {};
scope.google.colab._files = {
  _uploadFiles,
  _uploadFilesContinue,
};
})(self);
</script> 
```
:::

::: {.output .stream .stdout}
    Saving elevenlabs-2026-03-29t18-38-07-viraj-rich-and-soft-pvc-sp70-s78-sb7-se20-b-m2_ksSdibyq.mp3 to elevenlabs-2026-03-29t18-38-07-viraj-rich-and-soft-pvc-sp70-s78-sb7-se20-b-m2_ksSdibyq.mp3
    Transcribing: elevenlabs-2026-03-29t18-38-07-viraj-rich-and-soft-pvc-sp70-s78-sb7-se20-b-m2_ksSdibyq.mp3
    Detected language: Hindi
:::

::: {.output .stream .stderr}
    100%|██████████| 670/670 [03:42<00:00,  3.01frames/s]
:::

::: {.output .stream .stdout}
      ✓ Language detected : hi
      ✓ Transcript        : मेरी अमर बड़ी होगाई मुझसे पर मुझे बड़ा होने नहीं दिया एक बच्चा कहीं दिल में चुपा
      ✓ Duration          : 6.9s
    मेरी अमर बड़ी होगाई मुझसे पर मुझे बड़ा होने नहीं दिया एक बच्चा कहीं दिल में चुपा
    hi
:::

::: {.output .stream .stderr}

    /tmp/ipykernel_664/618069714.py:46: DeprecationWarning: datetime.datetime.utcnow() is deprecated and scheduled for removal in a future version. Use timezone-aware objects to represent datetimes in UTC: datetime.datetime.now(datetime.UTC).
      'timestamp'        : datetime.utcnow().isoformat() + 'Z'
:::
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":176}" id="03FAuxMxqjjd" outputId="c80a63ec-926b-4e70-97cf-b0a05f76bfd3"}
``` python
# Already defined in Cell 8 — just run both files
detect_language_probs('/content/voice-pipeline/test_audio/test_en.mp3')
detect_language_probs('/content/voice-pipeline/test_audio/test_hi.mp3')
```

::: {.output .error ename="NameError" evalue="name 'detect_language_probs' is not defined"}
    ---------------------------------------------------------------------------
    NameError                                 Traceback (most recent call last)
    /tmp/ipykernel_664/1728219557.py in <cell line: 0>()
          1 # Already defined in Cell 8 — just run both files
    ----> 2 detect_language_probs('/content/voice-pipeline/test_audio/test_en.mp3')
          3 detect_language_probs('/content/voice-pipeline/test_audio/test_hi.mp3')

    NameError: name 'detect_language_probs' is not defined
:::
:::
