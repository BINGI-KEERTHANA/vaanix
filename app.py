"""VaaniX - AI-Powered Indic Text-to-Speech Platform.

Uses the real VISWAM.AI model: viswamaicoe/vachik-spanda-telugu-callcentre-5M
"""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from pathlib import Path

import gradio as gr

from src.config import APP_NAME, APP_TAGLINE, DEFAULT_TEXT, MODEL_ID, MODEL_NAME
from src.tts_engine import get_engine, synthesize_to_wav


OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load model once at startup
STARTUP_ERROR = None
try:
    _engine = get_engine()
    MODEL_READY = True
except Exception as e:
    _engine = None
    MODEL_READY = False
    STARTUP_ERROR = str(e)


def generate_speech(text: str):
    if not MODEL_READY:
        raise gr.Error(f"Model failed to load: {STARTUP_ERROR}")
    if text is None or not str(text).strip():
        raise gr.Error("Please enter Telugu text before generating speech.")

    out_path = OUTPUT_DIR / f"vaanix_{uuid.uuid4().hex[:10]}.wav"
    try:
        t0 = time.time()
        wav_path, sr = synthesize_to_wav(str(text), str(out_path))
        elapsed = time.time() - t0
        status = (
            f"✅ Generated speech using {MODEL_NAME} ({MODEL_ID}) | "
            f"Sample rate: {sr} Hz | Time: {elapsed:.2f}s"
        )
        return wav_path, wav_path, status
    except ValueError as ve:
        # validation/user error
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        raise gr.Error(str(ve))
    except Exception as e:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        raise gr.Error(f"Speech generation failed: {e}")


CUSTOM_CSS = """
.gradio-container {max-width: 980px !important; margin: auto;}
.vaanix-header {text-align: center; margin-bottom: 0.5rem;}
.vaanix-sub {text-align: center; color: #555; margin-bottom: 1.2rem;}
"""


def build_app():
    with gr.Blocks(title=APP_NAME, css=CUSTOM_CSS) as demo:
        gr.HTML(
            f"""
            <div class="vaanix-header">
              <h1>{APP_NAME}</h1>
            </div>
            <div class="vaanix-sub">{APP_TAGLINE}</div>
            """
        )
        gr.Markdown(
            f"**Model:** `{MODEL_ID}`  \\n"
            "Enter Telugu text below and generate speech with the real VISWAM.AI Vachik Spanda model."
        )

        with gr.Row():
            with gr.Column(scale=3):
                text_input = gr.Textbox(
                    label="Telugu Text",
                    placeholder="Enter Telugu text here...",
                    value=DEFAULT_TEXT,
                    lines=5,
                    max_lines=10,
                )
                with gr.Row():
                    generate_btn = gr.Button("Generate Speech", variant="primary")
                    clear_btn = gr.Button("Clear")
                status = gr.Textbox(label="Status", interactive=False, lines=2)

            with gr.Column(scale=2):
                audio_out = gr.Audio(
                    label="Generated Audio",
                    type="filepath",
                    interactive=False,
                )
                download_out = gr.File(label="Download WAV")

        gr.Examples(
            examples=[
                [DEFAULT_TEXT],
                ["మీ రీఫండ్ ఐదు పని దినాలలో మీ ఖాతాలో జమ అవుతుంది."],
                ["మీ ఫిర్యాదు నంబర్ నమోదు చేయబడింది. దయచేసి వేచి ఉండండి."],
            ],
            inputs=[text_input],
            label="Sample Telugu Sentences",
        )

        generate_btn.click(
            fn=generate_speech,
            inputs=[text_input],
            outputs=[audio_out, download_out, status],
        )
        clear_btn.click(
            fn=lambda: ("", None, None, ""),
            inputs=[],
            outputs=[text_input, audio_out, download_out, status],
        )

        gr.Markdown(
            """
            **Notes**
            - This demo uses the actual `viswamaicoe/vachik-spanda-telugu-callcentre-5M` model for inference.
            - Input should be Telugu script. Digits and Latin letters are not supported by this model; write numbers in words.
            - Generated audio is 16 kHz mono WAV.
            """
        )
    return demo


if __name__ == "__main__":
    app = build_app()
    port = int(os.environ.get("PORT", 7860))
    app.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True,
    )
