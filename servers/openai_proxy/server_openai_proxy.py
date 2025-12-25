"""
OpenAI Proxy Server
====================
Flask server that forwards OpenAI-compatible endpoints to the real OpenAI API
using your OPENAI_API_KEY. Supports chat completions, TTS, and Whisper STT.

Usage:
    OPENAI_API_KEY=sk-... python server_openai_proxy.py \
        --port 8010 --model gpt-4o-mini --tts-model gpt-4o-mini-tts --stt-model whisper-1
    # Optional: --base-url https://api.openai.com/v1 (default) or your Azure endpoint
"""

import argparse
import json
import os
from typing import Iterable

from flask import Flask, Response, jsonify, request
from openai import OpenAI

app = Flask(__name__)
client: OpenAI | None = None
default_llm_model: str | None = None
default_tts_model: str | None = None
default_stt_model: str | None = None
default_tts_voice: str = "alloy"


def ensure_client(api_key: str, base_url: str | None) -> OpenAI:
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required")
    return OpenAI(api_key=api_key, base_url=base_url)


def _delta_text(delta) -> str:
    """Extract text from a streaming delta."""
    if not delta or delta.content is None:
        return ""
    content = delta.content
    if isinstance(content, str):
        return content
    try:
        parts = []
        for item in content:
            text = getattr(item, "text", None)
            if text:
                parts.append(text)
        return "".join(parts)
    except Exception:
        return str(content)


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    try:
        data = request.json or {}
        messages = data.get("messages", [])
        max_tokens = data.get("max_tokens", 512)
        temperature = data.get("temperature", 0.7)
        stream = data.get("stream", False)
        model = data.get("model") or default_llm_model

        if not messages:
            return jsonify({"error": "messages are required"}), 400
        if not model:
            return jsonify({"error": "model is required"}), 400

        print(f"🔗 Forwarding to OpenAI model={model}, stream={stream}")

        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=stream,
        )

        if stream:
            def generate() -> Iterable[str]:
                for chunk in completion:
                    choice = chunk.choices[0]
                    delta_content = _delta_text(choice.delta)
                    finish_reason = choice.finish_reason
                    payload = {
                        "choices": [{
                            "delta": {"content": delta_content},
                            "finish_reason": finish_reason
                        }]
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                yield "data: [DONE]\n\n"

            return Response(generate(), mimetype="text/event-stream")

        # Non-streaming path
        choice = completion.choices[0]
        content = choice.message.content
        print(f"✅ OpenAI response: {content[:80]}...")

        return jsonify({
            "id": completion.id,
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": choice.finish_reason
            }],
            "usage": completion.usage.dict() if hasattr(completion.usage, "dict") else {},
        })

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/v1/audio/speech", methods=["POST"])
def tts():
    try:
        data = request.json or {}
        text = data.get("input", "")
        model = data.get("model") or default_tts_model
        voice = data.get("voice") or default_tts_voice
        response_format = data.get("response_format", "wav")

        if not text:
            return jsonify({"error": "input text is required"}), 400
        if not model:
            return jsonify({"error": "model is required"}), 400

        print(f"🔊 TTS via OpenAI model={model}, voice={voice}")

        with client.audio.speech.with_streaming_response.create(
            model=model,
            voice=voice,
            input=text,
            response_format=response_format,
        ) as resp:
            audio_bytes = resp.read()

        return Response(audio_bytes, mimetype="audio/wav")

    except Exception as e:
        print(f"❌ TTS error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/v1/audio/transcriptions", methods=["POST"])
def transcribe():
    try:
        if "file" not in request.files:
            return jsonify({"error": "file is required"}), 400

        audio_file = request.files["file"]
        model = request.form.get("model") or default_stt_model
        language = request.form.get("language")

        if not model:
            return jsonify({"error": "model is required"}), 400

        print(f"🗣️ STT via OpenAI model={model}")

        transcription = client.audio.transcriptions.create(
            model=model,
            file=(audio_file.filename, audio_file.stream, audio_file.mimetype or "audio/wav"),
            language=language,
        )

        text = transcription.text if hasattr(transcription, "text") else ""
        return jsonify({"text": text})

    except Exception as e:
        print(f"❌ STT error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/v1/models", methods=["GET"])
def list_models():
    try:
        models = client.models.list()
        ids = [m.id for m in models.data]
        return jsonify({"data": [{"id": m_id, "object": "model"} for m_id in ids]})
    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "llm_model": default_llm_model,
        "tts_model": default_tts_model,
        "stt_model": default_stt_model,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenAI Proxy Server")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--tts-model", type=str, default="gpt-4o-mini-tts")
    parser.add_argument("--stt-model", type=str, default="whisper-1")
    parser.add_argument("--voice", type=str, default=default_tts_voice)
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "")
    client = ensure_client(api_key, args.base_url)
    default_llm_model = args.model
    default_tts_model = args.tts_model
    default_stt_model = args.stt_model
    default_tts_voice = args.voice

    print(f"🚀 OpenAI Proxy running on http://0.0.0.0:{args.port}")
    print(f"🔑 Using models: llm={default_llm_model}, tts={default_tts_model}, stt={default_stt_model}, voice={default_tts_voice}")
    print(f"🌐 Base URL: {args.base_url}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
