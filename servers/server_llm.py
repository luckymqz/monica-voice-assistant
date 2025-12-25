"""
LLM Server - Chat Completion API
=================================
OpenAI-compatible Chat Completion API server.

Usage:
    python server_llm.py --port 8000 --model Qwen/Qwen2.5-1.5B-Instruct --device cpu
"""

import argparse
import json

from flask import Flask, request, jsonify, Response
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

app = Flask(__name__)
model = None
tokenizer = None
model_name = None
device = None


def load_model(model_path: str, dev: str = "cpu"):
    global model, tokenizer, model_name, device
    device = dev

    print(f"🔄 Loading LLM: {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if device == "cuda" and torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="cuda",
            trust_remote_code=True,
        )
        print(f"✅ LLM loaded on CUDA")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
        print(f"✅ LLM loaded on CPU")

    model_name = model_path


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    try:
        data = request.json
        messages = data.get("messages", [])
        max_tokens = data.get("max_tokens", 512)
        temperature = data.get("temperature", 0.7)
        stream = data.get("stream", False)

        # Format prompt for chat
        if hasattr(tokenizer, 'apply_chat_template'):
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = ""
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                prompt += f"{role}: {content}\n"
            prompt += "assistant: "

        print(f"🤖 Generating for: {messages[-1].get('content', '')[:50]}...")

        # Generate
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        if stream:
            # Streaming response
            def generate_stream():
                generated_ids = inputs.input_ids.clone()
                for _ in range(max_tokens):
                    outputs = model(generated_ids)
                    next_token_logits = outputs.logits[:, -1, :]

                    if temperature > 0:
                        probs = torch.softmax(next_token_logits / temperature, dim=-1)
                        next_token = torch.multinomial(probs, num_samples=1)
                    else:
                        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                    generated_ids = torch.cat([generated_ids, next_token], dim=-1)
                    token_text = tokenizer.decode(next_token[0], skip_special_tokens=True)

                    if next_token[0].item() == tokenizer.eos_token_id:
                        break

                    chunk = {
                        "choices": [{
                            "delta": {"content": token_text},
                            "finish_reason": None
                        }]
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                yield f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
                yield "data: [DONE]\n\n"

            return Response(generate_stream(), mimetype="text/event-stream")

        else:
            # Non-streaming response
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
            )
            response_text = tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True
            )

            print(f"✅ Generated: {response_text[:50]}...")

            return jsonify({
                "id": "chatcmpl-local",
                "object": "chat.completion",
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": response_text.strip()},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": inputs.input_ids.shape[1],
                    "completion_tokens": outputs.shape[1] - inputs.input_ids.shape[1],
                    "total_tokens": outputs.shape[1]
                }
            })

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/v1/models", methods=["GET"])
def list_models():
    return jsonify({
        "data": [{
            "id": model_name,
            "object": "model",
            "owned_by": "local"
        }]
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": model_name})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    load_model(args.model, args.device)

    print(f"🚀 LLM Server running on http://0.0.0.0:{args.port}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
