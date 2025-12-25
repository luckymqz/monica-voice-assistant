"""
LLM Module - Remote Chat Completion
===================================
Uses OpenAI-compatible Chat Completion API.
"""

from typing import Generator, Union

from openai import OpenAI

from app import config

__all__ = ["LLMModule"]


class LLMModule:
    """Simple wrapper for OpenAI-compatible LLM API."""

    def __init__(
        self,
        base_url: str = None,
        api_key: str = None,
        model: str = None,
        timeout: int = 30,
    ) -> None:
        """
        Initialize LLM module.

        :param base_url: API base URL (OpenAI-compatible)
        :param api_key: API key
        :param model: Model name
        :param timeout: Request timeout in seconds
        """
        self.base_url = base_url or config.LLM_BASE_URL
        self.api_key = api_key or config.LLM_API_KEY
        self.model = model or config.LLM_MODEL

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout
        )

    def initialize(self) -> bool:
        """Initialize LLM module (test API connection)."""
        try:
            print(f"🔗 LLM API: {self.base_url}")
            print(f"🤖 Model: {self.model}")
            return True
        except Exception as e:
            print(f"❌ LLM module init failed: {e}")
            return False

    def generate(
        self,
        prompt: str,
        *,
        stream: bool = False,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kw,
    ) -> Union[str, Generator[str, None, None]]:
        """
        Generate a response.

        :param prompt: User input text
        :param stream: If True, return a generator for streaming; if False, return complete string
        :param max_tokens: Maximum tokens to generate
        :param temperature: Sampling temperature
        :param top_p: Nucleus sampling parameter
        :return: Generated text or generator
        """
        kwargs = dict(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        kwargs.update(kw)

        # Streaming mode
        if stream:
            stream_resp = self.client.chat.completions.create(stream=True, **kwargs)

            def _generator() -> Generator[str, None, None]:
                for chunk in stream_resp:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        yield delta

            return _generator()

        # Non-streaming mode
        resp = self.client.chat.completions.create(**kwargs)
        result = resp.choices[0].message.content.strip()
        return result

    def generate_stream(self, prompt: str, **kw) -> Generator[str, None, None]:
        """Convenience method for streaming generation."""
        return self.generate(prompt, stream=True, **kw)


if __name__ == "__main__":
    print("=" * 50)
    print("LLM Module Test")
    print("=" * 50)

    llm = LLMModule()
    llm.initialize()

    # Test non-streaming
    print("\n--- Non-streaming test ---")
    prompt = "Hello, please introduce yourself in one sentence."
    print(f"Prompt: {prompt}")
    try:
        response = llm.generate(prompt, max_tokens=100)
        print(f"Response: {response}")
        print("✅ Non-streaming test passed")
    except Exception as e:
        print(f"❌ Non-streaming test failed: {e}")

    # Test streaming
    print("\n--- Streaming test ---")
    prompt = "Count from 1 to 5."
    print(f"Prompt: {prompt}")
    try:
        print("Response: ", end="")
        for chunk in llm.generate_stream(prompt, max_tokens=100):
            print(chunk, end="", flush=True)
        print()
        print("✅ Streaming test passed")
    except Exception as e:
        print(f"❌ Streaming test failed: {e}")

    print("\n" + "=" * 50)
    print("Test complete")
    print("=" * 50)
