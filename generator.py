from transformers import pipeline, set_seed


class NewsGenerator:
    """Wraps a Hugging Face text-generation pipeline using GPT-2."""

    def __init__(self, model_name: str = "gpt2"):
        # This line downloads GPT-2 the first time it runs (a few hundred MB)
        # and then reuses the local cache on every run after that.
        self.generator = pipeline("text-generation", model=model_name)
        set_seed(42)

    def generate(self, prompt: str, max_length: int = 120, num_return_sequences: int = 1):
        """
        Generates fake-news-style text continuing from the given prompt.
        Returns a list of generated strings.
        """
        if not prompt or not prompt.strip():
            prompt = "Breaking News:"

        outputs = self.generator(
            prompt,
            max_length=max_length,
            num_return_sequences=num_return_sequences,
            truncation=True,
            pad_token_id=self.generator.tokenizer.eos_token_id,
        )
        return [o["generated_text"] for o in outputs]
