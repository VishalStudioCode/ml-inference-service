"""
TextGenerator — the model runtime, deliberately isolated from HTTP.

Why a class that loads once
--------------------------
Loading distilgpt2 (weights + tokenizer) costs ~1-3s and hundreds of MB of RAM.
Do it ONCE at process startup and reuse the loaded objects for every request.
Re-loading per request would make each call unusably slow. So: construction /
load() is expensive and one-time; generate() is per-request and called many
times.

Why nothing here imports fastapi
--------------------------------
The web layer calls into TextGenerator. TextGenerator knows nothing about
requests, JSON, or HTTP status codes. That separation allows generation to be
unit-tested with no server running, and lets a batching queue wrap this class
without touching the HTTP handler.

The generation loop (what model.generate() does under the hood)
--------------------------------------------------------------
  1. tokenize:      text -> list[int] token ids                (the tokenizer)
  2. forward pass:  model(input_ids) -> logits for the next position
  3. pick next id:  greedy = argmax(logits); sampling = draw from softmax(logits)
  4. append that id to the running sequence
  5. repeat 2-4 until max_new_tokens is reached or EOS is produced
  6. detokenize:    the token ids -> text                      (the tokenizer)

model.generate() from transformers performs steps 1-6 in one call, which is
what generate() below relies on.
"""

from __future__ import annotations

import torch
import transformers

from app import config


class TextGenerator:
    """Loads a causal language model once and generates text from a prompt."""

    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        device: str | None = config.DEVICE,
    ) -> None:
        self.model_name: str = model_name

        # Device resolution. config.DEVICE defaults to None meaning "auto".
        self.device: str = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

        # Populated by load(). None until then, so generate() can detect misuse.
        self.tokenizer = None  # transformers.PreTrainedTokenizerBase after load()
        self.model = None      # transformers.PreTrainedModel after load()

    def load(self) -> None:
        """
        Load the tokenizer and model weights into memory, move the model onto
        self.device, and put it in eval mode. Call exactly once before the first
        generate().
        """
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_name)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval() # it turns off training mode. pytorch has only 2 modes, model.train() and model.eval(). model.train() is used only when training.

        # for single request we're sending one sentence so there's only one sequence length, 
        # but in batched requests there would be multiple sentences of varying lengths and that's 
        # where padding tokens are applied so that all inputs are the same length as the longest sequence.
        self.tokenizer.pad_token = self.tokenizer.eos_token
        

    # Wrapping in torch.inference_mode() turns off PyTorch's autograd graph construction.
    # Turning off the graph construction saves memory and time that would be consumed in building the graph,
    # this wouldn't be needed for our use of inference as the graph is useful for backpropagation which is a
    # step in the training phase
    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int) -> str:
        """
        Turn `prompt` into `prompt + continuation` text.

        Contract (verified by tests/test_model.py):
          - returns a non-empty str
          - the result starts with the original prompt
          - generates at most `max_new_tokens` new tokens
          - greedy / deterministic: same prompt -> identical output every call

        Raises RuntimeError if called before load(). Input validation is not
        performed here.
        """
        if self.model is None or self.tokenizer is None:
          raise RuntimeError
        
        # Encode
        tokenized = self.tokenizer(prompt, return_tensors="pt")
        tokenized.to(self.device)
        output_ids = self.model.generate(
          **tokenized,
          max_new_tokens=max_new_tokens,
          do_sample=False,
          pad_token_id=self.tokenizer.eos_token_id
        )
        
        # Decode
        decoded = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return decoded
      
      
