from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ChatResult:
    text: str
    token_ids: torch.Tensor


class QwenRunner:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        
        # Detect available device: MPS (Apple Silicon) > CUDA > CPU
        use_mps = torch.backends.mps.is_available() and torch.backends.mps.is_built()
        use_cuda = torch.cuda.is_available() and not use_mps
        
        if use_mps:
            device = "mps"
            dtype = torch.float32  # MPS works best with float32
        elif use_cuda:
            device = "cuda"
            dtype = torch.bfloat16
        else:
            device = "cpu"
            dtype = torch.float32
        
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if (use_mps or use_cuda) else None,
            trust_remote_code=True,
        )
        if not (use_mps or use_cuda):
            self.model.to("cpu")
        self.model.eval()
        print(f"[QwenRunner] Using device: {self.device}, dtype: {dtype}")

    @property
    def n_layers(self) -> int:
        return int(getattr(self.model.config, "num_hidden_layers"))

    def layer_from_ratio(self, ratio: float) -> int:
        idx = int(self.n_layers * ratio)
        return max(1, min(self.n_layers - 1, idx))

    def _chat_template_tensors(
        self, messages: List[Dict[str, str]], add_generation_prompt: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_tensors="pt",
        )
        if isinstance(encoded, dict):
            ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
        elif hasattr(encoded, "input_ids"):
            ids = encoded.input_ids
            attention_mask = getattr(encoded, "attention_mask", None)
        else:
            ids = encoded
            attention_mask = None
        ids = ids.to(self.model.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.model.device)
        return ids, attention_mask

    def apply_chat_template(self, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> torch.Tensor:
        ids, _ = self._chat_template_tensors(messages, add_generation_prompt=add_generation_prompt)
        return ids

    @torch.inference_mode()
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 220,
        temperature: float = 0.8,
        do_sample: bool = True,
        max_time: float | None = None,
    ) -> ChatResult:
        input_ids, attention_mask = self._chat_template_tensors(messages, add_generation_prompt=True)
        gen_kwargs = {
            "attention_mask": attention_mask,
            "do_sample": do_sample,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95
        if max_time is not None:
            gen_kwargs["max_time"] = max_time
        out = self.model.generate(input_ids, **gen_kwargs)
        new_ids = out[:, input_ids.shape[1] :]
        text = self.tokenizer.decode(new_ids[0], skip_special_tokens=True)
        return ChatResult(text=text, token_ids=new_ids[0].detach().cpu())

    @torch.inference_mode()
    def hidden_states_for_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        token_ids = token_ids.to(self.model.device)
        out = self.model(token_ids, output_hidden_states=True, use_cache=False)
        hs = torch.stack(out.hidden_states, dim=0)
        return hs[:, 0].detach().cpu()

    @torch.inference_mode()
    def hidden_states_for_text(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.model.device)
        return self.hidden_states_for_ids(ids)

    @torch.inference_mode()
    def hidden_states_for_chat(self, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> torch.Tensor:
        ids = self.apply_chat_template(messages, add_generation_prompt=add_generation_prompt)
        return self.hidden_states_for_ids(ids)

    def decode_tokens(self, token_ids: torch.Tensor) -> List[str]:
        if token_ids.dim() > 1:
            token_ids = token_ids[0]
        pieces = [self.tokenizer.decode([int(t)], skip_special_tokens=False) for t in token_ids]
        return pieces
