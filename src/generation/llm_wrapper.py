"""
M3 — LLM Wrapper
==================
Inference wrapper for the generator LLM (Mistral-7B-Instruct).
Supports HuggingFace Transformers with optional 4-bit quantization
via bitsandbytes. Integrates CDSA LogitsProcessor.
"""

from __future__ import annotations

from typing import Optional

import torch
from loguru import logger

from src.config import settings
from src.generation.cdsa_processor import CDSALogitsProcessor
from src.generation.phrase_trie import PhraseTrie


class LLMWrapper:
    """
    Generator LLM wrapper with CDSA integration.

    Loads ``Mistral-7B-Instruct`` (or configured model) using HuggingFace
    Transformers. Supports 4-bit quantization for GPU-limited environments.

    Parameters
    ----------
    model_name : str, optional
        HuggingFace model ID. Defaults to config.
    device : str, optional
        Torch device. Defaults to auto-detected.
    use_4bit : bool, optional
        Enable 4-bit quantization via bitsandbytes.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        use_4bit: Optional[bool] = None,
    ):
        self.model_name = model_name or settings.models.generator_model
        self.device = device or settings.models.device
        self.use_4bit = use_4bit if use_4bit is not None else settings.models.use_4bit
        self._model = None
        self._tokenizer = None

    def _load(self):
        """Lazy-load model and tokenizer."""
        if self._model is not None:
            return

        from transformers import AutoTokenizer, AutoModelForCausalLM

        logger.info(
            "Loading generator: {} (4-bit={}, device={})",
            self.model_name, self.use_4bit, self.device,
        )

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            padding_side="left",
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        load_kwargs = {}
        if self.use_4bit and self.device != "cpu":
            try:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                load_kwargs["device_map"] = "auto"
                logger.info("Using 4-bit quantization")
            except ImportError:
                logger.warning("bitsandbytes not available — loading in full precision")
                load_kwargs["torch_dtype"] = torch.float16
                load_kwargs["device_map"] = "auto"
        elif self.device != "cpu":
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **load_kwargs,
        )
        self._model.eval()
        logger.info("Generator loaded successfully")

    @property
    def tokenizer(self):
        self._load()
        return self._tokenizer

    @property
    def model(self):
        self._load()
        return self._model

    def _build_prompt(
        self,
        question: str,
        passages: list[dict],
    ) -> str:
        """
        Build the instruction prompt for the generator.

        Parameters
        ----------
        question : str
            User question.
        passages : list[dict]
            Retrieved passages with ``text`` and ``passage_id``.

        Returns
        -------
        str
            Formatted prompt string.
        """
        context_parts = []
        for i, p in enumerate(passages, 1):
            source = p.get("source", f"Passage {i}")
            context_parts.append(f"[Source {i}: {source}]\n{p['text']}")

        context = "\n\n".join(context_parts)

        prompt = (
            f"<s>[INST] You are a precise question-answering assistant. "
            f"Answer the question using ONLY the information from the "
            f"provided sources. For each claim in your answer, cite the "
            f"relevant source number in brackets (e.g., [Source 1]). "
            f"If the sources do not contain enough information to answer, "
            f"say so explicitly.\n\n"
            f"Sources:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer: [/INST]"
        )
        return prompt

    def generate(
        self,
        question: str,
        passages: list[dict],
        cdsa_processor: Optional[CDSALogitsProcessor] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> dict:
        """
        Generate an answer using the LLM with optional CDSA.

        Parameters
        ----------
        question : str
            User question.
        passages : list[dict]
            Retrieved passages.
        cdsa_processor : CDSALogitsProcessor, optional
            CDSA logits processor for source-anchored generation.
        max_new_tokens : int, optional
            Maximum tokens to generate.
        temperature : float, optional
            Sampling temperature.

        Returns
        -------
        dict
            {
                "answer": str,
                "prompt": str,
                "token_ids": list[int],
                "provenance": list[dict]  (if CDSA enabled)
            }
        """
        self._load()

        max_tokens = max_new_tokens or settings.generation.max_new_tokens
        temp = temperature or settings.generation.temperature

        prompt = self._build_prompt(question, passages)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.model.device)

        # Build logits processor list
        logits_processors = []
        if cdsa_processor is not None:
            cdsa_processor.reset()
            logits_processors.append(cdsa_processor)

        generate_kwargs = {
            "max_new_tokens": max_tokens,
            "temperature": temp,
            "do_sample": temp > 0,
            "top_p": 0.9,
            "pad_token_id": self._tokenizer.pad_token_id,
        }

        if logits_processors:
            from transformers import LogitsProcessorList
            generate_kwargs["logits_processor"] = LogitsProcessorList(logits_processors)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                **generate_kwargs,
            )

        # Decode only the generated tokens (not the prompt)
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        answer = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Build provenance if CDSA was used
        provenance = []
        if cdsa_processor is not None:
            gen_list = generated_ids.tolist()
            for i, tid in enumerate(gen_list):
                prov = cdsa_processor.log_token_provenance(tid, gen_list[:i])
                prov["token_text"] = self._tokenizer.decode([tid])
                provenance.append(prov)

        result = {
            "answer": answer.strip(),
            "prompt": prompt,
            "token_ids": generated_ids.tolist(),
            "provenance": provenance,
        }

        if cdsa_processor:
            result["source_grounding_score"] = cdsa_processor.get_source_grounding_score()

        return result
