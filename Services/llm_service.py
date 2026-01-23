from __future__ import annotations
import os
import time
import json
import re
from typing import Any, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from app.services.rule_checker import RuleCheckerService


class LLMManager:
    _instance: Optional["LLMManager"] = None

    def __init__(self) -> None:
        model_path = os.getenv("LLM_PATH", "app/models/llm/best.pt")

        device_override = os.getenv("LLM_DEVICE")
        if device_override in {"cpu", "cuda"}:
            self.device = device_override
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"🧠 Loading SmolLM-based LLM from: {model_path}")
        print(f"🖥️ Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        special_tokens = {"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]}
        num_added = self.tokenizer.add_special_tokens(special_tokens)
        if num_added > 0:
            print(f"✨ Added {num_added} special tokens to tokenizer.")

        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
        )
        # Move model to target device explicitly (avoids type checker confusion)
        if self.device == "cuda":
            self.model.to("cuda")
        else:
            self.model.to("cpu")

        self.model.resize_token_embeddings(len(self.tokenizer))

        print("✅ SmolLM-based LLM loaded successfully!")

    @classmethod
    def instance(cls) -> "LLMManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ========================
    # Chat generation
    # ========================
    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 180) -> str:
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as e:
            print(f"⚠️ Chat template failed ({e}), using fallback formatting.")
            prompt = self._manual_chat_format(messages)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_length = inputs.input_ids.shape[1]

        print(f"🧩 Input length: {input_length} tokens, generating up to {max_new_tokens}...")

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        t1 = time.perf_counter()
        print(f"⏱ LLM inference time: {(t1 - t0):.3f} sec")

        generated_tokens = outputs[0][input_length:]
        text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        print(f"💬 Generated {len(generated_tokens)} tokens")
        print(f"📝 Output preview: {text[:200]}{'...' if len(text) > 200 else ''}")

        return text

    def _manual_chat_format(self, messages: list[dict[str, str]]) -> str:
        prompt = ""
        for msg in messages:
            prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"
        return prompt

    # ========================
    # Dashboard detector
    # ========================
    def _looks_like_dashboard(self, text: str) -> bool:
        if not text or len(text.strip()) < 5:
            return False

        keywords = [
            "plan", "actual", "budget", "forecast",
            "vs", "difference", "revenue", "sales",
            "cost", "profit", "headcount", "expenses",
            "202", "20", "fy", "q1", "q2", "q3", "q4",
            "department", "region", "month", "year"
        ]

        t = text.lower()
        return any(k in t for k in keywords)

    # ========================
    # OCR cleanup helper
    # ========================
    def _clean_ocr_text(self, text: str) -> str:
        """Remove common OCR noise and artifacts."""
        # Remove common OCR garbage words
        noise_words = ['arlo', 'test', 'lorem', 'ipsum']
        for noise in noise_words:
            text = re.sub(rf'\b{noise}\b', '', text, flags=re.IGNORECASE)
        
        # Fix incomplete years (202 -> likely 2020s)
        text = re.sub(r'\b202\b', '2020s', text)
        
        # Clean up extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    # ========================
    # JSON extraction helper
    # ========================
    def _extract_json(self, s: str) -> Optional[Dict[str, Any]]:
        json_objects = []
        stack = 0
        start = None

        for i, ch in enumerate(s):
            if ch == "{":
                if stack == 0:
                    start = i
                stack += 1
            elif ch == "}":
                stack -= 1
                if stack == 0 and start is not None:
                    candidate = s[start:i+1]
                    try:
                        json_objects.append(json.loads(candidate))
                    except Exception:
                        pass

        return json_objects[-1] if json_objects else None

    # ========================
    # IBCS title analysis - IMPROVED PROMPT
    # ========================
    def analyze_title(self, combined_text: str) -> Dict[str, Any]:
        """
        Main entry point used by /analyze.
        Includes a dashboard-detection step to avoid
        analyzing random photos like sloth socks.
        """
        print(f"\n🧠 analyze_title(): combined_text = '{combined_text}'")

        # ----- NON-DASHBOARD EXIT -----
        if not self._looks_like_dashboard(combined_text):
            print("🚫 Not a dashboard → skipping LLM")
            return {
                "error": True,
                "llm_interpretation": (
                    "This image does not seem to contain a dashboard. "
                    "Please upload a chart or KPI visualization for IBCS analysis."
                ),
                "llm_ibcs_check": {
                    "what": False,
                    "when": False,
                    "who_where": False,
                    "summary": "Dashboard structure not detected."
                },
                "llm_suggested_title": "",
                "raw": combined_text,
            }

        # ----------------------------------------------------
        # 2) RULE CHECKER PRE-ANALYSIS + LLM
        # ----------------------------------------------------
        # First run the deterministic rule checker to extract/guess key fields
        checker = RuleCheckerService.instance()
        rc_result: Dict[str, Any] = {}
        try:
            rc_result = checker.evaluate_inline(
                combined_text,
                fields=None,
                box=None,
                auto_infer_fields=True,
            )
        except Exception as e:
            # Never block LLM analysis if checker fails
            print(f"⚠️ RuleChecker failed pre-analysis: {e}")

        rc_fields = (rc_result.get("fields") or {}) if isinstance(rc_result, dict) else {}
        rc_reasons = (rc_result.get("reasons") or []) if isinstance(rc_result, dict) else []
        rc_suggestions = (rc_result.get("suggestions") or []) if isinstance(rc_result, dict) else []

        pre_analysis_str = json.dumps(
            {
                "fields": rc_fields,
                "reasons": rc_reasons,
                "suggestions": rc_suggestions,
            },
            ensure_ascii=False,
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert in IBCS Rule B (Standardized Titles). "
                    "Given a dashboard/chart title, you will:\n"
                    "1) Explain what the title means.\n"
                    "2) Check whether it answers What (metric), When (time), and Who/Where (entity).\n"
                    "3) Propose a better standardized title.\n\n"
                    "Abbreviations to expand: AC=Actual, PL=Plan, PY=Previous Year, mEUR=Million EUR, kUSD=Thousand USD.\n"
                    "Ignore random OCR noise words.\n\n"
                    "Respond ONLY as valid JSON with keys: "
                    '{"interpretation": str, '
                    '"ibcs_check": {"what": bool, "when": bool, "who_where": bool, "summary": str}, '
                    '"suggested_title": str}. '
                    "Return ONLY JSON. No extra text.\n\n"
                    "You are also given a preliminary deterministic analysis (fields + flags)\n"
                    "extracted by a rule checker. Use it to improve accuracy: verify or correct\n"
                    "the extracted fields (who/what/when/unit/scenario) and consider evaluative\n"
                    "words. If fields are missing but evident from the title, fill them."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Title text: {combined_text}\n\nPreliminaryAnalysis: {pre_analysis_str}"
                ),
            },
        ]

        t0 = time.perf_counter()
        raw = self.generate(messages, max_new_tokens=280)
        t1 = time.perf_counter()
        print(f"⏱ analyze_title() total time: {(t1 - t0):.3f} sec")
        print(f"🧾 Raw LLM output:\n{raw}\n")

        data = self._extract_json(raw)

        if data is None:
            print("⚠️ Failed to parse JSON.")
            return {
                "error": True,
                "llm_interpretation": f"Raw model response was invalid JSON: {raw}",
                "llm_ibcs_check": {
                    "what": False,
                    "when": False,
                    "who_where": False,
                    "summary": "Model response not valid JSON.",
                },
                "llm_suggested_title": "",
                "raw": raw,
                "rule_checker": rc_result,
            }

        ibcs = data.get("ibcs_check", {})

        return {
            "error": False,
            "llm_interpretation": data.get("interpretation", ""),
            "llm_ibcs_check": {
                "what": bool(ibcs.get("what", False)),
                "when": bool(ibcs.get("when", False)),
                "who_where": bool(ibcs.get("who_where", False)),
                "summary": ibcs.get("summary", "")
            },
            "llm_suggested_title": data.get("suggested_title", ""),
            "raw": raw,
            "rule_checker": rc_result,
        }