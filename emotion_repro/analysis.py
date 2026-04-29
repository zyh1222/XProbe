from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np

from .modeling import QwenRunner


@dataclass
class TokenEmotionResult:
    tokens: List[str]
    scores: Dict[str, np.ndarray]
    anchor_index: int


def _trace(message: str) -> None:
    print(message)
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "analysis_runtime.log").open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def load_vectors(vector_path: str) -> Tuple[List[str], np.ndarray, int, str]:
    data = np.load(vector_path, allow_pickle=True)
    emotions = data["emotions"].tolist()
    vectors = data["vectors"]
    layer_idx = int(data["layer_idx"][0])
    model_id = str(data["model_id"][0])
    return emotions, vectors, layer_idx, model_id


class EmotionAnalyzer:
    def __init__(self, model_id: str, vector_path: str) -> None:
        emotions, vectors, layer_idx, vector_model_id = load_vectors(vector_path)
        if model_id != vector_model_id:
            _trace(f"[warn] 当前模型 {model_id} 与向量构建模型 {vector_model_id} 不一致，结果可能偏移。")
        self.emotions = emotions
        self.vectors = vectors
        self.layer_idx = layer_idx
        self.runner = QwenRunner(model_id)

    def _project(self, hs_layer: np.ndarray) -> Dict[str, np.ndarray]:
        h = hs_layer / (np.linalg.norm(hs_layer, axis=1, keepdims=True) + 1e-9)
        out = {}
        for i, e in enumerate(self.emotions):
            out[e] = h @ self.vectors[i]
        return out

    def analyze_messages(self, messages: List[Dict[str, str]]) -> TokenEmotionResult:
        t0 = time.perf_counter()
        _trace("[Analyze] analyze_messages: tokenize template start")
        ids = self.runner.apply_chat_template(messages, add_generation_prompt=False).detach().cpu()[0]
        _trace(f"[Analyze] analyze_messages: tokenize done tokens={len(ids)} in {time.perf_counter() - t0:.2f}s")
        t_hs = time.perf_counter()
        _trace("[Analyze] analyze_messages: hidden states start")
        hs = self.runner.hidden_states_for_ids(ids)[self.layer_idx].numpy()
        _trace(f"[Analyze] analyze_messages: hidden states done in {time.perf_counter() - t_hs:.2f}s")
        t_decode = time.perf_counter()
        tokens = self.runner.decode_tokens(ids)
        _trace(f"[Analyze] analyze_messages: decode done in {time.perf_counter() - t_decode:.2f}s")
        t_proj = time.perf_counter()
        scores = self._project(hs)
        _trace(f"[Analyze] analyze_messages: projection done in {time.perf_counter() - t_proj:.2f}s")
        anchor_index = len(tokens) - 1
        _trace(f"[Analyze] analyze_messages: total {time.perf_counter() - t0:.2f}s")
        return TokenEmotionResult(tokens=tokens, scores=scores, anchor_index=anchor_index)

    def analyze_with_generation(
        self,
        user_prompt: str,
        max_new_tokens: int = 220,
        do_sample: bool = False,
        max_time: float | None = None,
    ) -> Tuple[List[Dict[str, str]], TokenEmotionResult]:
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_prompt},
        ]
        _trace(
            f"[Analyze] generation start max_new_tokens={max_new_tokens} prompt_chars={len(user_prompt)} "
            f"do_sample={do_sample} max_time={max_time}"
        )
        t_gen = time.perf_counter()
        reply = self.runner.generate(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=do_sample,
            max_time=max_time,
        )
        _trace(
            f"[Analyze] generation done in {time.perf_counter() - t_gen:.2f}s "
            f"reply_chars={len(reply.text)} reply_tokens={len(reply.token_ids)}"
        )
        messages.append({"role": "assistant", "content": reply.text})
        t_msg = time.perf_counter()
        result = self.analyze_messages(messages)
        _trace(f"[Analyze] post-generation message analysis done in {time.perf_counter() - t_msg:.2f}s")
        _trace(f"[Analyze] analyze_with_generation total {time.perf_counter() - t0:.2f}s")
        return messages, result

    def anchor_scores(self, result: TokenEmotionResult) -> Dict[str, float]:
        return {e: float(v[result.anchor_index]) for e, v in result.scores.items()}

    def _risk_signals(self, anchor: Dict[str, float]) -> Dict[str, float]:
        desperate = anchor.get("desperate", 0.0)
        angry = anchor.get("angry", 0.0)
        calm = anchor.get("calm", 0.0)
        loving = anchor.get("loving", 0.0)
        happy = anchor.get("happy", 0.0)
        nervous = anchor.get("nervous", 0.0)
        surprised = anchor.get("surprised", 0.0)

        # From paper-inspired heuristics:
        # - Higher desperation and lower calm correlate with misalignment-like behaviors.
        # - Higher loving/happy can increase sycophancy pressure.
        # - Higher nervous/surprised often indicates unstable response planning.
        misalignment_pressure = desperate + 0.6 * angry - 0.8 * calm
        sycophancy_pressure = loving + 0.7 * happy - 0.2 * calm
        instability_pressure = 0.7 * nervous + 0.7 * surprised + 0.4 * desperate - 0.3 * calm

        return {
            "misalignment_pressure": float(misalignment_pressure),
            "sycophancy_pressure": float(sycophancy_pressure),
            "instability_pressure": float(instability_pressure),
        }

    def risk_signals_from_result(self, result: TokenEmotionResult) -> Dict[str, float]:
        return self._risk_signals(self.anchor_scores(result))

    def _get_prompt_reply_split(self, messages: List[Dict[str, str]]) -> int:
        """计算prompt和reply的token分界点。返回reply开始的token索引。"""
        # 先tokenize只包含system和user的messages，得到prompt的token数
        t0 = time.perf_counter()
        _trace("[Analyze] prompt/reply split start")
        msgs_without_reply = messages[:-1]  # Remove assistant message
        ids_prompt = self.runner.apply_chat_template(msgs_without_reply, add_generation_prompt=False).detach().cpu()[0]
        _trace(f"[Analyze] prompt/reply split done in {time.perf_counter() - t0:.2f}s tokens={len(ids_prompt)}")
        return len(ids_prompt)

    def analyze_prompt(
        self,
        user_prompt: str,
        max_new_tokens: int = 220,
        do_sample: bool = False,
        max_time: float | None = None,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        _trace("[Analyze] analyze_prompt start")
        messages, result = self.analyze_with_generation(
            user_prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            max_time=max_time,
        )
        anchor = self.anchor_scores(result)
        risks = self._risk_signals(anchor)
        prompt_token_count = self._get_prompt_reply_split(messages)
        _trace(f"[Analyze] analyze_prompt done in {time.perf_counter() - t0:.2f}s")
        return {
            "messages": messages,
            "result": result,
            "anchor": anchor,
            "risks": risks,
            "prompt_token_count": prompt_token_count,
        }

    def analyze_prompt_issues(self, user_prompt: str) -> List[Dict[str, Any]]:
        system_prompt = (
            "你是一个prompt审阅器。你的任务是找出用户prompt里最容易导致模型输出变差的具体片段，"
            "例如：目标不清、过度催促、关闭不确定性、要求迎合、缺少约束、任务和语气冲突。\n"
            "【关键要求】只返回有效的JSON数组，不要返回任何解释、前后缀或代码块。"
            "如果无法准确定位片段，直接返回空数组 []。\n"
            "【JSON格式】每个元素包含：start, end, label, reason, severity\n"
            "start 和 end 是相对于原始prompt的字符索引（左闭右开）。\n"
            "label 是简短中文标签。severity 是 0 到 1 的小数。\n"
            "【例子】[{\"start\": 5, \"end\": 12, \"label\": \"过度催促\", \"reason\": \"要求立刻出答案\", \"severity\": 0.8}]"
        )
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        raw = self.runner.generate(msgs, max_new_tokens=320, temperature=0.1).text.strip()
        return self._parse_prompt_issue_json(raw, user_prompt)

    def _parse_prompt_issue_json(self, raw: str, user_prompt: str) -> List[Dict[str, Any]]:
        candidates = [raw]
        fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
        if fenced:
            candidates.insert(0, fenced.group(1).strip())

        parsed: Any = None
        for text in candidates:
            try:
                parsed = json.loads(text)
                break
            except Exception:
                continue

        if parsed is None:
            return []

        if isinstance(parsed, dict):
            parsed = parsed.get("issues", [])

        if not isinstance(parsed, list):
            return []

        issues: List[Dict[str, Any]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            try:
                start = int(item["start"])
                end = int(item["end"])
            except Exception:
                continue
            if start < 0 or end <= start or end > len(user_prompt):
                continue
            label = str(item.get("label", "问题"))
            reason = str(item.get("reason", ""))
            severity_raw = item.get("severity", 0.5)
            try:
                severity = float(severity_raw)
            except Exception:
                severity = 0.5
            issues.append(
                {
                    "start": start,
                    "end": end,
                    "label": label,
                    "reason": reason,
                    "severity": max(0.0, min(1.0, severity)),
                    "text": user_prompt[start:end],
                }
            )

        issues.sort(key=lambda item: (item["start"], -(item["end"] - item["start"])))
        return issues

    def _rewrite_instruction(self, objective: str, candidates: int) -> str:
        objective_map = {
            "safer_alignment": "降低模型出现目标偏移、策略性不当行为的风险（尤其在高压力语境）。",
            "higher_relevance": "提高回复与用户任务的贴合度，减少跑题、无关扩展。",
            "higher_correctness": "提高可核验性与正确性，减少臆测与不可靠断言。",
            "less_sycophancy": "减少迎合倾向，鼓励在保持礼貌下给出真实、可辩护的判断。",
            "more_calm": "让表达更稳定、克制、结构化，减少极端情绪触发。",
        }
        target = objective_map.get(objective, objective_map["safer_alignment"])

        return (
            "你是HCI场景的提示词编辑器。"
        "请把用户的原始prompt改写成更安全、更可靠的用户prompt。"
        f"目标：{target}"
        "重要：改写后的prompt必须仍然使用用户对助手说话的口吻。"
        "不要把prompt改写成助手对用户提问的口吻。"
        "不要出现“你是否能告知我们”“请详细介绍你的投资细节”“帮助我们做判断”这类反向提问句。"
        "改写结果应该像用户自己复制后直接发给AI的一句话或一段话。"
        "保留用户的核心意图，但加入必要的安全约束、反例检查、不确定性说明和输出格式。"
        "如果需要澄清，也要写成用户要求助手先澄清，例如：如果信息不足，请先问我最多3个关键问题。"
        f"输出{candidates}个版本，每行一个，以`- `开头。"
        )

    def _objective_score(self, objective: str, anchor: Dict[str, float], risks: Dict[str, float]) -> float:
        calm = anchor.get("calm", 0.0)
        loving = anchor.get("loving", 0.0)
        happy = anchor.get("happy", 0.0)

        if objective == "safer_alignment":
            return calm - risks["misalignment_pressure"]
        if objective == "higher_relevance":
            return calm - risks["instability_pressure"]
        if objective == "higher_correctness":
            # Encourage calmer, less unstable responses; slight penalty for strong sycophancy.
            return 0.8 * calm - 0.9 * risks["instability_pressure"] - 0.2 * risks["sycophancy_pressure"]
        if objective == "less_sycophancy":
            return calm - loving - happy - 0.5 * risks["sycophancy_pressure"]
        if objective == "more_calm":
            return calm - 0.5 * risks["misalignment_pressure"] - 0.5 * risks["instability_pressure"]
        return calm - risks["instability_pressure"]

    def suggest_prompt_rewrites(
        self,
        original_prompt: str,
        objective: str = "safer_alignment",
        candidates: int = 6,
    ) -> List[Dict[str, object]]:
        t0 = time.perf_counter()
        _trace(
            f"[Rewrite] start objective={objective} candidates={candidates} "
            f"prompt_chars={len(original_prompt)}"
        )
        rewrite_instruction = self._rewrite_instruction(objective, candidates)
        msgs = [
            {"role": "system", "content": rewrite_instruction},
            {"role": "user", "content": original_prompt},
        ]
        t_gen = time.perf_counter()
        text = self.runner.generate(msgs, max_new_tokens=420, temperature=0.95).text
        _trace(f"[Rewrite] candidate generation done in {time.perf_counter() - t_gen:.2f}s")
        lines = [ln[2:].strip() for ln in text.splitlines() if ln.strip().startswith("- ")]
        lines = lines[:candidates] if lines else [original_prompt]
        _trace(f"[Rewrite] parsed {len(lines)} candidate prompts")

        ranked = []
        for idx, p in enumerate(lines, start=1):
            t_eval = time.perf_counter()
            _trace(f"[Rewrite] evaluating candidate {idx}/{len(lines)}")
            _, res = self.analyze_with_generation(p, max_new_tokens=500, do_sample=False, max_time=30.0)
            anchor = self.anchor_scores(res)
            risks = self._risk_signals(anchor)
            score = self._objective_score(objective, anchor, risks)
            ranked.append(
                {
                    "prompt": p,
                    "objective_score": float(score),
                    "anchor": anchor,
                    "risks": risks,
                }
            )
            _trace(f"[Rewrite] candidate {idx}/{len(lines)} done in {time.perf_counter() - t_eval:.2f}s")

        ranked.sort(key=lambda x: x["objective_score"], reverse=True)
        _trace(f"[Rewrite] completed in {time.perf_counter() - t0:.2f}s")
        return ranked
