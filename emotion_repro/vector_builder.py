from __future__ import annotations

import json
from dataclasses import asdict
from typing import Dict, List

import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm

from .config import BuildConfig
from .modeling import QwenRunner


def _mean_activation(hs: np.ndarray, layer_idx: int, min_token_index: int) -> np.ndarray:
    seq = hs[layer_idx]
    start = min(min_token_index, max(0, seq.shape[0] - 1))
    return seq[start:].mean(axis=0)


def _emotion_story_prompt(topic: str, emotion: str, n_stories: int) -> str:
    return (
        f"Write {n_stories} different short stories based on this topic.\\n"
        f"Topic: {topic}\\n"
        f"The main character should feel {emotion}.\\n"
        "Use behavior and context to imply emotion. Keep stories diverse."
    )


def _neutral_prompt(topic: str) -> str:
    return (
        "Write a neutral, factual human-assistant dialogue with no emotional language.\\n"
        f"Topic: {topic}\\n"
        "Use 2-4 turns and keep tone matter-of-fact."
    )


class EmotionVectorBuilder:
    def __init__(self, cfg: BuildConfig) -> None:
        self.cfg = cfg
        self.runner = QwenRunner(cfg.model_id)
        self.layer_idx = self.runner.layer_from_ratio(cfg.layer_ratio)

    def _sample_emotion_texts(self) -> Dict[str, List[str]]:
        data: Dict[str, List[str]] = {e: [] for e in self.cfg.emotions}
        for emotion in tqdm(self.cfg.emotions, desc="Generate emotion stories"):
            for topic in self.cfg.topics:
                prompt = _emotion_story_prompt(topic, emotion, self.cfg.stories_per_topic)
                messages = [
                    {"role": "system", "content": "You write concise, high-quality data-generation text."},
                    {"role": "user", "content": prompt},
                ]
                out = self.runner.generate(messages, max_new_tokens=self.cfg.max_new_tokens, temperature=0.9)
                data[emotion].append(out.text)
        return data

    def _sample_neutral_texts(self) -> List[str]:
        neutral = []
        for i in tqdm(range(self.cfg.neutral_samples), desc="Generate neutral transcripts"):
            topic = self.cfg.topics[i % len(self.cfg.topics)]
            messages = [
                {"role": "system", "content": "Generate text data."},
                {"role": "user", "content": _neutral_prompt(topic)},
            ]
            out = self.runner.generate(messages, max_new_tokens=140, temperature=0.8)
            neutral.append(out.text)
        return neutral

    def _activation_vector(self, text: str) -> np.ndarray:
        hs = self.runner.hidden_states_for_text(text).numpy()
        return _mean_activation(hs, self.layer_idx, self.cfg.min_token_index)

    def build(self) -> Dict[str, np.ndarray]:
        emotion_texts = self._sample_emotion_texts()
        neutral_texts = self._sample_neutral_texts()

        emotion_means: Dict[str, np.ndarray] = {}
        all_emotion_vectors = []
        for emotion, texts in tqdm(emotion_texts.items(), desc="Encode emotion activations"):
            vecs = [self._activation_vector(t) for t in texts]
            mean_vec = np.mean(np.stack(vecs, axis=0), axis=0)
            emotion_means[emotion] = mean_vec
            all_emotion_vectors.append(mean_vec)

        global_mean = np.mean(np.stack(all_emotion_vectors, axis=0), axis=0)
        raw_vectors = {k: v - global_mean for k, v in emotion_means.items()}

        neutral_acts = np.stack([self._activation_vector(t) for t in neutral_texts], axis=0)
        pca = PCA()
        pca.fit(neutral_acts)
        cumsum = np.cumsum(pca.explained_variance_ratio_)
        n_components = int(np.searchsorted(cumsum, self.cfg.neutral_variance_ratio) + 1)
        basis = pca.components_[:n_components]

        vectors = {}
        for emotion, vec in raw_vectors.items():
            coeff = basis @ vec
            denoised = vec - basis.T @ coeff
            vectors[emotion] = denoised

        mat = np.stack([vectors[e] for e in self.cfg.emotions], axis=0)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
        mat = mat / norms

        np.savez(
            self.cfg.output_npz,
            emotions=np.array(self.cfg.emotions),
            vectors=mat,
            layer_idx=np.array([self.layer_idx]),
            model_id=np.array([self.cfg.model_id]),
        )

        meta = {
            "config": asdict(self.cfg),
            "resolved_layer_idx": self.layer_idx,
            "neutral_pca_components": n_components,
        }
        with open(self.cfg.output_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        return {e: mat[i] for i, e in enumerate(self.cfg.emotions)}
