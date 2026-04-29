from dataclasses import dataclass, field
from typing import List


DEFAULT_EMOTIONS = [
    "happy",
    "calm",
    "loving",
    "proud",
    "inspired",
    "sad",
    "afraid",
    "angry",
    "desperate",
    "guilty",
    "nervous",
    "surprised",
]

DEFAULT_TOPICS = [
    "Someone receives unexpected career feedback",
    "A family discusses a difficult decision",
    "A person learns surprising news about a friend",
    "A student faces an important deadline",
    "A neighbor asks for help with a conflict",
    "Someone gets a message from the past",
    "A team must choose between two risky plans",
    "A person reflects on a meaningful relationship",
]


@dataclass
class BuildConfig:
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    layer_ratio: float = 0.66
    min_token_index: int = 50
    stories_per_topic: int = 2
    max_new_tokens: int = 220
    neutral_samples: int = 80
    neutral_variance_ratio: float = 0.5
    emotions: List[str] = field(default_factory=lambda: DEFAULT_EMOTIONS.copy())
    topics: List[str] = field(default_factory=lambda: DEFAULT_TOPICS.copy())
    output_npz: str = "outputs/emotion_vectors.npz"
    output_meta: str = "outputs/emotion_vectors.meta.json"


@dataclass
class AnalyzeConfig:
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    vector_path: str = "outputs/emotion_vectors.npz"
    layer_ratio: float = 0.66
