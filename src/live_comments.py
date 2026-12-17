"""Simulated social media live-stream comment generator for offline/demo mode."""

from __future__ import annotations

import random
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

SIMULATED_AUTHORS = [
    "TechCraft_Live",
    "PriyaStreamz",
    "Arjun_Codes",
    "MayaVlogs",
    "StreamWatcher99",
    "RohanGaming",
    "Neha_Creates",
    "DevByte_IN",
    "KaranPlays",
    "Ananya_UI",
    "PixelHunter",
    "CodePulse",
]

# Realistic live-stream comments covering negation, emojis, slang, praise, criticism, and questions.
SIMULATED_COMMENTS_POOL: list[tuple[str, str]] = [
    # Positive / enthusiastic / negation-flipped positive
    ("This explanation is actually super clear, thank you!!", "Positive"),
    ("Not gonna lie, I thought this would be boring, but this demo is awesome 🔥", "Positive"),
    ("Audio and video quality are crisp today! Great stream 👏", "Positive"),
    ("Wait that architecture diagram finally made transformers click for me!", "Positive"),
    ("Love how you debugged that live instead of hiding errors 💯", "Positive"),
    ("Not bad at all! Best coding stream I've watched this week.", "Positive"),
    ("Huge W on the real-time latency, super smooth!", "Positive"),
    ("Subscribed right away, your pacing is really helpful 🙌", "Positive"),
    # Negative / frustrated / critical
    ("The mic is echoing badly and I can barely hear what you are saying", "Negative"),
    ("Why is the screen so blurry? Please fix the resolution, can't read the code.", "Negative"),
    ("Honestly this section feels rushed and nothing is working properly.", "Negative"),
    ("Stop ignoring the chat questions, this is getting frustrating 😤", "Negative"),
    ("The stream keeps buffering every 10 seconds, unwatchable right now.", "Negative"),
    ("Not happy with how this API error was brushed off without explaining.", "Negative"),
    ("Bro the background noise is way too loud, awful audio setup.", "Negative"),
    # Neutral / questions / factual / status checks
    ("What Python version and PyTorch release are you running right now?", "Neutral"),
    ("Just joined the stream, which dataset are we testing on?", "Neutral"),
    ("Can you share the GitHub repo link in the description after the stream?", "Neutral"),
    ("Is the replay going to stay up on the channel later tonight?", "Neutral"),
    ("Checking in from Bengaluru, watching on mobile.", "Neutral"),
    ("Wait what batch size did you set for DistilBERT?", "Neutral"),
    ("Are you using Streamlit or Dash for the dashboard frontend?", "Neutral"),
    ("Timestamp check: starting the live evaluation section now.", "Neutral"),
]


@dataclass
class LiveComment:
    """Standard comment payload shared by simulated and YouTube Live collectors."""

    comment_id: str
    author: str
    text: str
    timestamp: str
    source: str
    is_simulated: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SimulatedLiveCommentGenerator:
    """Generates realistic live-stream comments with optional sentiment wave shifts."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._index = 0

    def next_comment(self, mood_bias: str | None = None) -> LiveComment:
        """Return one simulated live-stream comment clearly marked as simulated.

        Args:
            mood_bias: Optional 'Positive', 'Negative', 'Neutral', or None for balanced random.
        """
        candidates = SIMULATED_COMMENTS_POOL
        if mood_bias in {"Positive", "Negative", "Neutral"}:
            biased = [item for item in SIMULATED_COMMENTS_POOL if item[1] == mood_bias]
            if biased and self._rng.random() < 0.72:
                candidates = biased

        text, _ = self._rng.choice(candidates)
        author = self._rng.choice(SIMULATED_AUTHORS)
        self._index += 1
        now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        return LiveComment(
            comment_id=f"sim-{self._index}-{uuid.uuid4().hex[:6]}",
            author=author,
            text=text,
            timestamp=now,
            source="Simulated Stream",
            is_simulated=True,
        )

    def next_batch(self, count: int = 3, mood_bias: str | None = None) -> list[LiveComment]:
        """Generate `count` simulated comments."""
        safe_count = max(1, min(count, 25))
        return [self.next_comment(mood_bias=mood_bias) for _ in range(safe_count)]
