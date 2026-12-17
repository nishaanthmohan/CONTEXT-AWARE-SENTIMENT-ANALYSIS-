"""YouTube Data API v3 Live Chat collector kept separate from simulated comments."""

from __future__ import annotations

import os
import re
from typing import Any

from src.live_comments import LiveComment
from src.security import sanitize_log_message


class YouTubeAPIError(RuntimeError):
    """Raised on authentication, quota, network, or live-chat lookup failures."""


def extract_video_id(video_input: str) -> str:
    """Extract an 11-character YouTube video ID from a URL or raw ID string."""
    cleaned = (video_input or "").strip()
    if not cleaned:
        raise ValueError("Please provide a YouTube Video ID or URL.")

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", cleaned):
        return cleaned

    patterns = [
        r"(?:v=|/live/|youtu\.be/|/embed/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            return match.group(1)

    raise ValueError(
        f"Could not extract a valid YouTube Video ID from '{video_input}'. "
        "Provide an 11-character ID or standard youtube.com/watch?v=... / youtu.be/... URL."
    )


class YouTubeLiveChatCollector:
    """Polls real YouTube Live Chat messages via the official YouTube Data API v3."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = (api_key or os.getenv("YOUTUBE_API_KEY", "")).strip()
        if not self.api_key:
            raise YouTubeAPIError(
                "YouTube API key is missing. Set YOUTUBE_API_KEY or enter it in the dashboard."
            )

        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise YouTubeAPIError(
                "google-api-python-client is not installed. Run `pip install google-api-python-client`."
            ) from exc

        try:
            self._youtube = build("youtube", "v3", developerKey=self.api_key, cache_discovery=False)
        except Exception as exc:
            safe_msg = sanitize_log_message(str(exc), secrets=[self.api_key])
            raise YouTubeAPIError(f"Failed to initialize YouTube API client: {safe_msg}") from exc

        self._live_chat_id: str | None = None
        self._next_page_token: str | None = None
        self._seen_ids: set[str] = set()

    def connect(self, video_id_or_url: str) -> str:
        """Resolve and cache the activeLiveChatId for a live YouTube broadcast."""
        video_id = extract_video_id(video_id_or_url)
        try:
            response = (
                self._youtube.videos()
                .list(part="liveStreamingDetails,snippet", id=video_id)
                .execute()
            )
        except Exception as exc:
            safe_msg = sanitize_log_message(str(exc), secrets=[self.api_key])
            raise YouTubeAPIError(f"YouTube API request failed while looking up video: {safe_msg}") from exc

        items = response.get("items", [])
        if not items:
            raise YouTubeAPIError(f"No YouTube video found for ID '{video_id}'.")

        details = items[0].get("liveStreamingDetails", {})
        live_chat_id = details.get("activeLiveChatId")
        if not live_chat_id:
            raise YouTubeAPIError(
                f"Video '{video_id}' does not have an active live chat right now "
                "(stream may be offline or chat disabled)."
            )

        self._live_chat_id = live_chat_id
        self._next_page_token = None
        self._seen_ids.clear()
        return live_chat_id

    def fetch_new_comments(self, max_results: int = 50) -> tuple[list[LiveComment], int]:
        """Fetch newly posted live chat messages and return (comments, polling_interval_ms)."""
        if not self._live_chat_id:
            raise YouTubeAPIError("Not connected to a YouTube live chat. Call connect() first.")

        try:
            request = self._youtube.liveChatMessages().list(
                liveChatId=self._live_chat_id,
                part="snippet,authorDetails",
                maxResults=max(1, min(max_results, 200)),
                pageToken=self._next_page_token,
            )
            response: dict[str, Any] = request.execute()
        except Exception as exc:
            safe_msg = sanitize_log_message(str(exc), secrets=[self.api_key])
            raise YouTubeAPIError(f"Failed to poll YouTube live chat messages: {safe_msg}") from exc

        self._next_page_token = response.get("nextPageToken")
        polling_ms = int(response.get("pollingIntervalMillis", 4000))

        comments: list[LiveComment] = []
        for item in response.get("items", []):
            msg_id = str(item.get("id", ""))
            if not msg_id or msg_id in self._seen_ids:
                continue
            self._seen_ids.add(msg_id)

            snippet = item.get("snippet", {})
            author_details = item.get("authorDetails", {})
            message_text = str(snippet.get("displayMessage", "")).strip()
            if not message_text:
                continue

            comments.append(
                LiveComment(
                    comment_id=msg_id,
                    author=str(author_details.get("displayName", "YouTubeUser")),
                    text=message_text,
                    timestamp=str(snippet.get("publishedAt", "")),
                    source="YouTube Live API",
                    is_simulated=False,
                )
            )

        return comments, polling_ms
