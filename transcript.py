from youtube_transcript_api import YouTubeTranscriptApi


class YouTubeTranscriptFetcher:
    def __init__(self, video_id: str):
        self._video_id = video_id

    def fetch_text(self) -> str:
        transcript_list = YouTubeTranscriptApi().fetch(
            video_id=self._video_id,
            languages=["en"]
        )
        return " ".join(chunk.text for chunk in transcript_list)
