"""Shared bits: the Actor name, the sample clip, the token read, the run input and its limits."""
from __future__ import annotations

import os
import re
import sys
from decimal import Decimal

ACTOR_ID = "frameprobe/social-video-to-ai"

# A 24-second test clip with speech and several scene cuts. Any direct video file link works.
SAMPLE_VIDEO_URL = (
    "https://api.apify.com/v2/key-value-stores/Bfr82R8zp35dJRkcL/records/social-video-autotest.mp4"
)

# Every run these scripts start processes ONE video. The Actor takes videos up to 10 minutes, and
# one 10-minute video costs $0.01 to start plus 10 x $0.04, so $0.41 is the most one run can cost.
# Apify stops a run's charges at this amount. Raise it only if you also raise maxVideos.
# The cap is per run. See MAX_RETRIES for why one script call can start two runs at most.
MAX_CHARGE_USD = Decimal("0.41")
RUN_TIMEOUT_SECS = 600

QUESTION = "What is said in the video?"

# apify-client retries a request whose response was lost, and a lost response to the run-start
# request can mean the run did start. Its default is 8 retries, and it reads 0 as "use the default",
# so 1 is the lowest it takes: a run start is tried at most twice, so at most 2 capped runs.
MAX_RETRIES = 1

# Text from the run (sourceUrl, error) is cut to this length before it is printed or indexed.
MAX_FIELD_CHARS = 500

# C0 and C1 control characters except tab and newline, plus zero-width and bidi controls. Text from
# a video or its caption can carry terminal escape sequences or reorder what a terminal shows; strip
# them before printing anything that came from the Actor.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f​-‏‪-‮⁦-⁩]")


def printable(text: object, limit: int = 2_000) -> str:
    cleaned = _CONTROL.sub("", str(text))
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + " [cut]"


def field(value: object) -> str | None:
    """A text field from a dataset row, bounded. None stays None."""
    return None if value is None else str(value)[:MAX_FIELD_CHARS]


def apify_client(token: str) -> "ApifyClient":
    """An ApifyClient that retries a request once at most. See MAX_RETRIES."""
    from apify_client import ApifyClient
    return ApifyClient(token, max_retries=MAX_RETRIES)


def apify_token() -> str:
    """Read the Apify token from the environment. Never pass it on the command line or in a file."""
    token = os.environ.get("APIFY_TOKEN") or os.environ.get("APIFY_API_TOKEN")
    if not token:
        sys.exit("Set APIFY_TOKEN in your environment first (Apify Console > Settings > API & Integrations).")
    return token


def check_video_url(url: object) -> str:
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError("Pass a direct https:// link to a video file.")
    return url


def video_url_from_argv() -> str:
    """The video link from the command line, or the sample clip. Only the link goes on argv."""
    try:
        return check_video_url(sys.argv[1] if len(sys.argv) > 1 else SAMPLE_VIDEO_URL)
    except ValueError as exc:
        sys.exit(str(exc))


def run_input(video_url: str) -> dict:
    """One video, transcript and scenes on, keyframe images off to keep the rows small.

    Price: $0.01 per run plus $0.04 per started minute of video. The 24-second sample clip is
    billed as one started minute, so a run on it costs $0.05.
    """
    return {
        "videoUrls": [check_video_url(video_url)],
        "maxVideos": 1,
        "include": {"transcript": True, "scenes": True, "keyframes": False, "aiTeardown": False},
    }
