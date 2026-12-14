"""Run with a local JPEG path or omit the path to describe a public photo."""
import sys
from base64 import b64encode
from pathlib import Path

from onyx_database import AiChatMessage, onyx


def main() -> None:
    url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
    if len(sys.argv) > 1:
        url = "data:image/jpeg;base64," + b64encode(Path(sys.argv[1]).read_bytes()).decode("ascii")
    message: AiChatMessage = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the photo in one sentence."},
            {"type": "image_url", "image_url": {"url": url, "detail": "auto"}},
        ],
    }
    response = onyx.init().ai.chat({"model": "tier:fast:codex", "messages": [message]})
    print(response["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()
