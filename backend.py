import argparse
import base64
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


ENV_FILE = Path(__file__).with_name(".env")
MAX_RESPONSE_BYTES = 1024 * 1024


class BackendError(RuntimeError):
    pass


def _read_settings() -> tuple[str, str, str]:
    try:
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        lines = []

    values = {}
    for line in lines:
        name, separator, value = line.partition("=")
        if separator and not name.lstrip().startswith("#"):
            values[name.strip()] = value.strip()

    names = ("UNSLOTH_BASE_URL", "UNSLOTH_MODEL_ID", "UNSLOTH_API_KEY")
    settings = tuple(os.environ.get(name, values.get(name, "")).strip() for name in names)
    if not all(settings):
        raise BackendError("Set UNSLOTH_BASE_URL, UNSLOTH_MODEL_ID and UNSLOTH_API_KEY.")
    base_url, model_id, api_key = settings
    return base_url.rstrip("/"), model_id, api_key


MAX_IMAGE_BYTES = 8 * 1024 * 1024


def chat(prompt: str, *, image_png: bytes | None = None, timeout: float = 120,
         max_tokens: int | None = None, thinking: bool = True) -> str:
    """Send one prompt to Unsloth Studio.

    `thinking=False` disables the model's reasoning channel. LFM3-VL otherwise emits
    thousands of reasoning tokens before a short answer, which dominates latency
    (~30-60 s versus ~1 s for a routing call).
    `max_tokens` caps the reply for the same reason.
    """
    base_url, model_id, api_key = _read_settings()
    if not api_key.isascii() or any(not 33 <= ord(char) <= 126 for char in api_key):
        raise BackendError("Set UNSLOTH_API_KEY to a valid Unsloth Studio API key.")
    if not prompt.strip():
        raise ValueError("The prompt must not be empty.")

    url = urlsplit(base_url)
    if (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or url.username is not None
        or url.path != "/v1"
        or url.query
        or url.fragment
    ):
        raise BackendError("UNSLOTH_BASE_URL must use http://127.0.0.1:<port>/v1.")

    if image_png is not None:
        if not image_png:
            raise ValueError("The image must not be empty.")
        if len(image_png) > MAX_IMAGE_BYTES:
            raise ValueError("The image exceeds the 8 MiB limit.")
        content: str | list[dict] = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(image_png).decode("ascii")
                },
            },
        ]
    else:
        content = prompt

    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "stream": False,
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if not thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    connection = HTTPConnection(url.hostname, url.port, timeout=timeout)
    try:
        connection.request("POST", f"{url.path}/chat/completions", body, headers)
        response = connection.getresponse()
        if response.status in (401, 403):
            raise BackendError("Unsloth rejected the API key or its permissions.")
        if response.status == 404:
            raise BackendError(f"Unsloth could not find the endpoint or model {model_id}.")
        if response.status != 200:
            raise BackendError(f"Unsloth returned HTTP {response.status}.")
        raw_response = response.read(MAX_RESPONSE_BYTES + 1)
    except (OSError, HTTPException) as error:
        raise BackendError(f"Could not complete the request to Unsloth at {base_url}.") from error
    finally:
        connection.close()

    if len(raw_response) > MAX_RESPONSE_BYTES:
        raise BackendError("Unsloth response exceeded 1 MiB.")
    try:
        answer = json.loads(raw_response)["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise BackendError("Unsloth returned an invalid chat response.") from error
    if not isinstance(answer, str) or not answer.strip():
        raise BackendError("Unsloth returned no answer text.")
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a text prompt to Unsloth Studio.")
    parser.add_argument("prompt")
    args = parser.parse_args()
    try:
        print(chat(args.prompt))
    except (BackendError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
