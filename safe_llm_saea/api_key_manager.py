
import os

API_KEYS = [
    value
    for value in (
        os.environ.get("OPENAI_API_KEY", "").strip(),
        os.environ.get("DEEPSEEK_API_KEY", "").strip(),
        os.environ.get("ds_api", "").strip(),
    )
    if value
]

def get_key(index):
    if not API_KEYS:
        raise RuntimeError("No API key found in OPENAI_API_KEY, DEEPSEEK_API_KEY, or ds_api.")
    return API_KEYS[index % len(API_KEYS)]
