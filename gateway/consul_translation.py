"""Narrow translation adapter for the stock CONSUL Democracy 2.6.1 template."""
from __future__ import annotations

import hashlib

# Hash of the unmodified remote_translation_prompt before its <input_text> tag.
# Custom instructions, locale variants and mixed-purpose histories pass through.
PREFIX_SHA256 = "3f237574f9565939eeeb1163dd3809b573c694440b86f323447f62c4c536941f"
SUFFIX = "</output_locale>\n<output>Reply ONLY with the translated text.</output>"
LANGUAGES = {"en": "English", "de": "German", "es": "Spanish"}


def _field(content):
    prefix, opening, rest = content.replace("\r\n", "\n").partition("<input_text>")
    if not opening or hashlib.sha256(prefix.encode()).hexdigest() != PREFIX_SHA256:
        return None
    text, split, locale = rest.partition("</input_text>\n<output_locale>")
    if not split or not text.strip() or "<input_text>" in text or "</input_text>" in text:
        return None
    locale = locale.removesuffix("\n")
    if not locale.endswith(SUFFIX):
        return None
    name = LANGUAGES.get(locale.removesuffix(SUFFIX))
    return (text, name) if name else None


def translate_latest_field(body):
    """Adapt only independent translations, keeping all user text in the user role."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not len(messages) % 2:
        return False
    if any(body.get(k) for k in ("tools", "tool_choice", "response_format", "functions")):
        return False
    language = None
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or set(msg) != {"role", "content"} or not isinstance(msg["content"], str):
            return False
        if i % 2:
            if msg["role"] != "assistant":
                return False
            continue
        parsed = _field(msg["content"]) if msg["role"] == "user" else None
        if not parsed or (language and language != parsed[1]):
            return False
        text, language = parsed
    body["messages"] = [
        {"role": "system", "content": f"You are a professional translator. Translate the user text into {language}. "
                                     "Preserve numbers and negations. Output only the translation."},
        {"role": "user", "content": text},
    ]
    body.setdefault("temperature", 0)
    return True
