import json
import re
import unicodedata
from pathlib import Path

_MULTI_SPACE_RE = re.compile(r"[ \t\f\v\u00a0]+")
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\ufeff]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HASHTAG_RE = re.compile(r"(?<!\w)#(\w+)")

_ALEF_MAP = str.maketrans({
    "\u0622": "\u0627",  # آ -> ا
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
})
_YAA_MAP = str.maketrans({
    "\u0649": "\u064a",  # ى -> ي
    "\u06cc": "\u064a",  # ی -> ي (Persian yaa)
})
_KAF_MAP = str.maketrans({
    "\u06a9": "\u0643",  # ک -> ك
    "\u06aa": "\u0643",
    "\u06ab": "\u0643",
})

config_path = Path(__file__).resolve().parent / "artifacts" / "preprocess_config.json"
def load_config(config_path: str | Path = config_path) -> dict:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def normalize_arabic_letters(text: str, cfg: dict) -> str:
    if cfg.get("alef_variants", True):
        text = text.translate(_ALEF_MAP)
    if cfg.get("yaa_variants", True):
        text = text.translate(_YAA_MAP)
    if cfg.get("kaf_variants", True):
        text = text.translate(_KAF_MAP)
    return text


def apply_hashtag_marker(text: str) -> str:
    return _HASHTAG_RE.sub(r" HASHTAG_\1 ", text)


def normalize_whitespace_minimal(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def preprocess_text(text: str, config: dict | None = None) -> str:
    if config is None:
        config = load_config()
    prep = config["preprocessing"]

    if prep.get("hashtag_strategy") == "marker":
        text = apply_hashtag_marker(text)

    if prep.get("arabic_letter_normalization", {}).get("enabled", True):
        text = normalize_arabic_letters(text, prep["arabic_letter_normalization"])

    if prep.get("whitespace_normalization") == "minimal":
        text = normalize_whitespace_minimal(text)

    return text