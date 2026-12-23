"""
Core - text utilities for Turkish product reviews.
- Turkish-aware lowercasing
- Splitting reviews into clauses
- Detecting which product aspects (camera, battery, price ...) a clause talks about
"""
import re

# Aspect (English display name) -> Turkish keywords for phones. Change this dictionary for other product categories.
ASPECTS = {
    "Camera": ["kamera", "fotoğraf", "foto", "çekim", "selfie", "zoom"],
    "Battery": ["batarya", "pil", "şarj"],
    "Screen": ["ekran", "parlaklık", "çözünürlük"],
    "Performance": ["performans", "hızlı", "yavaş", "kasma", "kasıyor", "donma", "donuyor", "işlemci", "oyun"],
    "Price": ["fiyat", "pahalı", "ucuz", "fiyat performans", "parasına"],
    "Sound": ["ses", "hoparlör", "kulaklık"],
    "Design": ["tasarım", "şık", "hafif", "ağır", "kasa", "renk"],
    "Low light": ["gece", "düşük ışık", "karanlık", "loş"],
}

# "kamera iyi ama batarya kötü" (camera good but battery bad) -> two separate clauses
_SPLIT = re.compile(r"[.!?;\n]+|\s(?:ama|fakat|ancak|lakin|yalnız|ne var ki)\s")


def tr_lower(text: str) -> str:
    """Turkish-aware lowercasing (I->ı, İ->i). Needed because the training data is lowercase."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def split_clauses(text: str) -> list[str]:
    """Split a review into lowercase clauses on punctuation and contrast conjunctions."""
    return [p.strip() for p in _SPLIT.split(tr_lower(text)) if p and len(p.strip()) > 2]


def find_aspects(clause: str) -> list[str]:
    """Return the aspects whose keywords appear at the start of a word in the clause."""
    found = []
    for aspect, words in ASPECTS.items():
        if any(re.search(rf"\b{re.escape(w)}", clause) for w in words):
            found.append(aspect)
    return found
