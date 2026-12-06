"""Expose the MASSIVE demo and intent examples in the classifier view."""

from ..classifier_console import ClassifierConsole
from .runtime import ADAPTER, BASE, DEFAULTS, RESULTS, compare_predictions, validate


def options() -> dict:
    return {
        "defaults": DEFAULTS, "parameters": 4_377_148, "devices": [],
        "title": "MASSIVE intent classification",
        "description": "English BERT-Tiny uses a shared frozen intent head. Devices adapt it on different MASSIVE domains.",
        "base": "Frozen encoder + linear head", "input": "User request", "items": "utterances",
        "history": "Official MASSIVE validation split",
        "examples": [
            {"label": "Alarm", "text": "Wake me up tomorrow at seven in the morning."},
            {"label": "Weather", "text": "Will it rain this weekend in Mumbai?"},
            {"label": "Music", "text": "Play something by Miles Davis."},
            {"label": "Calendar", "text": "Move my dentist appointment to Friday afternoon."},
        ],
    }


CONSOLE = ClassifierConsole(
    "massive", __package__, BASE, ADAPTER, RESULTS, options, validate, compare_predictions,
)
