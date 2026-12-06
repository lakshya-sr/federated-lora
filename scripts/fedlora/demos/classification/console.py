"""Mount the incident demo and the shared classifier view in the dashboard."""

from pathlib import Path

from ..classifier_console import ClassifierConsole
from .data import DEVICES, examples
from .model import PARAMETERS
from .runtime import ADAPTER, BASE, DEFAULTS, METHODS, RESULTS, compare_predictions


UI = Path(__file__).with_name("ui")


def add_assets(assets: dict) -> None:
    markup, content_type = assets["/"]
    markup = markup.replace(
        b"<!-- DEMO_ASSETS -->",
        b'<link rel="stylesheet" href="/classification.css">\n  <script src="/classification.js" defer></script>',
    )
    markup = markup.replace(b"<!-- DEMO_NAV -->", (UI / "navigation.html").read_bytes().strip())
    markup = markup.replace(b"<!-- DEMO_PANEL -->", (UI / "classification_panel.html").read_bytes())
    assets["/"] = (markup, content_type)
    assets["/classification.js"] = ((UI / "classification.js").read_bytes(), "text/javascript; charset=utf-8")
    assets["/classification.css"] = ((UI / "classification.css").read_bytes(), "text/css; charset=utf-8")


def validate_settings(request: dict) -> dict:
    if not isinstance(request, dict):
        raise ValueError("Send classification settings as a JSON object.")
    values = {name: request.get(name, default) for name, default in DEFAULTS.items()}
    if type(values["rounds"]) is not int or not 1 <= values["rounds"] <= 20:
        raise ValueError("Choose 1–20 rounds.")
    if type(values["seed"]) is not int or not 0 <= values["seed"] < 2**32:
        raise ValueError("Choose an unsigned 32-bit seed.")
    if values["method"] not in METHODS:
        raise ValueError("Choose a supported aggregation method.")
    if type(values["dropout"]) not in (int, float) or not 0 <= values["dropout"] <= 1:
        raise ValueError("Choose a dropout rate between 0 and 100%.")
    return values


def options() -> dict:
    return {
        "defaults": DEFAULTS, "parameters": PARAMETERS,
        "devices": [device.describe() for device in DEVICES], "examples": examples(),
        "title": "Incident routing across desks",
        "description": "Three desks fine-tune a shared classifier on different incident categories.",
        "base": "Pretrained", "items": "reports", "input": "Incident report", "history": "Synthetic holdouts",
    }


CONSOLE = ClassifierConsole(
    "classification", __package__, BASE, ADAPTER, RESULTS, options, validate_settings, compare_predictions,
)
