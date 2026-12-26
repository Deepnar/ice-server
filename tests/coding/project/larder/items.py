"""An item is a dict: name, barcode (text), shelf, count, wanted (how many there should be), price (cents), best_before (date), frozen (bool)."""
import json


def load(path):
    with open(path) as f:
        return json.load(f)


def search(items, text):
    """Items whose name contains *text*, whatever the case."""
    return [i for i in items if text in i["name"].lower()]
