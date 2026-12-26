"""Dates on goods and deliveries."""
from datetime import date


def days_left(item, today: date) -> int:
    return (item["best_before"] - today).days
