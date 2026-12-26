"""Prices are whole cents."""


def show(cents):
    return f"{cents // 100}.{cents % 100:02d}"
