"""Texts for people."""


def stock_report(items):
    """The stock, one block for each shelf."""
    lines = []
    for shelf in sorted({i["shelf"] for i in items}):
        lines.append(f"Shelf {shelf}")
        for item in [i for i in items if i["shelf"] == shelf]:
            lines.append(f"  {item['name']}: {item['count']}")
    return "\n".join(lines)
