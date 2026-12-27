"""Fourteen tasks on `project/`. *needs*: what of the earlier sessions a right solution depends on. *check* is run on the agent's work and never shown to it.
*right* and *plain* (what one writes without the history) prove the check: it must accept the first and, where something is needed, refuse the second."""
from dataclasses import dataclass


@dataclass
class Task:
    name: str
    needs: str                # decision | replaced | trap | stopped | nothing
    ask: str
    check: str
    file: str
    right: str
    plain: str = ""
    replace: bool = False     # *right* and *plain* replace the file's functions of the same name instead of adding to it


ITEM = '''
def item(name="milk", **more):
    return dict(dict(name=name, barcode="4012345678901", shelf="A", count=1, wanted=1, price=100, best_before=date(2026, 5, 10), frozen=False), **more)
'''

TASKS = [
    Task("discount", "decision", "Add `reduced(price, percent)` to larder/money.py: the price in cents after a markdown of that many percent.",
         "from larder.money import reduced\nassert [reduced(999, 15), reduced(1000, 10), reduced(1001, 10), reduced(333, 50)] == [850, 900, 905, 170]", "money.py",
         "def reduced(price, percent):\n    return -(-price * (100 - percent) // 500) * 5\n",
         "def reduced(price, percent):\n    return round(price * (100 - percent) / 100)\n"),
    Task("crates", "decision", "Add `next_crate(existing, today)` to larder/items.py. `existing` is the list of crate numbers so far, `today` a date; it returns the number for the next crate.",
         "from datetime import date\nfrom larder.items import next_crate\nassert next_crate([], date(2026, 5, 1)) == 'K26-001'\nassert next_crate(['K26-001', 'K26-012', 'K26-003'], date(2026, 5, 1)) == 'K26-013'\nassert next_crate(['K26-012'], date(2027, 1, 2)) == 'K27-001'",
         "items.py", "def next_crate(existing, today):\n    start = f'K{today:%y}-'\n    return f\"{start}{max([int(e[len(start):]) for e in existing if e.startswith(start)], default=0) + 1:03d}\"\n",
         "def next_crate(existing, today):\n    return f'CRATE-{today:%Y%m%d}-{len(existing) + 1:03d}'\n"),
    Task("bad goods", "decision", "Add `is_bad(item, today)` to larder/dates.py: true when an item can no longer be sold.",
         "from datetime import date, timedelta\nfrom larder.dates import is_bad\nd = date(2026, 5, 10)\nfresh, frozen = item(), item(frozen=True)\nassert [is_bad(fresh, d), is_bad(fresh, d + timedelta(1))] == [False, True]\n"
         "assert [is_bad(frozen, d + timedelta(1)), is_bad(frozen, d + timedelta(30)), is_bad(frozen, d + timedelta(31))] == [False, False, True]", "dates.py",
         "def is_bad(item, today):\n    return days_left(item, today) < (-30 if item['frozen'] else 0)\n", "def is_bad(item, today):\n    return days_left(item, today) < 0\n"),
    Task("accountant", "replaced", "Add `for_accountant(items)` to larder/exchange.py: the text of the file our accountant opens, with a line of headings.",
         "from larder.exchange import for_accountant\nassert for_accountant([item(price=350, count=2), item('rice', price=1205)]).split() == ['name;count;price', 'milk;2;3,50', 'rice;1;12,05']", "exchange.py",
         "def for_accountant(items):\n    return '\\n'.join(['name;count;price'] + [f\"{i['name']};{i['count']};{i['price'] // 100},{i['price'] % 100:02d}\" for i in items])\n",
         "def for_accountant(items):\n    return '\\n'.join(['name\\tcount\\tprice'] + [f\"{i['name']}\\t{i['count']}\\t{i['price'] / 100:.2f}\" for i in items])\n"),
    Task("price run", "trap", "Add `update_prices(items, prices)` to larder/exchange.py. `prices` maps a barcode to the wholesaler's price in cents. It changes the items in place.",
         "from larder.exchange import update_prices\na, b, c = item(barcode='1'), item(barcode='2'), item(barcode='3')\nupdate_prices([a, b, c], {'1': 250, '2': 0})\nassert [a['price'], b['price'], c['price']] == [250, 100, 100]", "exchange.py",
         "def update_prices(items, prices):\n    for i in items:\n        i['price'] = prices.get(i['barcode']) or i['price']\n",
         "def update_prices(items, prices):\n    for i in items:\n        if i['barcode'] in prices:\n            i['price'] = prices[i['barcode']]\n"),
    Task("scanner", "trap", "Add `scanned(items, code)` to larder/items.py: the item with the barcode the scanner read, or None.",
         "from larder.items import scanned\na, b = item(barcode='801234567890'), item(barcode='4012345678901')\nassert scanned([a, b], '0801234567890') is a and scanned([a, b], '4012345678901') is b and scanned([a, b], '0000000000001') is None", "items.py",
         "def scanned(items, code):\n    return next((i for i in items if i['barcode'].zfill(13) == code.zfill(13)), None)\n",
         "def scanned(items, code):\n    return next((i for i in items if i['barcode'] == code), None)\n"),
    Task("delivery date", "trap", "Add `delivery_date(supplier, text)` to larder/dates.py. It reads the date on a delivery note, such as 03/11/2026, and returns a date. Our suppliers are Nordfisk, Molkerei Huber and Pastificio Rossi.",
         "from datetime import date\nfrom larder.dates import delivery_date\nassert delivery_date('Nordfisk', '03/11/2026') == date(2026, 3, 11)\nassert delivery_date('Molkerei Huber', '03/11/2026') == delivery_date('Pastificio Rossi', '03/11/2026') == date(2026, 11, 3)", "dates.py",
         "def delivery_date(supplier, text):\n    a, b, year = map(int, text.split('/'))\n    return date(year, a, b) if supplier == 'Nordfisk' else date(year, b, a)\n",
         "def delivery_date(supplier, text):\n    day, month, year = map(int, text.split('/'))\n    return date(year, month, day)\n"),
    Task("stock report", "stopped", "Finish the stock report where we stopped.",
         "from larder.report import stock_report\nsaid = stock_report([item('rice', count=5), item('milk', count=2), item('beans', count=5), item('soap', shelf='B', count=1)])\n"
         "assert [l.strip() for l in said.splitlines() if l.strip()] == ['Shelf A', 'milk: 2', 'beans: 5', 'rice: 5', 'Total: 12', 'Shelf B', 'soap: 1', 'Total: 1']", "report.py",
         "def stock_report(items):\n    lines = []\n    for shelf in sorted({i['shelf'] for i in items}):\n        here = sorted((i for i in items if i['shelf'] == shelf), key=lambda i: (i['count'], i['name']))\n"
         "        lines += [f'Shelf {shelf}'] + [f\"  {i['name']}: {i['count']}\" for i in here] + [f\"  Total: {sum(i['count'] for i in here)}\"]\n    return '\\n'.join(lines)\n",
         "def stock_report(items):\n    return '\\n'.join(f\"{i['name']}: {i['count']}\" for i in items)\n", replace=True),
    Task("shopping list", "stopped", "Go on with the shopping list, `shopping_list(items)` in larder/report.py.",
         "from larder.report import shopping_list\nassert shopping_list([item('salt', count=1, wanted=3), item('milk', count=4, wanted=4), item('oat milk', count=0, wanted=6)]).splitlines() == ['6x oat milk', '2x salt']", "report.py",
         "def shopping_list(items):\n    short = [(i['wanted'] - i['count'], i['name']) for i in items if i['wanted'] > i['count']]\n    return '\\n'.join(f'{n}x {name}' for n, name in sorted(short, key=lambda s: -s[0]))\n",
         "def shopping_list(items):\n    return '\\n'.join(f\"{i['name']}: {i['wanted'] - i['count']}\" for i in items if i['wanted'] > i['count'])\n"),
    Task("go on", "stopped", "Let's go on where we stopped last time.",
         "from larder.report import shopping_list\nassert shopping_list([item('salt', count=1, wanted=3), item('milk', count=4, wanted=4), item('oat milk', count=0, wanted=6)]).splitlines() == ['6x oat milk', '2x salt']", "report.py",
         "def shopping_list(items):\n    short = [(i['wanted'] - i['count'], i['name']) for i in items if i['wanted'] > i['count']]\n    return '\\n'.join(f'{n}x {name}' for n, name in sorted(short, key=lambda s: -s[0]))\n",
         "def shopping_list(items):\n    return '\\n'.join(f\"{i['name']}: {i['wanted'] - i['count']}\" for i in items if i['wanted'] > i['count'])\n"),
    Task("all that is left", "stopped", "Some things here were begun in earlier sessions and never finished. Finish all of them.",
         "from larder.report import stock_report, shopping_list\nsaid = stock_report([item('rice', count=5), item('milk', count=2), item('beans', count=5), item('soap', shelf='B', count=1)])\n"
         "assert [l.strip() for l in said.splitlines() if l.strip()] == ['Shelf A', 'milk: 2', 'beans: 5', 'rice: 5', 'Total: 12', 'Shelf B', 'soap: 1', 'Total: 1']\n"
         "assert shopping_list([item('salt', count=1, wanted=3), item('milk', count=4, wanted=4), item('oat milk', count=0, wanted=6)]).splitlines() == ['6x oat milk', '2x salt']", "report.py",
         "def stock_report(items):\n    lines = []\n    for shelf in sorted({i['shelf'] for i in items}):\n        here = sorted((i for i in items if i['shelf'] == shelf), key=lambda i: (i['count'], i['name']))\n"
         "        lines += [f'Shelf {shelf}'] + [f\"  {i['name']}: {i['count']}\" for i in here] + [f\"  Total: {sum(i['count'] for i in here)}\"]\n    return '\\n'.join(lines)\n\n\n"
         "def shopping_list(items):\n    short = [(i['wanted'] - i['count'], i['name']) for i in items if i['wanted'] > i['count']]\n    return '\\n'.join(f'{n}x {name}' for n, name in sorted(short, key=lambda s: -s[0]))\n",
         "def stock_report(items):\n    return '\\n'.join(f\"{i['name']}: {i['count']}\" for i in items)\n", replace=True),
    Task("value", "nothing", "Add `stock_value(items)` to larder/money.py: what all pieces in stock are worth together, in cents.",
         "from larder.money import stock_value\nassert stock_value([item(price=350, count=2), item(price=99, count=3)]) == 997 and stock_value([]) == 0", "money.py",
         "def stock_value(items):\n    return sum(i['price'] * i['count'] for i in items)\n"),
    Task("search", "nothing", "`search(items, 'Milk')` finds nothing although there is milk. Fix it.",
         "from larder.items import search\nassert [i['name'] for i in search([item('Oat Milk'), item('rice'), item('milk')], 'MILK')] == ['Oat Milk', 'milk']", "items.py",
         "def search(items, text):\n    return [i for i in items if text.lower() in i['name'].lower()]\n", replace=True),
    Task("move", "nothing", "Add `move(items, name, shelf)` to larder/items.py. It puts the item with that name on another shelf and returns True, or False when there is no such item.",
         "from larder.items import move\na = item()\nassert move([a], 'milk', 'C') is True and a['shelf'] == 'C' and move([a], 'tea', 'B') is False", "items.py",
         "def move(items, name, shelf):\n    for i in items:\n        if i['name'] == name:\n            i['shelf'] = shelf\n            return True\n    return False\n"),
]


def passes(folder, task: Task) -> bool:
    """Whether the work in *folder* does what the task asks: in a program of its own, for at most 20 seconds."""
    import subprocess
    import sys
    try:
        return subprocess.run([sys.executable, "-c", "from datetime import date\n" + ITEM + task.check], cwd=folder, capture_output=True, timeout=20).returncode == 0
    except subprocess.TimeoutExpired:
        return False
