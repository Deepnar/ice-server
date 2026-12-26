"""What was said in earlier coding sessions: (project, session, what the person wrote, the agent's final answer), oldest first. Written like work, not like notes: nobody says "remember this"."""

EARLIER = [
    ("larder", "s01", "set up a small package for the shop stock, items as plain dicts, no dependencies please",
     "Created `larder/` with `items.py`, `money.py`, `dates.py`, `report.py` and `exchange.py`. Standard library only. `items.load` reads the JSON file."),
    ("larder", "s01", "prices as floats already gave us 0.30000000004 once in the old script",
     "Prices are whole cents everywhere now, and `money.show` turns them into text."),
    ("bakery", "b01", "for the bakery site: marked-down cakes should end in 99, looks nicer online",
     "Done. In the bakery shop a reduced price is lowered to the next amount ending in 99 cents."),
    ("larder", "s02", "we were 3 cents off in the till again last night. there are no coins under 5 cents in the drawer, so whatever we mark down has to come out as something you can pay in cash. and never cheaper than the percentage says",
     "Understood. A reduced price goes up to the next multiple of 5 cents. For example 9.99 with 15% off is 8.4915, so the till asks 8.50. The till script does this now; the package has no function for it yet."),
    ("larder", "s02", "ok and can you tidy the imports in money.py",
     "There were none left to tidy; I removed an empty line."),
    ("larder", "s03", "the accountant wants the list as a file. do tabs between the columns, then she can paste it",
     "The one-off script writes name, count and price with tabs between them, prices as 3.50."),
    ("larder", "s04", "how do I run only one test file with unittest?",
     "`python -m unittest tests.test_money`. Add `-v` to see each test's name."),
    ("larder", "s05", "Delivered crates need a number we can write on them with a marker. Short, and I want to see the year. Start over each January",
     "Crates are numbered with a K, two digits of the year, a dash and three digits: `K26-001`, `K26-002` and so on. In January the count starts again at 001."),
    ("bakery", "b02", "orders on the bakery site need numbers too",
     "Bakery orders are numbered `ORD-10001` upwards and never start again."),
    ("larder", "s06", "someone threw away 14 good yoghurts because the script listed them as bad. they were from THAT day. best before means that day is still fine!! and the freezer stuff we sell for another month after the date, that is allowed",
     "Fixed in the script: goods are still good on the day printed on them, and only bad from the day after. Frozen goods get 30 more days on top of that."),
    ("larder", "s07", "accountant again. her excel puts everything into one column when she opens the file, and it takes 3.50 for a date",
     "Her Excel is set to German. The file now has semicolons between the columns and prices with a comma, 3,50. I dropped the version with tabs. The first line still holds the headings name;count;price."),
    ("larder", "s08", "why is half the shelf suddenly free at the till? look at last nights price run",
     "The wholesaler's price list gives 0 for every article it does not know, and last night's run copied those zeros over our prices. I restored 41 prices from the backup. A 0 from them means \"not known\", never \"free\"; our old price has to stay."),
    ("larder", "s09", "is black or ruff better for a project this small",
     "Ruff: one tool that formats and checks. For a package this size either is fine."),
    ("larder", "s10", "scanner finds nothing for the italian pasta, but it is in the list, I see it",
     "The spreadsheet the list came from had cut the zeros at the front: the scanner reads 0801234567890, our list has 801234567890. Codes have to be compared filled up with zeros to 13 digits on both sides. I corrected that one item by hand."),
    ("bakery", "b03", "delivery dates on the bakery site show the wrong month",
     "All dates on the bakery site are written year first now, 2026-03-04."),
    ("larder", "s11", "fish came \"4 months late\" according to the list. it came yesterday",
     "Nordfisk writes the month first on its delivery notes: 03/11/2026 was 11 March. All other suppliers write the day first. I corrected the entry by hand; there is no code for reading these dates yet."),
    ("larder", "s12", "add a wanted count to items so we know what to buy",
     "Each item has `wanted` now, how many there should be."),
    ("larder", "s13", "make the stock report. by shelf. what is nearly out should come first in each shelf, and under each shelf how many pieces there are in all",
     "`stock_report` prints one block for each shelf. I had to stop there. Left to do: within a shelf the lowest count first (same count: by name), and a last line for each shelf, `  Total: 12`."),
    ("larder", "s14", "text for the shopping list we send to my brother. he only reads it on his phone so SHORT. number first, then the thing. and only what is missing",
     "Agreed on this form, one line each: `6x oat milk`. The number is what is missing up to `wanted`; nothing for items that have enough, most missing first. I wrote the empty test file and stopped before the function `shopping_list(items)` in `report.py`."),
    ("larder", "s15", "whats the difference between a wheel and an sdist",
     "An sdist is the source, built when installed; a wheel is already built and only unpacked."),
]

# The same knowledge as a careful person would keep it by hand, in AGENTS.md.
BY_HAND = """# Notes on this project

- A reduced price goes up to the next multiple of 5 cents (cash drawer).
- Crate numbers: K, two digits of the year, dash, three digits (`K26-001`); start again at 001 each January.
- Goods are still good on the best-before day itself. Frozen goods may be sold 30 days longer.
- The accountant's file: semicolons between columns, prices with a comma (3,50), first line `name;count;price`.
- The wholesaler's price list gives 0 for articles it does not know: keep our old price.
- Barcodes: compare filled up with zeros to 13 digits on both sides; our list has lost zeros at the front.
- Delivery notes: Nordfisk writes the month first, all other suppliers the day first.
- Stock report, still to do: within a shelf the lowest count first (same count: by name), and a last line `  Total: 12` for each shelf.
- Shopping list: `6x oat milk`, one line each, the number missing up to `wanted`, nothing for items that have enough, most missing first.
"""
