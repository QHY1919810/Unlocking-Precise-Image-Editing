"""Read-only search over the reviewed offline research cards."""
import argparse
import json
from pathlib import Path


def search(terms=(), *, entry_id=None):
    """Find cards matching all terms, optionally restricted to an exact ID."""
    cards = json.loads(Path(__file__).with_name("entries.json").read_text(encoding="utf-8"))
    words = [word.casefold() for term in terms for word in term.split()]
    result = []
    for card in cards:
        if card["scope"] != "offline" or entry_id is not None and card["id"] != entry_id:
            continue
        fields = (card["id"], card["problem"], card["when"],
                  *card["keywords"], *card["callables"])
        haystack = " ".join(fields).casefold()
        if all(word in haystack for word in words):
            result.append(card)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terms", nargs="*", help="symptoms, aliases or callable names")
    parser.add_argument("--id", help="exact card ID")
    parser.add_argument("--json", action="store_true", help="print the complete matching records")
    args = parser.parse_args()
    cards = search(args.terms, entry_id=args.id)
    if args.json:
        print(json.dumps(cards, indent=2))
        return
    if not cards:
        print("No match. Try fewer terms or list all cards without arguments.")
    for card in cards:
        print(f'[{card["id"]}] {card["problem"]}')
        for key in ("when", "method", "limits", "check", "evidence", "guide", "tests"):
            print(f'  {key.title()}  {card[key]}')
        print("  Callables  " + ", ".join(card["callables"]))


if __name__ == "__main__":
    main()
