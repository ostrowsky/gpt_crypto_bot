"""Build a reviewable Binance Spot snapshot. Run from files with exchangeInfo JSON."""
import json
from pathlib import Path


def select(info, existing):
    preferred = ["USDT", "USD", "USDC", "FDUSD", "BTC", "ETH"]
    choices = {}
    for item in info["symbols"]:
        if item["status"] != "TRADING" or not item.get("isSpotTradingAllowed"):
            continue
        base, quote = item["baseAsset"], item["quoteAsset"]
        sym = item["symbol"]
        if not sym.isalnum() or sym != base + quote:
            raise ValueError(f"Unsupported Spot symbol {sym}")
        rank = preferred.index(quote) if quote in preferred else len(preferred)
        choices.setdefault(base, []).append((rank, sym))
    active = {min(v)[1] for v in choices.values()}
    first = list(dict.fromkeys(s for s in existing if s in active))
    return first + sorted(active.difference(first))


if __name__ == "__main__":
    import sys
    path = Path(__file__).with_name("watchlist.json")
    current = json.loads(path.read_bytes())
    symbols = select(json.loads(Path(sys.argv[1]).read_bytes()), current)
    if not set(current).issubset(symbols):
        raise SystemExit("Review removals and open positions before replacing the watchlist")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(symbols, indent=2)+"\n", encoding="ascii")
    tmp.replace(path)
    print(len(symbols))
