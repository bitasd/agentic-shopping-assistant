"""Seeded synthetic catalog + carts with realistic co-purchase structure.

Design:
- 5 categories x 5 product types x 12 products = 300 products.
- Each category has one or two "anchor" types (e.g. espresso machine) and accessory types
  (e.g. grinder, beans). Carts are generated around an anchor, then accessories are added
  with type-level probabilities, plus a few cross-category links and random noise.
- Within a type, products have Zipf-like popularity, so specific item pairs recur often
  enough for item-item co-occurrence to be meaningful.

Everything is driven by a single numpy Generator, so output is fully reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path("data")

# type -> (price range, attribute generators). Attributes are type-specific on purpose:
# the comparison table in the agent is built from them.
CATALOG_SPEC: dict[str, dict[str, dict]] = {
    "audio": {
        "over-ear headphones": {"price": (60, 400), "anchor": True},
        "wireless earbuds": {"price": (30, 280), "anchor": True},
        "bluetooth speaker": {"price": (25, 300), "anchor": False},
        "headphone case": {"price": (10, 40), "anchor": False},
        "audio cable": {"price": (6, 30), "anchor": False},
    },
    "coffee": {
        "espresso machine": {"price": (120, 900), "anchor": True},
        "burr grinder": {"price": (40, 350), "anchor": False},
        "coffee beans": {"price": (10, 30), "anchor": False},
        "milk frother": {"price": (20, 120), "anchor": False},
        "ceramic mug": {"price": (8, 35), "anchor": False},
    },
    "fitness": {
        "yoga mat": {"price": (18, 120), "anchor": True},
        "adjustable dumbbells": {"price": (80, 450), "anchor": True},
        "resistance bands": {"price": (10, 45), "anchor": False},
        "foam roller": {"price": (15, 60), "anchor": False},
        "water bottle": {"price": (10, 45), "anchor": False},
    },
    "camera": {
        "mirrorless camera": {"price": (500, 2500), "anchor": True},
        "camera lens": {"price": (150, 1500), "anchor": False},
        "sd card": {"price": (12, 90), "anchor": False},
        "tripod": {"price": (25, 250), "anchor": False},
        "camera bag": {"price": (30, 180), "anchor": False},
    },
    "gaming": {
        "gaming console": {"price": (250, 600), "anchor": True},
        "wireless controller": {"price": (40, 180), "anchor": False},
        "gaming headset": {"price": (30, 250), "anchor": False},
        "charging dock": {"price": (15, 60), "anchor": False},
        "video game": {"price": (20, 70), "anchor": False},
    },
}

# anchor type -> [(accessory type, probability of being added)]
COMPLEMENTS: dict[str, list[tuple[str, float]]] = {
    "over-ear headphones": [("headphone case", 0.55), ("audio cable", 0.35)],
    "wireless earbuds": [("headphone case", 0.30), ("bluetooth speaker", 0.10)],
    "espresso machine": [
        ("burr grinder", 0.60), ("coffee beans", 0.70), ("milk frother", 0.35),
        ("ceramic mug", 0.40),
    ],
    "yoga mat": [("resistance bands", 0.45), ("foam roller", 0.40), ("water bottle", 0.35)],
    "adjustable dumbbells": [("resistance bands", 0.35), ("water bottle", 0.30)],
    "mirrorless camera": [
        ("sd card", 0.75), ("camera lens", 0.40), ("camera bag", 0.45), ("tripod", 0.30),
    ],
    "gaming console": [
        ("wireless controller", 0.60), ("video game", 0.80), ("gaming headset", 0.35),
        ("charging dock", 0.30),
    ],
}
# Weak cross-category links (people buying workout gear also buy earbuds, etc.)
CROSS_LINKS: dict[str, list[tuple[str, float]]] = {
    "yoga mat": [("wireless earbuds", 0.10)],
    "adjustable dumbbells": [("wireless earbuds", 0.12)],
    "gaming console": [("audio cable", 0.05)],
    "espresso machine": [("water bottle", 0.03)],
}

BRANDS = {
    "audio": ["Sonora", "Auralis", "BassForge", "Quietude"],
    "coffee": ["Crema & Co", "Baristo", "BeanCraft", "Morning Ritual"],
    "fitness": ["FlexCore", "IronPeak", "ZenStride", "Pulse"],
    "camera": ["Lumora", "Aperta", "ShutterLab", "Vantage"],
    "gaming": ["PixelForge", "Nexa", "Respawn Gear", "Arcadia"],
}
ADJECTIVES = ["Pro", "Lite", "Max", "Air", "Studio", "Classic", "Elite", "Go", "Prime", "Flex"]

REVIEW_TEMPLATES = {
    "good": [
        "Excellent {aspect}, exactly what I needed.",
        "Really impressed by the {aspect}. Would buy again.",
        "Great value for the price; the {aspect} stands out.",
        "Solid build and the {aspect} is better than expected.",
    ],
    "mixed": [
        "The {aspect} is fine, but nothing special.",
        "Decent overall, though the {aspect} could be better.",
        "Works as described; {aspect} is average for this price.",
    ],
    "bad": [
        "Disappointed with the {aspect}.",
        "The {aspect} stopped meeting expectations after a few weeks.",
        "Would not recommend; the {aspect} is weak.",
    ],
}


def _attributes(ptype: str, rng: np.random.Generator, tier: float) -> dict:
    """Type-specific attributes. `tier` in [0,1] correlates attributes with price."""
    r = lambda lo, hi: round(float(lo + (hi - lo) * np.clip(tier + rng.normal(0, 0.15), 0, 1)))  # noqa: E731
    color = str(rng.choice(["black", "white", "silver", "blue", "green", "red"]))
    match ptype:
        case "over-ear headphones":
            return {"noise_cancelling": bool(tier > 0.4), "battery_hours": r(15, 60),
                    "weight_g": r(320, 220), "color": color}
        case "wireless earbuds":
            return {"noise_cancelling": bool(tier > 0.5), "battery_hours": r(4, 12),
                    "water_resistance": str(rng.choice(["IPX4", "IPX5", "IP57"])), "color": color}
        case "bluetooth speaker":
            return {"battery_hours": r(6, 30), "waterproof": bool(rng.random() < 0.6),
                    "output_w": r(5, 60), "color": color}
        case "headphone case":
            return {"hard_shell": bool(rng.random() < 0.7), "color": color}
        case "audio cable":
            return {"length_m": float(rng.choice([1.0, 1.5, 2.0, 3.0])),
                    "connector": str(rng.choice(["3.5mm", "USB-C", "Lightning"]))}
        case "espresso machine":
            return {"pressure_bar": r(9, 19), "built_in_grinder": bool(tier > 0.6),
                    "water_tank_l": round(1.0 + 1.5 * tier, 1), "milk_wand": bool(tier > 0.3)}
        case "burr grinder":
            return {"grind_settings": r(15, 60), "burr_type": "flat" if tier > 0.5 else "conical"}
        case "coffee beans":
            return {"roast": str(rng.choice(["light", "medium", "dark"])), "weight_g": 1000
                    if tier > 0.6 else 500, "origin": str(rng.choice(
                        ["Ethiopia", "Colombia", "Brazil", "Guatemala", "Kenya"]))}
        case "milk frother":
            return {"heats_milk": bool(tier > 0.3), "capacity_ml": r(150, 500)}
        case "ceramic mug":
            return {"capacity_ml": r(250, 450), "dishwasher_safe": bool(rng.random() < 0.8),
                    "color": color}
        case "yoga mat":
            return {"thickness_mm": r(3, 8), "material": str(rng.choice(["TPE", "PVC",
                    "natural rubber", "cork"])), "non_slip": bool(tier > 0.3)}
        case "adjustable dumbbells":
            return {"max_weight_kg": r(10, 40), "increments_kg": 2.5 if tier > 0.5 else 5.0}
        case "resistance bands":
            return {"pieces": int(rng.choice([3, 5, 11])), "max_resistance_kg": r(10, 60)}
        case "foam roller":
            return {"length_cm": int(rng.choice([30, 45, 90])),
                    "textured": bool(rng.random() < 0.5)}
        case "water bottle":
            return {"capacity_ml": int(rng.choice([500, 750, 1000])),
                    "insulated": bool(tier > 0.4), "color": color}
        case "mirrorless camera":
            return {"megapixels": r(20, 61), "sensor": "full-frame" if tier > 0.5 else "APS-C",
                    "video": "8K" if tier > 0.85 else "4K", "ibis": bool(tier > 0.35)}
        case "camera lens":
            return {"focal_length": str(rng.choice(["24-70mm", "50mm", "85mm", "70-200mm",
                    "16-35mm"])), "max_aperture": str(rng.choice(["f/1.4", "f/1.8", "f/2.8",
                                                                   "f/4"]))}
        case "sd card":
            return {"capacity_gb": int(rng.choice([64, 128, 256, 512])),
                    "speed_class": "V90" if tier > 0.5 else "V30"}
        case "tripod":
            return {"max_height_cm": r(120, 180), "weight_kg": round(2.5 - 1.5 * tier, 1),
                    "material": "carbon fiber" if tier > 0.6 else "aluminum"}
        case "camera bag":
            return {"capacity_l": r(8, 30), "weatherproof": bool(tier > 0.4)}
        case "gaming console":
            return {"storage_gb": int(rng.choice([512, 1000, 2000])),
                    "max_resolution": "8K" if tier > 0.8 else "4K", "disc_drive": bool(tier > 0.5)}
        case "wireless controller":
            return {"battery_hours": r(8, 40), "haptics": bool(tier > 0.4), "color": color}
        case "gaming headset":
            return {"wireless": bool(tier > 0.4), "surround": bool(tier > 0.5),
                    "mic": "detachable" if tier > 0.5 else "boom"}
        case "charging dock":
            return {"slots": int(rng.choice([2, 4])), "led_indicator": bool(rng.random() < 0.7)}
        case "video game":
            return {"genre": str(rng.choice(["RPG", "racing", "shooter", "puzzle", "sports",
                    "platformer"])), "multiplayer": bool(rng.random() < 0.6)}
    raise ValueError(ptype)


def _reviews(rating: float, ptype: str, rng: np.random.Generator) -> list[str]:
    aspects = {"audio": ["sound quality", "battery life", "comfort", "bass"],
               "default": ["build quality", "value", "ease of use", "design"]}
    pool = aspects["audio"] if ptype in ("over-ear headphones", "wireless earbuds") \
        else aspects["default"]
    out = []
    for _ in range(int(rng.integers(2, 4))):
        bucket = "good" if rng.random() < (rating - 2.5) / 2.5 else (
            "mixed" if rng.random() < 0.6 else "bad")
        tmpl = REVIEW_TEMPLATES[bucket][int(rng.integers(len(REVIEW_TEMPLATES[bucket])))]
        out.append(tmpl.format(aspect=str(rng.choice(pool))))
    return out


def generate_catalog(rng: np.random.Generator, per_type: int = 12) -> pd.DataFrame:
    rows = []
    pid = 1
    for category, types in CATALOG_SPEC.items():
        for ptype, spec in types.items():
            lo, hi = spec["price"]
            for _ in range(per_type):
                tier = float(rng.random())
                brand = str(rng.choice(BRANDS[category]))
                price = round(lo + (hi - lo) * tier ** 1.3 * rng.uniform(0.85, 1.0), 2)
                price = max(lo, price) - 0.01  # x.99 pricing
                rating = round(float(np.clip(3.2 + 1.5 * tier + rng.normal(0, 0.4), 1.5, 5.0)), 1)
                adj = str(rng.choice(ADJECTIVES))
                model = f"{chr(65 + int(rng.integers(26)))}{int(rng.integers(10, 99))}"
                rows.append({
                    "id": f"P{pid:04d}",
                    "title": f"{brand} {adj} {ptype.title()} {model}",
                    "category": category,
                    "product_type": ptype,
                    "brand": brand,
                    "price": round(price, 2),
                    "rating": rating,
                    "attributes": json.dumps(_attributes(ptype, rng, tier)),
                    "reviews": _reviews(rating, ptype, rng),
                    "in_stock": bool(rng.random() < 0.85),
                })
                pid += 1
    return pd.DataFrame(rows)


def generate_carts(catalog: pd.DataFrame, rng: np.random.Generator,
                   n_carts: int = 3000) -> pd.DataFrame:
    by_type = {t: g["id"].tolist() for t, g in catalog.groupby("product_type")}
    # Zipf-ish popularity within each type so specific pairs recur.
    pop = {t: (w := 1.0 / np.arange(1, len(ids) + 1) ** 1.1) / w.sum()
           for t, ids in by_type.items()}
    # Fixed random permutation so "popular" isn't just "lowest id".
    for t in by_type:
        by_type[t] = list(rng.permutation(by_type[t]))
    anchors = [t for types in CATALOG_SPEC.values() for t, s in types.items() if s["anchor"]]

    def pick(ptype: str) -> str:
        return str(rng.choice(by_type[ptype], p=pop[ptype]))

    rows = []
    for cart_id in range(n_carts):
        anchor = str(rng.choice(anchors))
        items = {pick(anchor)}
        for acc, p in COMPLEMENTS.get(anchor, []) + CROSS_LINKS.get(anchor, []):
            if rng.random() < p:
                items.add(pick(acc))
        if rng.random() < 0.25:  # noise: an unrelated item
            items.add(str(rng.choice(catalog["id"])))
        for item in items:
            rows.append({"cart_id": f"C{cart_id:05d}", "product_id": item})
    return pd.DataFrame(rows)


def main(out_dir: Path = DATA_DIR, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    catalog = generate_catalog(rng)
    carts = generate_carts(catalog, rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(out_dir / "catalog.parquet", index=False)
    carts.to_parquet(out_dir / "carts.parquet", index=False)
    print(f"catalog: {len(catalog)} products -> {out_dir / 'catalog.parquet'}")
    print(f"carts:   {carts['cart_id'].nunique()} carts, {len(carts)} rows -> "
          f"{out_dir / 'carts.parquet'}")
    return catalog, carts


if __name__ == "__main__":
    main()
