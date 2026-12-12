"""
Step 2: Explore the fashion subset of the catalogue.

Why this step exists
--------------------
Step 1 (01_explore_catalogue.py) showed the dataset is uneven: fashion is the
largest category (about 36k of 117k products), toys has only 146, and about
31% of products have no price. Before choosing fashion as the gift catalogue,
this script answers four questions:

1. Size:       how many fashion products survive basic quality filters?
2. Gift fit:   how many are size-free gifts (jewellery, bags, watches...)?
               Gift buyers rarely know the recipient's size, so these matter most.
3. Text:       how much text does each product have for embeddings?
4. Attributes: which structured attributes already exist in `details`,
               and which will an LLM need to tag at ingest time?

Run:  python ingest/02_explore_fashion.py
Data: Studeni/AMAZON-Products-2023 on Hugging Face (cached after first download).
"""

import json
from collections import Counter

import pandas as pd
from datasets import load_dataset, concatenate_datasets

# Quality filters: a gift finder should only recommend priced, well-rated products.
MIN_RATING = 3.5
MIN_REVIEWS = 10

# Rough keyword check for size-free gift types (the data uses US spelling).
SIZE_FREE_KEYWORDS = [
    "necklace", "bracelet", "earring", "ring", "jewelry", "pendant",
    "watch", "wallet", "bag", "handbag", "purse", "backpack", "tote",
    "scarf", "hat", "beanie", "cap", "gloves", "sunglasses", "belt",
    "keychain", "cufflinks", "tie",
]


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def size(x) -> int:
    """Length of a list, array or string; 0 if empty or missing."""
    if x is None:
        return 0
    try:
        return len(x)
    except TypeError:
        return 0


def parse_details(d) -> dict:
    """`details` can arrive as a dict or a JSON string. Return a dict either way."""
    if isinstance(d, dict):
        return d
    if isinstance(d, str):
        try:
            parsed = json.loads(d)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def load_fashion() -> pd.DataFrame:
    ds = load_dataset("Studeni/AMAZON-Products-2023")
    parts = list(ds.values())
    products = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    heavy = [c for c in ("embeddings", "image") if c in products.column_names]
    df = products.remove_columns(heavy).to_pandas()
    return df[df["main_category"] == "AMAZON FASHION"].copy()


def main() -> None:
    fa = load_fashion()

    section("1. Size: fashion products before and after quality filters")
    print(f"All fashion products:              {len(fa):,}")
    fa["price"] = pd.to_numeric(fa["price"], errors="coerce")
    print(f"With a price:                      {(fa['price'] > 0).sum():,}")
    fa = fa[
        (fa["price"] > 0)
        & (fa["average_rating"] >= MIN_RATING)
        & (fa["rating_number"] >= MIN_REVIEWS)
    ]
    print(f"Priced, rating >= {MIN_RATING}, >= {MIN_REVIEWS} ratings: {len(fa):,}")
    print("\nPrice (USD):")
    print(fa["price"].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(2).to_string())

    section("2. Gift fit: size-free products (keyword estimate)")
    titles = fa["title"].fillna("").str.lower()
    pattern = r"\b(" + "|".join(SIZE_FREE_KEYWORDS) + r")s?\b"
    fa["size_free_guess"] = titles.str.contains(pattern, regex=True)
    share = fa["size_free_guess"].mean()
    print(f"Likely size-free: {fa['size_free_guess'].sum():,} ({share:.0%})")
    matches = titles.str.extract(pattern, expand=False).dropna()
    print("\nMost common size-free types:")
    print(matches.value_counts().head(15).to_string())
    print("\nTop subcategories from the `categories` field:")
    cats = fa["categories"].explode().dropna()
    print(cats.value_counts().head(20).to_string() if len(cats) else "  (field is empty)")

    section("3. Text available for embeddings")
    print(f"With features:     {(fa['features'].map(size) > 0).mean():.0%}")
    print(f"With description:  {(fa['description'].map(size) > 0).mean():.0%}")
    print(f"Median title length (chars): {int(fa['title'].fillna('').str.len().median())}")

    section("4. Attributes already in `details`")
    keys = Counter()
    for d in fa["details"]:
        keys.update(parse_details(d).keys())
    for key, count in keys.most_common(15):
        print(f"  {key:<35} {count / len(fa):.0%}")

    section("Sample products")
    sample = fa.sample(10, random_state=2)
    for _, row in sample.iterrows():
        flag = "size-free" if row["size_free_guess"] else "sized"
        print(f"  ${row['price']:>7.2f} | {row['average_rating']} | {flag:<9} | {str(row['title'])[:70]}")


if __name__ == "__main__":
    main()