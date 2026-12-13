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

import ast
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
    """`details` arrives as a string. In this dataset it is a Python dict literal
    (single quotes), which JSON can't read, so try JSON first, then a safe literal parse."""
    if isinstance(d, dict):
        return d
    if isinstance(d, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(d)
                return parsed if isinstance(parsed, dict) else {}
            except (ValueError, SyntaxError):
                continue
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
    core = "|".join(SIZE_FREE_KEYWORDS)
    fa["size_free_guess"] = titles.str.contains(rf"\b(?:{core})s?\b", regex=True)
    share = fa["size_free_guess"].mean()
    print(f"Likely size-free: {fa['size_free_guess'].sum():,} ({share:.0%})")
    matches = titles.str.extract(rf"\b({core})s?\b", expand=False).dropna()
    print("\nMost common size-free types:")
    print(matches.value_counts().head(15).to_string())
    print("\nTop subcategories from the `categories` field:")
    cats = fa["categories"].explode().dropna()
    print(cats.value_counts().head(20).to_string() if len(cats) else "  (field is empty)")

    section("3. Text available for embeddings")
    print(f"With features:     {(fa['features'].map(size) > 0).mean():.0%}")
    print(f"With description:  {(fa['description'].map(size) > 0).mean():.0%}")
    # A list holding only empty strings still has length > 0, so also count real characters.
    def text_chars(x) -> int:
        if x is None:
            return 0
        if isinstance(x, str):
            return len(x.strip())
        try:
            return sum(len(str(item).strip()) for item in x)
        except TypeError:
            return 0
    print(f"Features with real text (20+ chars):    {(fa['features'].map(text_chars) >= 20).mean():.0%}")
    print(f"Description with real text (20+ chars): {(fa['description'].map(text_chars) >= 20).mean():.0%}")
    print(f"Sample features:    {repr(fa['features'].iloc[0])[:200]}")
    print(f"Sample description: {repr(fa['description'].iloc[0])[:200]}")
    print(f"Median title length (chars): {int(fa['title'].fillna('').str.len().median())}")

    section("4. Attributes already in `details`")
    first = fa["details"].iloc[0]
    print(f"Raw type: {type(first).__name__}")
    print(f"Raw sample: {repr(first)[:300]}\n")
    keys = Counter()
    for d in fa["details"]:
        keys.update(parse_details(d).keys())
    for key, count in keys.most_common(15):
        print(f"  {key:<35} {count / len(fa):.0%}")

    departments = Counter(parse_details(d).get("Department", "(missing)") for d in fa["details"])
    print("\nTop `Department` values (who the product is for):")
    for value, count in departments.most_common(10):
        print(f"  {str(value):<35} {count:,}")

    section("Sample products")
    sample = fa.sample(10, random_state=2)
    for _, row in sample.iterrows():
        flag = "size-free" if row["size_free_guess"] else "sized"
        print(f"  ${row['price']:>7.2f} | {row['average_rating']} | {flag:<9} | {str(row['title'])[:70]}")


if __name__ == "__main__":
    main()
