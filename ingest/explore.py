from datasets import load_dataset, concatenate_datasets

ds = load_dataset("Studeni/AMAZON-Products-2023")
print(ds)  # shows the splits and their row counts

parts = list(ds.values())
products = concatenate_datasets(parts) if len(parts) > 1 else parts[0]

# Drop the heavy columns for exploring
heavy = [c for c in ("embeddings", "image") if c in products.column_names]
df = products.remove_columns(heavy).to_pandas()

print(f"\nTotal products: {len(df):,}")
print("\nProducts per category:")
print(df["main_category"].value_counts())
print("\nShare of products with no price:", round(df["price"].isna().mean(), 2))
print("\nSample:")
print(df[["title", "main_category", "price", "average_rating"]].sample(8, random_state=1))