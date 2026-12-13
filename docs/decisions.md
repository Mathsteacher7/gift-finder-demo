# Decision log

One entry per real decision: what was decided, and why.

## 2026-12-12 to 2026-12-13: Catalogue and approach

- **Use an offline dataset, not a live Amazon API.** The Product Advertising API is deprecated and its replacement requires an affiliate account; scraping breaks Amazon's terms. An offline snapshot gives a real, reproducible catalogue.
- **Use the AMAZON-Products-2023 subset.** 117k real products with full metadata, small enough to work with locally.
- **Focus on fashion.** Largest category (36k products) and the author's professional domain. Toys had only 146 products.
- **Exclude products with no price.** Budget is a hard filter, so a product without a price can't be recommended. Removes 31% of fashion products.
- **Quality floor: rating 3.5 or higher with at least 10 ratings.** Leaves 15,766 products.
- **Size-free gifts by default.** Gift buyers rarely know the recipient's size, so sized items appear only when the buyer gives a size. The keyword estimate (28% size-free) is the baseline for LLM tagging to replace.
- **Ask which section they shop in, not their gender.** Department data covers 93% of products, and the question avoids collecting gender.
- **Rules where the data is good, LLM where it's missing.** Department is normalised by rule. Colour, material, style and themes (about 5% coverage) come from LLM tagging.
- **Embed title, features and description.** Coverage is 99 to 100% with real text.
- **Leave out health and personal-care products.** An LLM should not recommend them as gifts.
