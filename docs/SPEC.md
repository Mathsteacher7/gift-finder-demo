# Gift Finder: Specification

## 1. Goal

A conversational fashion gift finder over a real product catalogue. The buyer describes who the gift is for, and the assistant returns five grounded recommendations, explaining why each one fits.

It is a portfolio demo that proves three things:

1. **A real retrieval system:** hybrid vector and keyword search, with query planning before the database is touched.
2. **Privacy by design:** the model works with tags and bands, never with personal details about the recipient.
3. **Measured quality:** an eval suite shows the system respects budgets, sizes and exclusions, and only describes products that exist.

Phase 1 is complete when a user can have a short conversation and get five good, grounded picks, and the eval suite passes.

## 2. User and core flow

**User:** someone buying a fashion gift for another person, who knows roughly what the recipient likes but often not their size.

**Flow:**

1. The buyer describes the recipient and occasion in their own words.
2. The assistant asks at most three short clarifying questions, only for missing essentials: budget, which section they shop in, and whether the buyer knows their size.
3. The assistant returns five picks as product cards (image, title, price, rating) with one line on why each fits.
4. The buyer can refine ("cheaper", "less formal", "no jewellery") and get a new set.

## 3. Data

**Source:** [Studeni/AMAZON-Products-2023](https://huggingface.co/datasets/Studeni/AMAZON-Products-2023), a subset of Amazon Reviews 2023 (McAuley Lab, UCSD). Research and portfolio use only. The data is never committed to the repository.

**Catalogue rules** (from exploration in `ingest/01` and `ingest/02`):

| Rule | Reason | Result |
|---|---|---|
| `main_category = AMAZON FASHION` | Largest category, and the domain the author knows best | 36,460 |
| Price present and above 0 | Budget is a hard filter, so unknown prices cannot be recommended | 27,219 |
| Rating 3.5 or higher, 10 or more ratings | Gift quality | **15,766** |
| `is_giftable_fashion = true` (LLM tag) | Removes miscategorised items, such as a DJ controller case filed under fashion | To be measured |

**What the data provides:**

| Field | Coverage | Use |
|---|---|---|
| title, features, description | 99 to 100% with real text | Embedding text and keyword search |
| price (USD) | 100% after filtering. Median $24.99, 90% under $89.45 | SQL budget filter |
| Department (in `details`) | 93%, with inconsistent casing | Normalised by rule to the `section` tag |
| Colour, material, brand, style | About 5% each | Provided by LLM tagging instead |
| categories | Mixed audience and type labels | Hints for tagging |

**Format notes:** `details` is a Python dict literal stored as a string and is parsed with `ast.literal_eval`. `features` is an array of strings. Prices are shown in USD as stored, not converted.

## 4. Ingest pipeline (Python, in `ingest/`)

Scripts are numbered so the process reads in order:

1. `01_explore_catalogue.py`: whole-dataset exploration (done).
2. `02_explore_fashion.py`: fashion subset exploration (done).
3. `03_build_catalogue.py`: apply the catalogue rules, parse `details`, normalise Department into `section`, and write `data/catalogue.parquet`.
4. `04_tag_products.py`: LLM tagging with structured output. Batched, cached per product ID so it can resume, with token cost logged.
5. `05_embed_and_load.py`: build the embedding text, embed it, and load products, tags, embeddings and a full-text index into Postgres.

**Section normalisation (rule-based):**

| Raw values | `section` |
|---|---|
| Womens, womens, Women | `womens` |
| Mens, mens, Men | `mens` |
| Unisex Adult, unisex-adult, Unisex-adult | `unisex_adult` |
| Girls | `girls` |
| Boys | `boys` |
| Baby | `baby` |
| missing | filled by LLM tagging |

**LLM tags per product (fixed vocabularies, no free text):**

- `is_giftable_fashion`: boolean
- `product_type`: for example necklace, earrings, watch, bag, scarf, hat, t-shirt, sweater, shoes
- `size_required`: boolean. Jewellery, bags, watches, scarves and most hats are false
- `style`: up to 3 from a fixed list, for example classic, minimalist, sporty, bohemian, streetwear, formal, playful
- `colour_family`, `material`
- `themes`: up to 3 interest tags from a fixed list, for example music, film and TV, sport, travel, animals, gaming, outdoors
- `occasion_fit`: from a fixed list, for example birthday, holiday, anniversary, thank-you, secret santa
- `section`: only when the rule-based value is missing

The keyword-based size-free estimate from exploration (28%) is kept as a baseline, to show how much the LLM tagging changes it.

## 5. Database (Neon Postgres with pgvector)

One `products` table:

- `id` (parent_asin), `title`, `price_usd`, `rating`, `rating_count`, `image_url`
- `section`, `product_type`, `size_required`, `style[]`, `colour_family`, `material`, `themes[]`, `occasion_fit[]`
- `embedding vector(...)`, plus `search_tsv tsvector` with a GIN index for full-text search
- An index on `(section, size_required, price_usd)` for the hard filters

## 6. Runtime pipeline (Next.js App Router, Vercel AI SDK, TypeScript strict)

1. **Brief extraction.** The conversation becomes a typed brief, validated with zod:
   `budget_min`, `budget_max`, `section`, `age_band`, `interests[]`, `style[]`, `occasion`, `size_known`, `size`, `exclusions[]`.
2. **Query planning.**
   - Hard constraints become SQL `WHERE` clauses: price range, section, `size_required = false` unless a size is known, and exclusions.
   - Soft preferences become a rewritten search query built from interests, style and occasion.
3. **Hybrid retrieval.** Top 50 by vector similarity and top 50 by full-text rank, merged with reciprocal rank fusion into the top 20.
4. **Selection.** The model picks 5 of the 20 for fit and variety, for example not five necklaces.
5. **Grounded answer.** Each pick cites its product ID. Every claim must come from that product's stored fields. Nothing is invented.

## 7. Privacy rules (non-negotiable)

- No names are asked for, stored or sent to the model. "My sister Anna" becomes "sibling".
- An exact age becomes a band (18–24, 25–34, 35–44, 45–54, 55+, or child bands) before anything else uses it.
- The recipient's gender is never asked. The question is which section they shop in.
- Free text about the recipient is converted into brief tags before retrieval. Only the brief and the search query reach the database.
- Conversations are not stored beyond the session.

## 8. Out of scope, deliberately

- Health, personal-care and supplement products: an LLM should not recommend these as gifts.
- Buying, baskets or checkout.
- Live prices or stock. The catalogue is a snapshot.
- Web search fallback: phase 2.

## 9. Evals (`evals/`)

A golden set of about 30 briefs, each with expected properties. Run with one command, results written to a report.

| Check | Target |
|---|---|
| Every pick within budget | 100% |
| No sized items when size is unknown | 100% |
| Section matches the brief | 100% |
| Exclusions respected | 100% |
| Every cited product ID exists, and stated facts match stored fields | 100% |
| Retrieval recall@20 on a labelled subset | Baseline recorded, then improved |
| Variety: no more than 2 picks of the same `product_type` | 90% or higher |

## 10. Stack

- **App:** Next.js (App Router), TypeScript strict, Vercel AI SDK, zod, deployed on Vercel.
- **Database:** Neon Postgres with pgvector and full-text search.
- **Ingest:** Python 3 with pandas and datasets, in a project virtual environment.
- **Models:** a small, cheap model for bulk tagging; a stronger model for the conversation; an embedding model chosen during planning. Choices and costs are recorded in the decision log.

## 11. Phases

**Phase 1 (core):** steps 3–5 of the ingest pipeline, the database, the runtime pipeline, a minimal chat UI with product cards, and the eval suite.

**Phase 2 (next steps):**
- Web search fallback when the catalogue has no good match, clearly labelled.
- Review-text signals, for example "bought as a gift for my dad".
- UI polish and deployment hardening.

## 12. Working agreements for Claude Code

- Start in plan mode: turn this spec into an implementation plan before writing code.
- Record every real decision in `docs/decisions.md`: one line for what was decided, one for why.
- Project agents in `.claude/agents/`: `privacy-reviewer` (checks the rules in section 7), `eval-runner` (runs evals and reports regressions), and a `test-runner`.
- Small commits, conventional commit messages, pushed regularly.
