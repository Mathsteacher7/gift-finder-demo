# Gift Finder

A conversational gift finder built on a real product catalogue, using hybrid vector and keyword search with retrieval-augmented generation (RAG).

## Approach
- The conversation becomes a structured brief: age band, interests, budget, occasion. No names or exact ages are stored or sent to the model.
- Hard constraints such as price and category are applied as SQL filters before retrieval.
- Hybrid search (pgvector plus Postgres full-text), then the model explains its picks using only retrieved product data.

## Status
Work in progress: exploring and filtering the catalogue.

## Data
Product metadata from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UCSD), via the [AMAZON-Products-2023](https://huggingface.co/datasets/Studeni/AMAZON-Products-2023) subset. Used for research and portfolio purposes only. The data is not included in this repository.

## Next steps
- Web search fallback when the catalogue has no good match.
