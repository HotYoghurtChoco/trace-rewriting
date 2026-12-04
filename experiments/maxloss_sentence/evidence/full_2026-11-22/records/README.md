# Full Word and Sentence rewrite records

The two methods share 5,231 training problems. Both decisions are stored in each row.
The formal run reused the 100 rows in `prior-test/parts/000.jsonl.gz`. Files
`full/parts/001.jsonl.gz` through `052.jsonl.gz` contain the remaining 5,131 rows.
The last file contains 31 rows. The index follows the original GSM8K training order.
Join on problem, solution and original_trace to compare with the shuffled training datasets.

The word record contains the final text, accepted edit count, stop reason and available
losses. Sentence rounds, where reached, include the chosen passage, proposals, checks
and accepted replacements. Only candidates reaching scoring have a loss.

`prior-test/run.json` describes the 100/100 pilot. Its `af.csv` lists the nine pilot
model/seed comparisons. The formal 5,231/1,209 results are in [the parent AF table](../af.csv).
Pilot score paths are relative to the original prior-test directory. PBS job numbers and
array indices are retained without scheduler hostnames. The rewrite text and recorded
search decisions are preserved. The manifest lists SHA-256 for each original source,
each published file, and the decompressed JSONL of each shard.

[Formal run](../run.json) · [Formal rewrite summary](../rewrite_summary.json).
