# Document chunking and evidence retrieval in Qdrant

This independent study asks how document chunk size and overlap affect document-level retrieval quality and the number of indexed vectors. It uses public BEIR data, a fixed sentence encoder, and exact search in an actual local Qdrant server. It is not a production benchmark or an evaluation of generated answers.

## Expanded study design

For each of SciFact and NFCorpus, select 1,000 documents uniformly without replacement using NumPy `default_rng(2026)`; sort the selected corpus positions to keep a stable mapping. Retain test queries with at least one positively judged document in that subset, and restrict their qrels to that subset. This changes the evaluation population: scores are **not full-corpus BEIR scores**.

Compare full documents with 64- and 128-word chunks, each with no overlap and with 25% overlap. Each chunk repeats the document title. Encode with `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, attention-mask mean pooling, L2 normalization, and a maximum of 256 tokenizer tokens. Words are whitespace-delimited and are not tokenizer tokens; long texts, including full documents, can be truncated.

Qdrant uses cosine distance and exact search after indexing, with `m=16`, `ef_construct=100`, indexing threshold 1 KB, and full-scan threshold 10 KB. These planner settings are not defaults. The full-document baseline retrieves 10 vectors. Chunk runs retrieve 500 vectors once, compare prefixes of 100 and 500, deduplicate by document using the best-ranked chunk, and keep up to 10 documents. Report mean query-level nDCG@10 (gain `2^grade - 1`) and recall@10; ideal DCG is computed at 10 even for fewer returned documents. The denominator for recall includes all positive qrels *in the sampled subset*. Query IDs, selected document IDs, ranked document IDs, per-query scores and returned-document counts are saved so derived analyses can be audited.

For comparisons with the full-document baseline, the graph uses paired query bootstrap percentile intervals: 10,000 resamples, seed 2026. They describe query-sampling uncertainty conditional on this dataset subset, model and setup; they are not uncertainty across corpora or document samples. Multiple comparisons are exploratory.

## Expanded results

The sample retained 52 of 300 SciFact test queries and 278 of 323 NFCorpus test queries. The table uses the 100-chunk prefix; figures are means across eligible queries.

| Method (words / overlap) | SciFact nDCG@10 | SciFact recall@10 | SciFact vectors | NFCorpus nDCG@10 | NFCorpus recall@10 | NFCorpus vectors |
|---|---:|---:|---:|---:|---:|---:|
| Full document | 0.869 | 0.923 | 1,000 | 0.255 | 0.183 | 1,000 |
| 64 / 0 | 0.848 | 0.962 | 3,672 | 0.271 | 0.201 | 3,900 |
| 64 / 16 | 0.850 | 0.981 | 4,319 | 0.276 | 0.205 | 4,662 |
| 128 / 0 | 0.882 | 0.962 | 2,097 | 0.268 | 0.196 | 2,162 |
| 128 / 32 | 0.868 | 0.942 | 2,300 | 0.269 | 0.197 | 2,454 |

![Paired nDCG differences and vector counts](results/expanded/figure.png)

All four SciFact nDCG difference intervals include zero. On NFCorpus, 64 / 16 has a mean difference of +0.0208 versus full documents, with paired 95% bootstrap interval [0.0054, 0.0379], at 4.66 times as many vectors. These are exploratory conditional comparisons, not evidence that overlap itself caused the difference. Every 100-chunk prefix contained at least ten unique documents, so extending the same ranking to 500 chunks could not change the top ten. That observation does not establish that depth 100 is sufficient for other data.

[Per-query results, rankings and provenance](results/expanded/summary.json) include archive and input embedding hashes, model revision, selected IDs, and software versions. The independently recomputed metrics and identities pass `verify_expanded.py`; this validates the reported scores from saved rankings, not the Qdrant search execution itself.

## Original pilot

The preserved [pilot results](results/summary.json) and [figure](results/figure.png) used the **first** 1,000 SciFact documents and 70 eligible queries. Full-document nDCG@10 was 0.788 (1,000 vectors), compared with 0.809 (3,616 vectors) for 64 words without overlap and 0.812 (4,256 vectors) with 16-word overlap. The original pilot also tested the two 128-word settings. These results have a different sample from the expanded study and should not be pooled.

![Original pilot accuracy versus vector count](results/pilot_tradeoff.png)

This plot is derived solely from the preserved pilot summary; regenerate it with `python plot_pilot.py`. The vertical axis is zoomed to reveal small differences and does not imply statistical significance.

## Limitations

Only one model, one random document subset per dataset, and two biomedical collections are tested. Judgments can be incomplete, the filtered queries and subset-restricted relevance set are easier and different from the original test population, and query scores may not be independent. No reranking, generation, semantic answer correctness, cross-model transfer, or statistical correction for multiple comparisons is measured. Exact vector search isolates retrieval quality but does not measure approximate-index recall, production latency, storage consumption, or throughput; vector count is only a storage/work proxy. Different candidate depths and duplicate chunks can affect the number of unique documents retrieved. CPU and library implementations can cause small numerical or tie-order differences.

The original pilot's latency values are one batch wall-clock measurement divided by the query count, including network and serialization, not latency percentiles. Shared-host noise applies. Public datasets and model weights have their own licenses and are not distributed in this repository.

## Reproduce

Python 3.12, CPU, and Qdrant `qdrant/qdrant:v1.21.0` were used. Dependencies are listed in `requirements.txt`; run tests with `python -m unittest -v`. Reproduction needs verified BEIR SciFact and NFCorpus archives in `data/`, precomputed full-document and query vectors, the pinned model revision in the local Hugging Face cache, and the Qdrant image already present locally. `download_data.py` downloads and SHA-256-checks the archives when network access is permitted. `prepare.py` creates the vectors; it may download the model if absent. For example, with all resources already cached:

```bash
export PYTHON=/path/to/python
export LOCK_FILE=/absolute/path/to/shared-compute.lock
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
"$PYTHON" -m unittest -v
"$PYTHON" download_data.py  # verifies existing archives; otherwise downloads
flock -w 7200 "$LOCK_FILE" "$PYTHON" prepare.py --dataset scifact --output data/scifact.npz --threads 3
flock -w 7200 "$LOCK_FILE" "$PYTHON" prepare.py --dataset nfcorpus --output data/nfcorpus.npz --threads 3
```

Set `LOCK_FILE` to an absolute, mutually agreed lock path shared by all substantial jobs on the host. Do not prepare again if the `.npz` files exist: the script refuses to overwrite them. Then:

```bash
export LOCK_FILE=/absolute/path/to/shared-compute.lock
PYTHON=/path/to/python ./run_expanded.sh reproduced-expanded
"$PYTHON" verify_expanded.py reproduced-expanded/summary.json
```

The runner acquires the lock for the entire server lifetime and study, selects at most three allowed CPUs, uses a uniquely named temporary container on a dynamically assigned loopback port, disables telemetry, refuses to pull an image, and stops only the container it started. It refuses to overwrite a nonempty output directory. `expanded.py` can also be run directly, but **never point it at a shared or production server**. `common.py` verifies archive checksums, and checks vector ordering, norms and model metadata; it does not independently verify every embedding's derivation. The verifier checks the saved rankings and recomputes metrics against the local archive, but cannot independently establish that Qdrant returned those rankings. It also checks the exact input `.npz` file hashes: freshly regenerated files might not match the published hashes even when numerically equivalent; verify a new run against its own summary.

## References

- [BEIR benchmark and datasets](https://github.com/beir-cellar/beir); [BEIR paper](https://arxiv.org/abs/2104.08663).
- [SciFact dataset](https://huggingface.co/datasets/BeIR/scifact), [NFCorpus dataset](https://huggingface.co/datasets/BeIR/nfcorpus).
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
