# Downloading and selecting data

## hf_read

Read a parallel corpus from the [Hugging Face Datasets](https://huggingface.co/datasets)
library.

Parameters:

* `path`: dataset path on Hugging Face (e.g. `Helsinki-NLP/nemotron-cc-translated`)
* `src_config` / `tgt_config`: source and target language configs (cross-config mode)
* `src_field` / `tgt_field`: field names for source and target text (single-config mode)
* `src_lang` / `tgt_lang`: language codes for the `translation` column (alternative to `src_field`/`tgt_field`)
* `src_output`: output file for source language
* `tgt_output`: output file for target language
* `config`: dataset config/name (optional)
* `id_field`: field name for alignment between configs in cross-config mode (required for cross-config)
* `newline_replacement`: character to replace embedded newlines with in plain-text output (default: space)
* `split`: which dataset split to use (default: `train`)
* `limit`: maximum number of pairs to write (default: all)
* `slice`: optional dictionary with `start`, `stop`, and `step` keys for selecting a slice of the input pairs before preprocessing and filtering
* `preprocessors`: an optional list of preprocessor configurations (same format as the `preprocess` step) to apply before filtering and writing
* `filters`: an optional list of filter configurations (same format as the `filter` step) to apply before writing — avoids a separate `filter` step after reading
* `filterfalse`: if `true` and `filters` is set, write only pairs that are *rejected* by the filters (default: `false`)
* `score_output`: optional JSON Lines file for writing the filter scores of the written pairs (requires `filters`)
* `streaming`: whether to stream the dataset (default: `true`)
* `trust_remote_code`: whether to trust remote code in dataset loading (default: `false`)
* `kwargs`: additional keyword arguments passed to `datasets.load_dataset`

Two modes are available:

**Single-config mode** (`config` + `src_field`/`tgt_field` or `src_lang`/`tgt_lang`):
Both source and target are read from the same dataset config. Use
`src_field` and `tgt_field` to specify the column names, or
`src_lang`/`tgt_lang` for datasets with a `translation` column.

**Cross-config mode** (`src_config` + `tgt_config` + `id_field`):
Source and target are in different dataset configs, aligned by a
common identifier. The `id_field` parameter specifies which field
holds the shared identifier. Both configs are read in sorted order
and merged by this ID in a memory-efficient streaming fashion.

The optional `slice` parameter selects a slice of the input pairs
before preprocessing and filtering. It is a dictionary with `start`,
`stop`, and `step` keys, following Python slice semantics (defaults:
start 0, stop all, step 1).

Requires the `huggingface` extra:
```
pip install opusfilter[huggingface]
```

For datasets with multi-line text (e.g. web-crawled data), use the
`.jsonl` file extension in `src_output` and `tgt_output` to produce
JSONL output, which preserves embedded newlines within each segment.

Example: loading a selection of language pairs from
`Helsinki-NLP/nemotron-cc-translated` using cross-config mode:

```yaml
steps:
  - type: hf_read
    parameters:
      dataset: Helsinki-NLP/nemotron-cc-translated
      src_config: eng
      tgt_config: !var lang
      id_field: warc_record_id
      src_field: text
      tgt_field: text
      src_output: !varstr "nemotron/{lang}.en.jsonl.gz"
      tgt_output: !varstr "nemotron/en.{lang}.jsonl.gz"
    variables:
      lang: [eus, gle, glg, isl, mkd, swe]
```

The dataset uses per-language configs named with
[ISO 639-3](https://en.wikipedia.org/wiki/ISO_639-3) three-letter codes
(e.g. `eus` for Basque, `isl` for Icelandic). Each config has a `text`
field and a `warc_record_id` field that aligns sentences across
languages. The `id_field: warc_record_id` parameter ensures correct
alignment even when language configs have different row counts.

Inline filtering can be added to avoid writing all pairs before
filtering — data flows from the HF dataset through the filter pipeline
and only accepted pairs are written to disk. An optional
`preprocessors` list (same format as the `preprocess` step) is applied
before the filters:

```yaml
steps:
  - type: hf_read
    parameters:
      dataset: Helsinki-NLP/nemotron-cc-translated
      src_config: eng
      tgt_config: !var lang
      id_field: warc_record_id
      src_field: text
      tgt_field: text
      src_output: !varstr "filtered.{lang}.jsonl.gz"
      tgt_output: !varstr "filtered.eng.jsonl.gz"
      limit: 50000
      filters:
        - LengthFilter:
            min_length: 3
            max_length: 250
            unit: word
        - LengthRatioFilter:
            threshold: 3
            unit: char
        - AlphabetRatioFilter:
            threshold: 0.5
        - LongWordFilter:
            threshold: 40
    variables:
      lang: [eus, gle, glg, isl, mkd, swe]
```

## opus_read

Read a corpus from the OPUS corpus collection {cite:p}`tiedemann-2012-parallel` using
the OpusTools {cite:p}`aulamo-etal-2020-opustools` interface.

Parameters:

* `corpus_name`: name of the corpus in OPUS
* `source_language`: language code for the source language
* `target_language`: language code for the target language
* `release`: version of the corpus in OPUS
* `preprocessing`: `moses` or `raw` for untokenized and `xml` for tokenized segments
* `synthetic`: if `true`, use the [synthetic corpus API](https://opus.nlpl.eu/synthetic-api) instead of the regular OPUS API (default: `false`)
* `src_output`: output file for source language
* `tgt_output`: output file for target language
* `suppress_prompts`: `false` (default) prompts user to confirm before download, `true` to download without prompting
* `doc_level`: request document-level data from OPUS
* `limit`: maximum number of pairs to write (default: all)
* `slice`: optional dictionary with `start`, `stop`, and `step` keys for selecting a slice of the input pairs before preprocessing and filtering
* `preprocessors`: an optional list of preprocessor configurations (same format as the `preprocess` step) to apply before filtering and writing
* `filters`: an optional list of filter configurations (same format as the `filter` step) to apply before writing — avoids a separate `filter` step after reading
* `filterfalse`: if `true` and `filters` is set, write only pairs that are *rejected* by the filters (default: `false`)
* `score_output`: optional JSON Lines file for writing the filter scores of the written pairs (requires `filters`)

The optional `slice` parameter selects a slice of the input pairs
before preprocessing and filtering. It is a dictionary with `start`,
`stop`, and `step` keys, following Python slice semantics (defaults:
start 0, stop all, step 1).

The `moses` preprocessing type (available with `OpusTools` version
1.6.2 and above) is recommended for those corpora for which it
exists. The output is equivalent to `raw`, but in some cases it can
significantly reduce the amount of data downloaded in the process.

With `synthetic: true`, `corpus_name` is a collection name in the
synthetic corpus API, `release` is a synthetic version (`latest`
resolves to the newest available version), and the language parameters
correspond to the API's `src` and `tgt` filters. Only `xml` and `raw`
preprocessing are supported in synthetic mode, which requires an
OpusTools version with synthetic API support.

JSONL output files (`.jsonl`, `.jsonl.gz` etc.) are recommmended for
the output with `doc_level: true` - with JSON encoding the original
newlines can be preserved. Please note that most of the filters are
not designed for document-level data.

Similarly to `hf_read`, inline filtering can be added to avoid writing
all pairs before filtering via the `filters` list. The optional
`preprocessors` list (same format as the `preprocess` step) is applied
before the filters.

## concatenate

Concatenate two or more text files.

Parameters:

* `inputs`: a list of input files
* `output`: output file

## download

Download a file from URL.

Parameters:

* `url`: URL for the file to download
* `output`: output file

## head

Take the first n lines from files.

Parameters:

* `inputs`: a list of input files
* `outputs`: a list of output files
* `n`: number of output lines

## tail

Take the last n lines from files.

Parameters:

* `inputs`: a list of input files
* `outputs`: a list of output files
* `n`: number of output lines

Note: The memory requirement of `tail` is proportional to n. Use
`slice` if you need all except the first n lines.

## slice

Take slice of lines from files.

Parameters:

* `inputs`: a list of input files
* `outputs`: a list of output files
* `start`: start index (optional; default 0)
* `stop`: stop index (optional; default `null`)
* `step`: step size (optional; default 1)

Either `start`, `stop`, or both of them should be given. If `stop` is
not given, reads until the end of the file.

## split

Split files to two parts giving the approximative proportions as
fractions.

Parameters:

* `inputs`: input file(s)
* `outputs`: output file(s) for selected lines
* `outputs_2`: output file(s) for the rest of the lines (optional)
* `divisor`: divisor for the modulo operation (e.g. 2 for splitting to equal sized parts)
* `threshold`: threshold for the output of the modulo operation (optional; default 1)
* `compare`: select files to use for hash operation (optional; default `all` or a list of indices)
* `hash`: select hash algorithm from xxhash (optional; default `xxh64`)
* `seed`: integer seed for the hash algorithm (optional; default 0)

Input files are processed line by line in parallel. If the condition
`hash(content) % divisor < threshold`, where the content is a
concatenation of the input lines and the hash function returns an
integer, holds, the lines are written to the `outputs`. If the
condition does not hold, and `outputs_2` are defined, the lines are
written there.

Compared to random splitting (see [subset](subset)) or using the
modulo operation on the line number, the benefit of the hash-based
approach is that the decision is fully deterministic and based only on
the *content* of the lines. Consequently, identical content always
goes to the the same output file(s). For example, if you split a
parallel corpus into test and training sets, and you can be sure that
your test data does not contain exactly same samples as the training
data even if the original data has duplicates.

The downside is that you need to be careful if you use several splits
for the same data. The divisors used in consecutive splits should not
themselves have common divisors, or the proportion of the data in the
output files may be unexpected. Distinct prime numbers are good
choices. Also setting a different `seed` value for the hash functions
prevents the issue.

The `compare` parameter can be used to select which input files are
used to generate the content for the hash function. For example, if
you have source and target language files, and you want that the split
depends only on the source or target sentence, set `compare` to `[0]`
or `[1]`, respectively.

## subset

Take a random subset from parallel corpus files.

Parameters:

* `inputs`: input files
* `outputs`: output files for storing the subset
* `size`: number of lines to select for the subset
* `seed`: seed for the random generator; set to ensure that two runs select the same lines (optional; default `null`)
* `shuffle_subset`: shuffle the order of the selected lines for each language except for the first; can be used to produce noisy examples for training a corpus filtering model (optional; default `false`)

## product

Create a Cartesian product of parallel segments and optionally sample from them.

Parameters:

* `inputs`: a list of input files lists
* `outputs`: a list of output files
* `skip_empty`: skip empty lines (optional, default `true`)
* `skip_duplicates`: skip duplicate lines per language (optional, default `true`)
* `k`: sample at most k random items per product (optional, default `null`)
* `seed`: seed for the random generator; set to ensure that two runs produce the same lines (optional; default `null`)

Can be used to combine parallel files of the same language that
contain alternative translations or other meaningful variation
(e.g. alternative subword segmenatations). For example, if you have
the same text translated to language A by N translators and to
language B by M translators, you can combine the N + M files into two
files having N x M lines for each original line.

## unzip

Unzip parallel segments joined in a single file into multiple files.

Parameters:

* `input`: input file
* `outputs`: a list of output files
* `separator`: a string separator in the input file
* `columns`: a list of column indices to extract; the number of indices must match the number of output files (optional)

Can be used to split e.g. Moses-style (` ||| `) or tab-separated parallel text files into parts.

If `columns` is specified, only those columns from the input file will be extracted and written to the corresponding output files. Columns not listed will be ignored. If not specified, all columns will be used in order.

## write

Write a specified string into a file.

Parameters:

* `output`: output file
* `data`: input data to write to the output (converted to a string if not already)

Useful mostly for testing.

---

Note on file formats: All functions transparently support **JSONL**
files (`.jsonl` extension, optionally followed by a compression suffix
like ``.jsonl.gz``, ``.jsonl.bz2``, or ``.jsonl.xz``) in addition to
plain text (`.txt`/`.gz`/`.bz2`).
In JSONL mode, each segment is stored as a single JSON-encoded line,
which correctly handles text with embedded newlines (common in
web-crawled data). Simply use the `.jsonl` extension in input/output
file names to enable this format.
