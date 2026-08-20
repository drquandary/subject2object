# Data

This directory is empty by design. Response data is not redistributed here.

## Your own reports

A CSV with one row per report and one free-text column:

```csv
response_id,response_text
0,"The painting filled me with awe."
1,"Bright golds against a dark background."
```

`response_id` is optional; without it the zero-based row index is used, which is
what the published study did. Point `input_csv` at the file and, if the text
column is ambiguous, set `text_column`.

## GloVe embeddings (stage 5 only)

Foil generation needs `glove.6B.300d.txt` from
<https://nlp.stanford.edu/projects/glove/>. It is not redistributed. Set
`foils.embeddings_path` once downloaded. Stages 1-4 and 6 run without it.

## Study data

The response corpus and rater judgments from the published study are deposited
separately; see the paper's data-availability statement.
