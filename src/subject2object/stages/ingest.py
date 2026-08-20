"""Stage 1 — ingest.

Reads the response CSV into the store. Column detection is explicit and
reported, because a silently mis-picked text column would corrupt everything
downstream while still producing plausible-looking networks.
"""
from __future__ import annotations

import pandas as pd

from .base import Stage, StageResult


class IngestStage(Stage):
    name = "ingest"

    def is_complete(self) -> bool:
        return self.store.count("responses") > 0

    def _pick_text_column(self, df: pd.DataFrame) -> str:
        if self.config.text_column:
            if self.config.text_column not in df.columns:
                raise KeyError(
                    f"text_column {self.config.text_column!r} not in CSV; "
                    f"columns are {list(df.columns)}"
                )
            return self.config.text_column
        # NB: do not test `dtype == object`. pandas 3.x infers StringDtype for
        # text columns, so an object-only check finds nothing and every CSV
        # looks columnless. Select by "not numeric, not boolean" instead, which
        # holds on both pandas 2 and 3.
        obj_cols = [
            c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and not pd.api.types.is_datetime64_any_dtype(df[c])
        ]
        if not obj_cols:
            raise ValueError(f"no text-like column found; columns are {list(df.columns)}")
        # the column with the longest mean content is the free-text response
        return max(obj_cols, key=lambda c: df[c].astype(str).str.len().mean())

    def run(self) -> StageResult:
        df = pd.read_csv(self.config.input_csv)
        text_col = self._pick_text_column(df)

        if self.config.id_column:
            ids = df[self.config.id_column].astype(int).tolist()
        else:
            # The published run used the zero-based row index as response_id.
            ids = list(range(len(df)))

        # Missing cells must become the empty string so the blank-row filter
        # below catches them. pandas 3's astype(str) preserves NA as a float
        # rather than rendering it "nan", so fill before converting.
        texts = df[text_col].astype("string").fillna("").astype(str)
        rows, skipped = [], 0
        for rid, txt in zip(ids, texts):
            t = txt.strip()
            if not t or t.lower() in {"nan", "none"}:
                skipped += 1
                continue
            rows.append((int(rid), t))

        n = self.store.add_responses(rows)
        words = [len(t.split()) for _, t in rows]
        return StageResult(
            self.name, "ok",
            {
                "input": self.config.input_csv,
                "text_column": text_col,
                "id_column": self.config.id_column or "row index (0-based)",
                "rows_in_csv": len(df),
                "responses_stored": n,
                "skipped_empty": skipped,
                "words_mean": round(sum(words) / len(words), 1) if words else 0,
                "words_max": max(words) if words else 0,
            },
        )
