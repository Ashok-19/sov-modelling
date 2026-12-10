"""Loading the spreadsheet and tidying topic names."""

import json
import logging
import re
from pathlib import Path

import pandas as pd

from . import config

log = logging.getLogger(__name__)

# The names we look for. load() points config at the file's own spelling, so
# keep the originals here for the next file.
WANTED = {"id": config.ID_COL, "text": config.TEXT_COL, "topic": config.TOPIC_COL}


def clean_topic(name):
    if not isinstance(name, str) or not name.strip():
        return None
    name = re.sub(r"\s+", " ", name.strip())
    return config.TOPIC_ALIASES.get(name, name)


def topic_number(name):
    m = re.match(r"\s*(\d+)\.", name or "")
    return int(m.group(1)) if m else None


def _squash(name):
    """Column name with case, spaces and punctuation ignored: 'Post ID' == 'Post_ID'."""
    return re.sub(r"[\W_]+", "", str(name).lower())


def _find_column(df, *names):
    """The file's own name for the first of `names` it has, or None."""
    by_key = {_squash(c): c for c in df.columns}
    for name in names:
        if _squash(name) in by_key:
            return by_key[_squash(name)]
    return None


def standard_topic_names(df):
    """One name per topic number: its most common spelling in the file.

    Exports sometimes spell a topic several ways ('8. Mechanism_of_Action_R&D_
    Approvals', ...). They share the number, so they all get the usual name.
    """
    named = df.dropna(subset=["topic_num"])
    best = named.groupby("topic_num")["topic_clean"].agg(lambda s: s.value_counts().index[0])
    for num, name in best.items():
        variants = sorted(set(named.loc[named["topic_num"] == num, "topic_clean"]) - {name})
        if variants:
            log.info("Topic %d is also spelled %s; using '%s' for all", num, variants, name)
    df["topic_clean"] = [best.get(n, t) if n == n else t
                         for n, t in zip(df["topic_num"], df["topic_clean"])]


def load(path=config.DATA_FILE, sheet=config.SHEET, text_column=None):
    """Read the posts from an Excel file (.xlsx/.xls), a CSV or a JSON list of posts.

    Column names are matched ignoring case, spaces and underscores. The post
    text comes from `text_column` if given, otherwise TEXT_COL or, failing
    that, the first of TEXT_COL_FALLBACKS the file has.
    """
    path = str(path)
    if not Path(path).exists():
        raise SystemExit(f"Input file not found: {path}")
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    elif path.lower().endswith(".json"):
        # A list of posts, e.g. from prompt_results/make_sov_input.py. Read with
        # json + DataFrame (not pd.read_json) so long numeric ids stay as text.
        with open(path, encoding="utf-8") as f:
            df = pd.DataFrame(json.load(f))
    else:
        df = pd.read_excel(path, sheet_name=sheet)
    id_col = _find_column(df, WANTED["id"])
    topic_col = _find_column(df, WANTED["topic"])
    if text_column:
        text_col = _find_column(df, text_column)
    else:
        text_col = _find_column(df, WANTED["text"], *config.TEXT_COL_FALLBACKS)
    missing = [want for want, got in [(WANTED["id"], id_col), (WANTED["topic"], topic_col),
                                      (text_column or WANTED["text"], text_col)] if got is None]
    if missing:
        raise SystemExit(f"{path} has no column for {missing}. Columns in the file: "
                         f"{list(df.columns)}. Use --text-column to say which one holds the post text.")
    # From here on the rest of the code uses the file's own column names.
    config.ID_COL, config.TOPIC_COL, config.TEXT_COL = id_col, topic_col, text_col
    log.info("Using '%s' as the post text, '%s' as the post id and '%s' as the topic",
             text_col, id_col, topic_col)

    df["topic_clean"] = df[topic_col].map(clean_topic)
    df["topic_num"] = df["topic_clean"].map(topic_number)
    standard_topic_names(df)
    return df


def list_topics(df):
    """Topics found in the data, as {number: name}, skipping the noise bucket."""
    topics = {}
    for name in df["topic_clean"].dropna().unique():
        if any(w in name.lower() for w in config.SKIP_TOPIC_WORDS):
            continue
        num = topic_number(name)
        if num is None:
            continue
        topics[num] = name
    return dict(sorted(topics.items()))

