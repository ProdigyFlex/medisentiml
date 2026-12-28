import csv
import io
import itertools
import json
import math
import os
import re
import threading
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from werkzeug.exceptions import RequestEntityTooLarge


ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
TEST_SIZE = 0.30
RANDOM_STATE = 42
STUDY_START_DATE = "2021-01-01"
STUDY_END_DATE = "2026-08-31"
MIN_STUDY_TOKENS = 3
TARGET_SAMPLE_MIN = 1500
TARGET_SAMPLE_MAX = 2500

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

TRAINED_MODELS = {}
LAST_REPORT = None
MODEL_LOCK = threading.Lock()

EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?=(?:[+()\s.-]*\d){10,})\+?\d[\d\s().-]*\d(?!\w)"
)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_PATTERN = re.compile(r"</?[A-Za-z][^>]*>")
TOKEN_PATTERN = re.compile(r"(?u)\b[^\W\d_]+(?:['’][^\W\d_]+)*\b")
RAW_TEXT_COLUMN_ALIASES = {
    "review",
    "review_text",
    "raw_text",
    "text",
    "feedback",
    "patient_feedback",
    "comment",
    "complaint",
    "suggestion",
    "message",
    "body",
}
SOURCE_TYPES = {
    "other": "Unspecified / other",
    "public_online_reviews": "Public online reviews",
    "servicom_feedback": "SERVICOM feedback",
}

COLUMN_ALIASES = {
    "review": {"review", "review_text", "raw_text", "text"},
    "sentiment": {"sentiment", "sentiment_label", "polarity", "label"},
    "aspect": {"aspect", "aspect_label", "service_aspect", "category"},
}
OPTIONAL_COLUMN_ALIASES = {
    "language": {"language", "language_label", "review_language", "language_mix"},
    "eligibility_status": {"eligibility_status", "screening_status"},
    "date": {"date", "timestamp", "created_at", "review_date"},
    "rating": {"rating", "star_rating", "stars"},
}
LANGUAGE_LABELS = {
    "english": "English",
    "en": "English",
    "hausa": "Hausa",
    "ha": "Hausa",
    "pidgin": "Nigerian Pidgin",
    "nigerian pidgin": "Nigerian Pidgin",
    "pidgin english": "Nigerian Pidgin",
    "mixed": "Mixed (code-switched)",
    "mixed language": "Mixed (code-switched)",
    "mixed (code-switched)": "Mixed (code-switched)",
    "code switched": "Mixed (code-switched)",
    "code-switched": "Mixed (code-switched)",
    "other": "Other / unclear",
    "unclear": "Other / unclear",
    "other / unclear": "Other / unclear",
}
SENTIMENT_LABELS = {
    "positive": "Positive",
    "pos": "Positive",
    "negative": "Negative",
    "neg": "Negative",
    "neutral": "Neutral",
    "neu": "Neutral",
}
MODEL_NAMES = {
    "naive_bayes": "Multinomial Naive Bayes",
    "svm": "Linear Support Vector Machine",
    "random_forest": "Random Forest",
}
MANAGEMENT_GUIDANCE = {
    "provider attitude": "Review patient comments about provider attitude with the patient-experience team and validate the pattern against service evidence.",
    "medical care": "Refer the service-quality theme to the appropriate clinical governance lead; this analysis does not make clinical recommendations.",
    "waiting time": "Map the patient journey and queue points by service period; validate possible bottlenecks with operations data.",
    "records & admin": "Review registration, records retrieval, and handoffs with the responsible unit; verify the issue against service logs.",
    "cleanliness": "Review cleaning schedules and location-specific reports with facilities teams; verify findings on site.",
    "facilities": "Validate reported access or equipment issues with facilities and maintenance records before prioritizing work.",
    "resources": "Validate resource concerns with procurement and unit leads, then document the operational impact.",
    "communication": "Review patient comments about provider communication with the responsible service team and agree a measurable follow-up.",
}


def redact_pii(text):
    text, email_count = EMAIL_PATTERN.subn("[REDACTED]", text)
    text, phone_count = PHONE_PATTERN.subn("[REDACTED]", text)
    return text, email_count + phone_count


def preprocess_text(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"\[REDACTED\]", " ", text, flags=re.IGNORECASE)
    text = URL_PATTERN.sub(" ", text)
    text = HTML_PATTERN.sub(" ", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text.casefold()).strip()


def make_pipeline(estimator):
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                preprocessor=preprocess_text,
                                lowercase=False,
                                token_pattern=TOKEN_PATTERN.pattern,
                                ngram_range=(1, 2),
                                min_df=1,
                                max_features=20000,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "character",
                            TfidfVectorizer(
                                preprocessor=preprocess_text,
                                lowercase=False,
                                analyzer="char",
                                ngram_range=(3, 5),
                                min_df=1,
                                max_features=40000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            ("classifier", estimator),
        ]
    )


def make_estimators():
    return {
        "naive_bayes": MultinomialNB(alpha=0.5),
        "svm": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }


def normalize_column_name(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def normalize_columns(frame):
    normalized = {}
    for column in frame.columns:
        normalized.setdefault(normalize_column_name(column), []).append(column)

    rename = {}
    for target, aliases in COLUMN_ALIASES.items():
        matches = [column for alias in aliases for column in normalized.get(alias, [])]
        if len(matches) > 1:
            raise ValueError(
                "CSV contains more than one column for "
                f"'{target}': {', '.join(str(item) for item in matches)}."
            )
        if matches:
            rename[matches[0]] = target
        else:
            raise ValueError(
                "CSV is missing a required column: "
                f"'{target}'. Required columns are review, sentiment, and aspect."
            )
    for target, aliases in OPTIONAL_COLUMN_ALIASES.items():
        matches = [column for alias in aliases for column in normalized.get(alias, [])]
        if len(matches) > 1:
            raise ValueError(
                "CSV contains more than one column for "
                f"'{target}': {', '.join(str(item) for item in matches)}."
            )
        if matches:
            rename[matches[0]] = target
    return frame.rename(columns=rename)


def normalize_language_label(value):
    normalized = re.sub(r"\s+", " ", str(value).strip().casefold())
    return LANGUAGE_LABELS.get(normalized)


def parse_study_date(value):
    parsed = pd.to_datetime(str(value).strip(), errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def normalize_service_aspect(value):
    aspect = re.sub(r"\s+", " ", str(value).strip())
    if aspect.casefold() in {
        "provider attitude",
        "staff & nurses",
        "staff and nurses",
    }:
        return "Provider attitude"
    return aspect


def read_reviews(raw_bytes):
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(
            "Could not read this file as UTF-8. Save the CSV with UTF-8 encoding and retry."
        ) from error

    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError("The CSV is empty. Include a header row and labeled reviews.") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"Could not parse the CSV: {error}") from error

    if frame.empty:
        raise ValueError("The CSV has no data rows.")
    if len(frame) > 50000:
        raise ValueError("This local prototype supports up to 50,000 CSV rows per run.")

    frame = normalize_columns(frame)
    columns = ["review", "sentiment", "aspect"]
    columns.extend(
        column
        for column in ("language", "eligibility_status", "date", "rating")
        if column in frame.columns
    )
    frame = frame[columns].copy()
    for column in frame.columns:
        frame[column] = frame[column].astype(str).str.strip()
    frame["aspect"] = frame["aspect"].map(normalize_service_aspect)

    input_rows = len(frame)
    screened_out_rows = 0
    if "eligibility_status" in frame.columns:
        statuses = frame["eligibility_status"].str.casefold()
        invalid_statuses = sorted(set(statuses) - {"eligible", "exclude"})
        if invalid_statuses:
            raise ValueError(
                "Review every eligibility_status before training and enter only "
                "'Eligible' or 'Exclude'. Pending or unrecognized values: "
                f"{', '.join(invalid_statuses)}."
            )
        excluded = statuses == "exclude"
        screened_out_rows = int(excluded.sum())
        frame = frame.loc[~excluded].copy()
        if not frame.empty and "date" not in frame.columns:
            raise ValueError(
                "The study requires dates for eligibility screening. Include a "
                "date column and mark each eligible review within the study period."
            )
        if not frame.empty:
            normalized_dates = frame["date"].map(parse_study_date)
            invalid_dates = normalized_dates.isna()
            out_of_scope = normalized_dates.notna() & (
                (normalized_dates < STUDY_START_DATE)
                | (normalized_dates > STUDY_END_DATE)
            )
            if invalid_dates.any() or out_of_scope.any():
                raise ValueError(
                    "Rows marked Eligible must have a valid date from "
                    f"{STUDY_START_DATE} through {STUDY_END_DATE}. Correct the "
                    "date or mark out-of-scope rows Exclude."
                )
            frame["date"] = normalized_dates
            short_eligible_reviews = frame["review"].map(
                lambda review: len(TOKEN_PATTERN.findall(review))
                < MIN_STUDY_TOKENS
            )
            if short_eligible_reviews.any():
                raise ValueError(
                    "Rows marked Eligible must contain at least three words. "
                    "Correct the review or mark short records Exclude."
                )

    if "rating" in frame.columns:
        rating_values = frame["rating"].str.strip()
        rating_sentiments = {
            "1": "Negative",
            "2": "Negative",
            "3": "Neutral",
            "4": "Positive",
            "5": "Positive",
            "1.0": "Negative",
            "2.0": "Negative",
            "3.0": "Neutral",
            "4.0": "Positive",
            "5.0": "Positive",
        }
        invalid_ratings = sorted(
            set(rating_values[(rating_values != "") & ~rating_values.isin(rating_sentiments)])
        )
        if invalid_ratings:
            raise ValueError(
                "Star ratings must be whole-number values from 1 to 5. "
                f"Invalid values: {', '.join(invalid_ratings)}."
            )
        frame["rating"] = rating_values.map(rating_sentiments).fillna("")

    frame = frame[
        (frame["review"] != "") & (frame["sentiment"] != "") & (frame["aspect"] != "")
    ].copy()
    dropped_rows = input_rows - screened_out_rows - len(frame)
    if frame.empty:
        raise ValueError(
            "This file has no trainable rows. If it is a prepared annotation draft, "
            "fill in a human-reviewed sentiment (Positive, Negative, or Neutral) "
            "and service aspect for each review before training."
        )

    if "language" in frame.columns:
        language_values = frame["language"].str.casefold()
        normalized_languages = frame["language"].map(
            lambda value: normalize_language_label(value) if value else ""
        )
        invalid_languages = sorted(
            set(language_values[normalized_languages.isna()].tolist())
        )
        if invalid_languages:
            raise ValueError(
                "Language values must be English, Hausa, Nigerian Pidgin, "
                "Mixed (code-switched), or Other / unclear. Invalid values: "
                f"{', '.join(invalid_languages)}."
            )
        frame["language"] = normalized_languages

    raw_sentiments = frame["sentiment"].str.casefold()
    frame["sentiment"] = raw_sentiments.map(SENTIMENT_LABELS)
    if frame["sentiment"].isna().any():
        invalid = sorted(set(raw_sentiments[frame["sentiment"].isna()].tolist()))
        raise ValueError(
            "Sentiment values must be Positive, Negative, or Neutral "
            f"(also accepted: pos, neg, neu). Invalid values: {', '.join(invalid)}."
        )
    expected_sentiments = {"Positive", "Negative", "Neutral"}
    missing_sentiments = sorted(expected_sentiments - set(frame["sentiment"]))
    if missing_sentiments:
        raise ValueError(
            "The research task requires all three sentiment labels: Positive, "
            f"Negative, and Neutral. Missing: {', '.join(missing_sentiments)}."
        )

    # Normalize case variants while preserving the first label used in the CSV.
    aspect_keys = frame["aspect"].str.casefold()
    aspect_names = frame.assign(_aspect_key=aspect_keys).groupby("_aspect_key", sort=False)["aspect"].first()
    frame["aspect"] = aspect_keys.map(aspect_names)
    redaction_count = 0
    redacted_reviews = []
    for review in frame["review"]:
        redacted, count = redact_pii(review)
        redacted_reviews.append(redacted)
        redaction_count += count
    frame["review"] = redacted_reviews
    frame = frame[frame["review"].str.strip() != ""].copy()
    if frame.empty:
        raise ValueError("No review text remains after validation.")

    return frame.reset_index(drop=True), {
        "input_rows": input_rows,
        "used_rows": len(frame),
        "dropped_rows": dropped_rows,
        "screened_out_rows": screened_out_rows,
        "pii_redactions": redaction_count,
        "language_annotation_rows": (
            int((frame["language"] != "").sum()) if "language" in frame.columns else 0
        ),
        "language_counts": (
            label_counts(frame.loc[frame["language"] != "", "language"])
            if "language" in frame.columns
            else {}
        ),
    }


def read_patient_feedback(raw_bytes):
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("The patient feedback file must use UTF-8 encoding.") from error
    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError("The patient feedback CSV is empty.") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"Could not parse the patient feedback CSV: {error}") from error

    if frame.empty:
        raise ValueError("The patient feedback CSV has no data rows.")
    if len(frame) > 50000:
        raise ValueError("The patient feedback CSV supports up to 50,000 rows.")

    frame = normalize_columns(frame)
    department_column = find_optional_column(
        frame, {"department", "unit", "service_unit", "ward"}
    )
    language_column = "language" if "language" in frame.columns else None
    redaction_count = 0
    dropped_rows = 0
    records = []
    for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
        review = str(row["review"]).strip()
        sentiment_value = str(row["sentiment"]).strip().casefold()
        aspect = normalize_service_aspect(row["aspect"])
        sentiment = SENTIMENT_LABELS.get(sentiment_value)
        if not review or not sentiment_value or not aspect:
            dropped_rows += 1
            continue
        if sentiment is None:
            raise ValueError(
                "The patient feedback CSV has an unsupported sentiment "
                f"'{sentiment_value}'. Use Positive, Negative, or Neutral."
            )
        review, redactions = redact_pii(review)
        redaction_count += redactions
        department = (
            str(row[department_column]).strip() if department_column else ""
        ) or "Unspecified"
        department, department_redactions = redact_pii(department)
        redaction_count += department_redactions
        language_value = str(row[language_column]).strip() if language_column else ""
        language = normalize_language_label(language_value) if language_value else "Not tagged"
        if language_value and language is None:
            raise ValueError(
                f"The patient feedback CSV row {row_number} has an unsupported "
                "language tag. Use English, Hausa, Nigerian Pidgin, "
                "Mixed (code-switched), or Other / unclear."
            )
        records.append(
            {
                "sentiment": sentiment,
                "aspect": aspect,
                "department": department,
                "language": language,
            }
        )

    if not records:
        raise ValueError(
            "The patient feedback CSV has no rows with review, sentiment, and aspect."
        )
    return records, {
        "input_rows": len(frame),
        "used_rows": len(records),
        "dropped_rows": dropped_rows,
        "pii_redactions": redaction_count,
        "language_counts": dict(
            sorted(Counter(record["language"] for record in records).items())
        ),
    }


def summarize_patient_feedback(records, data_quality):
    sentiment_counts = Counter(record["sentiment"] for record in records)
    total = len(records)

    def rate(count):
        return round(count / total * 100, 1) if total else 0

    by_aspect = defaultdict(Counter)
    by_department = defaultdict(Counter)
    by_language_aspect = defaultdict(Counter)
    for record in records:
        by_aspect[record["aspect"]][record["sentiment"]] += 1
        by_department[record["department"]][record["sentiment"]] += 1
        by_language_aspect[(record["language"], record["aspect"])][
            record["sentiment"]
        ] += 1

    aspects = []
    for aspect, counts in by_aspect.items():
        aspect_total = sum(counts.values())
        negative_count = counts["Negative"]
        guidance = MANAGEMENT_GUIDANCE.get(
            aspect.casefold(),
            "Review the underlying feedback with the responsible team, validate it against service evidence, and agree a measurable next step.",
        )
        aspects.append(
            {
                "name": aspect,
                "total_reviews": aspect_total,
                "positive_count": counts["Positive"],
                "neutral_count": counts["Neutral"],
                "negative_count": negative_count,
                "negative_rate": round(negative_count / aspect_total * 100, 1),
                "management_prompt": guidance,
                "small_sample": aspect_total < 5,
            }
        )
    aspects.sort(
        key=lambda item: (
            -item["negative_count"],
            -item["negative_rate"],
            item["name"].casefold(),
        )
    )

    departments = []
    for department, counts in by_department.items():
        department_total = sum(counts.values())
        departments.append(
            {
                "name": department,
                "total_reviews": department_total,
                "negative_count": counts["Negative"],
                "negative_rate": round(
                    counts["Negative"] / department_total * 100, 1
                ),
                "small_sample": department_total < 5,
            }
        )
    departments.sort(
        key=lambda item: (
            -item["negative_count"],
            -item["negative_rate"],
            item["name"].casefold(),
        )
    )

    language_aspects = []
    for (language, aspect), counts in by_language_aspect.items():
        group_total = sum(counts.values())
        negative_count = counts["Negative"]
        language_aspects.append(
            {
                "language": language,
                "aspect": aspect,
                "total_reviews": group_total,
                "negative_count": negative_count,
                "negative_rate": round(negative_count / group_total * 100, 1),
                "small_sample": group_total < 5,
            }
        )
    language_aspects.sort(
        key=lambda item: (
            -item["negative_count"],
            -item["negative_rate"],
            item["language"].casefold(),
            item["aspect"].casefold(),
        )
    )

    negative_count = sentiment_counts["Negative"]
    return {
        "total_reviews": total,
        "positive_count": sentiment_counts["Positive"],
        "positive_rate": rate(sentiment_counts["Positive"]),
        "neutral_count": sentiment_counts["Neutral"],
        "negative_count": negative_count,
        "negative_rate": rate(negative_count),
        "aspects": aspects,
        "departments": departments,
        "language_aspects": language_aspects,
        "data_quality": data_quality,
    }


def parse_text_entries(text):
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [part for part in re.split(r"\n\s*\n+", text.strip()) if part.strip()]
    if len(paragraphs) > 1:
        return [
            " ".join(line.strip() for line in paragraph.splitlines() if line.strip())
            for paragraph in paragraphs
        ]
    return [line.strip() for line in text.splitlines() if line.strip()]


def find_column(frame, requested, aliases, field_name):
    normalized = {
        normalize_column_name(column): column
        for column in frame.columns
    }
    if requested:
        column = normalized.get(normalize_column_name(requested))
        if column is None:
            raise ValueError(
                f"CSV column '{requested}' was not found. Available columns: "
                f"{', '.join(str(item) for item in frame.columns)}."
            )
        return column

    matches = [
        normalized[alias]
        for alias in aliases
        if alias in normalized
    ]
    if len(matches) > 1:
        raise ValueError(
            f"Multiple possible {field_name} columns were found: "
            f"{', '.join(str(item) for item in matches)}. Specify the column to use."
        )
    if not matches:
        raise ValueError(
            f"Could not identify the {field_name} column. Use a header like "
            f"{', '.join(sorted(aliases))}, or specify the exact column name."
        )
    return matches[0]


def find_optional_column(frame, aliases):
    normalized = {
        normalize_column_name(column): column
        for column in frame.columns
    }
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def read_raw_csv(raw_bytes, requested_text_column):
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(
            "Could not read this file as UTF-8. Save the CSV with UTF-8 encoding and retry."
        ) from error
    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError("The CSV is empty.") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"Could not parse the CSV: {error}") from error

    if frame.empty:
        raise ValueError("The CSV has no data rows.")
    if len(frame) > 50000:
        raise ValueError("This local prototype supports up to 50,000 raw rows per preparation run.")

    text_column = find_column(
        frame,
        requested_text_column,
        RAW_TEXT_COLUMN_ALIASES,
        "review text",
    )
    source_column = find_optional_column(frame, {"source", "platform", "channel"})
    date_column = find_optional_column(frame, {"date", "timestamp", "created_at", "review_date"})
    rating_column = find_optional_column(frame, {"rating", "star_rating", "stars"})
    department_column = find_optional_column(
        frame, {"department", "unit", "service_unit", "ward"}
    )
    language_column = find_optional_column(frame, {"language", "language_label"})
    entries = []
    for _, row in frame.iterrows():
        entries.append(
            {
                "review": row[text_column],
                "source": row[source_column] if source_column else "",
                "date": row[date_column] if date_column else "",
                "rating": row[rating_column] if rating_column else "",
                "department": row[department_column] if department_column else "",
                "language": row[language_column] if language_column else "",
            }
        )
    return entries


def prepare_entries(entries, source_default):
    prepared = []
    seen_reviews = set()
    empty_dropped = 0
    duplicate_count = 0
    short_count = 0
    redaction_count = 0
    missing_date_count = 0
    invalid_date_count = 0
    outside_date_scope_count = 0

    for entry in entries:
        review = unicodedata.normalize("NFC", str(entry.get("review", "")))
        review = URL_PATTERN.sub(" ", review)
        review = HTML_PATTERN.sub(" ", review)
        review = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", review)
        review = re.sub(r"\s+", " ", review).strip()
        review, redactions = redact_pii(review)
        redaction_count += redactions
        review = re.sub(r"\s+", " ", review).strip()
        if not review:
            empty_dropped += 1
            continue

        flags = []
        if redactions:
            flags.append("pii_redacted")
        if len(TOKEN_PATTERN.findall(review)) < MIN_STUDY_TOKENS:
            flags.append("short_review_check")
            short_count += 1

        duplicate_key = unicodedata.normalize("NFC", review).casefold()
        if duplicate_key in seen_reviews:
            flags.append("possible_duplicate")
            duplicate_count += 1
        else:
            seen_reviews.add(duplicate_key)

        source, source_redactions = redact_pii(str(entry.get("source", "")).strip())
        raw_date, date_redactions = redact_pii(str(entry.get("date", "")).strip())
        rating, rating_redactions = redact_pii(str(entry.get("rating", "")).strip())
        redaction_count += source_redactions + date_redactions + rating_redactions
        screening_flags = ["verify_aspect_relevance", "verify_subjective_polarity"]
        if len(TOKEN_PATTERN.findall(review)) < 3:
            screening_flags.append("fewer_than_3_tokens")
        date = ""
        if not raw_date:
            missing_date_count += 1
            screening_flags.append("date_missing")
        else:
            normalized_date = parse_study_date(raw_date)
            if normalized_date is None:
                invalid_date_count += 1
                date = raw_date
                screening_flags.append("date_needs_review")
            else:
                date = normalized_date
                if not (
                    STUDY_START_DATE
                    <= date
                    <= STUDY_END_DATE
                ):
                    outside_date_scope_count += 1
                    screening_flags.append("outside_study_period")
        prepared.append(
            {
                "record_id": f"R{len(prepared) + 1:06d}",
                "review": review,
                "language": "",
                "annotation_notes": "",
                "sentiment": "",
                "aspect": "",
                "source": source or source_default,
                "date": date,
                "rating": rating,
                "token_count": len(TOKEN_PATTERN.findall(review)),
                "eligibility_status": "Pending human screening",
                "eligibility_flags": ";".join(screening_flags),
                "preprocessing_flags": ";".join(flags),
            }
        )

    if not prepared:
        raise ValueError("No non-empty review text was found in the input.")
    return prepared, {
        "input_records": len(entries),
        "prepared_records": len(prepared),
        "empty_records_dropped": empty_dropped,
        "possible_duplicate_records": duplicate_count,
        "short_reviews_to_check": short_count,
        "reviews_requiring_human_screening": len(prepared),
        "missing_dates": missing_date_count,
        "invalid_dates": invalid_date_count,
        "outside_study_period": outside_date_scope_count,
        "pii_redactions": redaction_count,
        "labels_left_blank_for_researcher": True,
    }


def make_annotation_csv(records):
    output = io.StringIO(newline="")
    columns = [
        "review",
        "sentiment",
        "aspect",
        "record_id",
        "language",
        "annotation_notes",
        "source",
        "date",
        "rating",
        "token_count",
        "eligibility_status",
        "eligibility_flags",
        "preprocessing_flags",
    ]
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return "\ufeff" + output.getvalue()


def label_counts(series):
    return {str(label): int(count) for label, count in series.value_counts().sort_index().items()}


def holm_adjust(p_values):
    ordered = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [1.0] * len(p_values)
    running_max = 0.0
    for rank, index in enumerate(ordered):
        adjusted_value = min(1.0, (len(p_values) - rank) * p_values[index])
        running_max = max(running_max, adjusted_value)
        adjusted[index] = running_max
    return adjusted


def exact_binomial_two_sided(successes, trials):
    if trials == 0:
        return 1.0
    lower_tail = min(successes, trials - successes)
    tail_numerator = sum(math.comb(trials, count) for count in range(lower_tail + 1))
    return min(1.0, 2 * tail_numerator / (1 << trials))


def train_task(frame, target):
    labels = sorted(frame[target].unique().tolist())
    counts = frame[target].value_counts()
    if len(labels) < 2:
        raise ValueError(f"The {target} task needs at least two different labels.")

    test_rows = math.ceil(len(frame) * TEST_SIZE)
    train_rows = len(frame) - test_rows
    if int(counts.min()) < 2 or test_rows < len(labels) or train_rows < len(labels):
        counts_text = ", ".join(
            f"{label}: {count}" for label, count in sorted(counts.items())
        )
        raise ValueError(
            f"Not enough examples for a stratified 70/30 {target} evaluation. "
            f"Each label needs at least 2 rows and each split must fit all labels. "
            f"Current counts: {counts_text}. Add more labeled reviews or merge "
            "sparse categories before training."
        )

    x_train, x_test, y_train, y_test = train_test_split(
        frame["review"],
        frame[target],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=frame[target],
    )

    model_results = {}
    full_models = {}
    test_predictions = {}
    rating_proxy = None
    if target == "sentiment" and "rating" in frame.columns:
        test_ratings = frame.loc[x_test.index, "rating"]
        rated = test_ratings != ""
        if rated.any():
            rating_actual = y_test.loc[test_ratings.index[rated]].tolist()
            rating_predictions = test_ratings.loc[rated].tolist()
            proxy_precision, proxy_recall, proxy_f1, _ = (
                precision_recall_fscore_support(
                    rating_actual,
                    rating_predictions,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            )
            rating_proxy = {
                "mapping": {
                    "1-2": "Negative",
                    "3": "Neutral",
                    "4-5": "Positive",
                },
                "test_rows": len(rating_actual),
                "accuracy": round(
                    float(accuracy_score(rating_actual, rating_predictions)), 4
                ),
                "precision_macro": round(float(proxy_precision), 4),
                "recall_macro": round(float(proxy_recall), 4),
                "f1_macro": round(float(proxy_f1), 4),
                "labels": labels,
                "confusion_matrix": confusion_matrix(
                    rating_actual, rating_predictions, labels=labels
                ).astype(int).tolist(),
            }
    for key, estimator in make_estimators().items():
        evaluation_model = make_pipeline(estimator)
        evaluation_model.fit(x_train, y_train)
        predictions = evaluation_model.predict(x_test)
        test_predictions[key] = predictions.tolist()
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, labels=labels, average="macro", zero_division=0
        )
        matrix = confusion_matrix(y_test, predictions, labels=labels)
        language_metrics = {}
        if "language" in frame.columns:
            test_languages = frame.loc[x_test.index, "language"].tolist()
            test_actual = y_test.tolist()
            for language in sorted({value for value in test_languages if value}):
                group_indices = [
                    index
                    for index, value in enumerate(test_languages)
                    if value == language
                ]
                group_actual = [test_actual[index] for index in group_indices]
                group_predictions = [predictions[index] for index in group_indices]
                group_labels = sorted(set(group_actual))
                group_precision, group_recall, group_f1, _ = (
                    precision_recall_fscore_support(
                        group_actual,
                        group_predictions,
                        labels=group_labels,
                        average="macro",
                        zero_division=0,
                    )
                )
                language_metrics[language] = {
                    "test_rows": len(group_actual),
                    "accuracy": round(
                        float(accuracy_score(group_actual, group_predictions)), 4
                    ),
                    "precision_macro": round(float(group_precision), 4),
                    "recall_macro": round(float(group_recall), 4),
                    "f1_macro": round(float(group_f1), 4),
                    "label_support": label_counts(pd.Series(group_actual)),
                    "small_sample": len(group_actual) < 10,
                }
        model_results[key] = {
            "name": MODEL_NAMES[key],
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision_macro": round(float(precision), 4),
            "recall_macro": round(float(recall), 4),
            "f1_macro": round(float(f1), 4),
            "labels": labels,
            "confusion_matrix": matrix.astype(int).tolist(),
            "test_support": label_counts(y_test),
            "language_metrics": language_metrics,
        }

        full_model = make_pipeline(make_estimators()[key])
        full_model.fit(frame["review"], frame[target])
        full_models[key] = full_model

    actual = y_test.tolist()
    comparisons = []
    for first, second in itertools.combinations(model_results, 2):
        first_correct = [
            predicted == expected
            for predicted, expected in zip(test_predictions[first], actual)
        ]
        second_correct = [
            predicted == expected
            for predicted, expected in zip(test_predictions[second], actual)
        ]
        first_only = sum(a and not b for a, b in zip(first_correct, second_correct))
        second_only = sum(b and not a for a, b in zip(first_correct, second_correct))
        discordant = first_only + second_only
        p_value = (
            1.0
            if discordant == 0
            else exact_binomial_two_sided(first_only, discordant)
        )
        comparisons.append(
            {
                "model_a": MODEL_NAMES[first],
                "model_b": MODEL_NAMES[second],
                "a_correct_b_wrong": int(first_only),
                "a_wrong_b_correct": int(second_only),
                "discordant_pairs": int(discordant),
                "p_value": p_value,
            }
        )

    adjusted_values = holm_adjust([item["p_value"] for item in comparisons])
    for comparison, adjusted in zip(comparisons, adjusted_values):
        comparison["p_value_holm"] = round(adjusted, 6)
        comparison["significant_at_0_05"] = adjusted < 0.05

    best_key = max(model_results, key=lambda key: model_results[key]["f1_macro"])
    return {
        "models": model_results,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "pairwise_significance": {
            "test": "Exact McNemar test with Holm correction",
            "alpha": 0.05,
            "comparisons": comparisons,
            "null_hypothesis_rejected": any(
                item["significant_at_0_05"] for item in comparisons
            ),
        },
        "best_model": best_key,
        "best_model_name": MODEL_NAMES[best_key],
        "label_counts": label_counts(frame[target]),
        "rating_proxy": rating_proxy,
        "models_for_prediction": full_models,
    }


@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.get("/<path:filename>")
def static_files(filename):
    if filename not in {
        "app.js",
        "styles.css",
        "MediSentiML_Stakeholder_Guide.pdf",
        "MediSentiML_Research_Pipeline.ipynb",
    }:
        return jsonify({"error": "Not found."}), 404
    return send_from_directory(ROOT, filename)


@app.get("/download/full-report")
def download_full_report():
    report_name = (
        "Sentiment Analysis of patients Review on hospital service "
        "using Machine learning-FULL REPORT.docx"
    )
    report_path = ROOT / report_name
    if not report_path.is_file():
        return jsonify({"error": "The full report file is not available."}), 404
    return send_from_directory(
        ROOT,
        report_name,
        as_attachment=True,
        download_name=report_name,
    )


@app.get("/api/health")
def health():
    return jsonify({"ready": True, "trained": bool(TRAINED_MODELS)})


@app.get("/api/decisions/template/<template_type>")
def decision_template(template_type):
    if template_type == "raw":
        content = "review,department,language\n"
        filename = "medisenti-raw-patient-feedback-template.csv"
    elif template_type == "patient":
        content = "review,sentiment,aspect,department,language\n"
        filename = "medisenti-patient-feedback-template.csv"
    else:
        return jsonify({"error": "Only patient feedback templates are available."}), 404
    response = Response(content, mimetype="text/csv")
    response.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


@app.post("/api/decisions/analyze")
def analyze_decisions():
    patient_file = request.files.get("patient_feedback")
    if any(
        upload is not None and upload.filename
        for upload in (
            request.files.get("staff_feedback"),
            request.files.get("workforce_metrics"),
        )
    ):
        return jsonify(
            {"error": "Only patient/customer feedback CSVs are supported."}
        ), 400
    if patient_file is None or not patient_file.filename:
        return jsonify({"error": "Choose a patient feedback CSV to analyze."}), 400
    if Path(patient_file.filename).suffix.casefold() != ".csv":
        return jsonify({"error": "The patient feedback file must be a CSV."}), 400

    try:
        records, quality = read_patient_feedback(patient_file.read())
        patient_summary = summarize_patient_feedback(records, quality)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    return jsonify(
        {
            "patient_feedback": patient_summary,
            "limitations": [
                "Feedback findings use the sentiment and aspect labels supplied in the CSV; the decision analysis does not infer or validate those labels.",
                "Language-group summaries rely on optional human-entered language tags; untagged rows are shown separately and no language is guessed or translated.",
                "Areas are ordered by observed negative-review count, then negative share. This is a review queue, not a causal or clinical risk score.",
                "Findings with fewer than five feedback records are marked as small samples and should be checked before decisions.",
                "Management prompts are generic review questions, not prescribed interventions.",
                "Review text is not returned in this report. Remove identifying details before preparing or sharing source files.",
            ],
        }
    )


@app.post("/api/predict/bulk")
def predict_bulk():
    with MODEL_LOCK:
        models_snapshot = dict(TRAINED_MODELS)
    if not models_snapshot:
        return jsonify(
            {"error": "Train the models before classifying raw patient reviews."}
        ), 409

    uploaded = request.files.get("patient_feedback") or request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose a raw patient feedback CSV."}), 400
    if Path(uploaded.filename).suffix.casefold() != ".csv":
        return jsonify({"error": "The patient feedback file must be a CSV."}), 400

    try:
        entries = read_raw_csv(
            uploaded.read(), request.form.get("text_column", "").strip()
        )
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    records = []
    prediction_rows = []
    dropped_rows = 0
    pii_redactions = 0
    for row_number, entry in enumerate(entries, start=2):
        review = str(entry.get("review", "")).strip()
        if not review:
            dropped_rows += 1
            continue

        review, redactions = redact_pii(review)
        pii_redactions += redactions
        sentiment = str(models_snapshot["sentiment"].predict([review])[0])
        aspect = str(models_snapshot["aspect"].predict([review])[0])

        department = str(entry.get("department", "")).strip() or "Unspecified"
        department, department_redactions = redact_pii(department)
        pii_redactions += department_redactions

        language_value = str(entry.get("language", "")).strip()
        language = normalize_language_label(language_value) if language_value else "Not tagged"
        if language_value and language is None:
            return jsonify(
                {
                    "error": (
                        f"The patient feedback CSV row {row_number} has an unsupported "
                        "language tag. Use English, Hausa, Nigerian Pidgin, "
                        "Mixed (code-switched), or Other / unclear."
                    )
                }
            ), 400

        records.append(
            {
                "sentiment": sentiment,
                "aspect": aspect,
                "department": department,
                "language": language,
            }
        )
        prediction_rows.append(
            {
                "review": review,
                "sentiment": sentiment,
                "aspect": aspect,
                "department": department,
                "language": language,
            }
        )

    if not prediction_rows:
        return jsonify({"error": "No non-empty review text was found in the CSV."}), 400

    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["review", "sentiment", "aspect", "department", "language"],
    )
    writer.writeheader()
    writer.writerows(prediction_rows)

    quality = {
        "input_rows": len(entries),
        "used_rows": len(records),
        "dropped_rows": dropped_rows,
        "pii_redactions": pii_redactions,
        "language_counts": dict(
            sorted(Counter(record["language"] for record in records).items())
        ),
    }
    patient_summary = summarize_patient_feedback(records, quality)
    return jsonify(
        {
            "patient_feedback": patient_summary,
            "predictions_csv": output.getvalue(),
            "limitations": [
                "Sentiment and aspect labels were generated by the models trained in the current local server session.",
                "Predictions are exploratory and must be verified by fluent human reviewers using independently labeled examples.",
                "The decision center summarizes model predictions; it does not prove that the predictions are correct or establish causes.",
                "Language-group summaries rely on optional human-entered language tags; untagged rows are shown separately.",
                "Areas are ordered by predicted negative-review count, then negative share. This is a review queue, not a causal or clinical risk score.",
                "Findings with fewer than five feedback records are marked as small samples and should be checked before decisions.",
                "The classified CSV contains de-identified review text and model predictions. Review it before sharing.",
            ],
        }
    )


@app.post("/api/prepare")
def prepare():
    uploaded = request.files.get("file")
    pasted_text = request.form.get("raw_text", "")
    requested_text_column = request.form.get("text_column", "").strip()
    source_type = request.form.get("source_type", "other")
    source_default = SOURCE_TYPES.get(source_type)
    if source_default is None:
        return jsonify({"error": "Choose a recognized feedback source."}), 400
    has_file = uploaded is not None and bool(uploaded.filename)

    if has_file and pasted_text.strip():
        return jsonify({"error": "Choose either a file or pasted text, not both."}), 400
    if not has_file and not pasted_text.strip():
        return jsonify({"error": "Upload a TXT/CSV file or paste raw patient feedback first."}), 400

    try:
        if has_file:
            extension = Path(uploaded.filename).suffix.casefold()
            raw_bytes = uploaded.read()
            if extension == ".txt":
                try:
                    text = raw_bytes.decode("utf-8-sig")
                except UnicodeDecodeError as error:
                    raise ValueError(
                        "Could not read this file as UTF-8. Save it with UTF-8 encoding and retry."
                    ) from error
                entries = [
                    {"review": review, "source": "", "date": ""}
                    for review in parse_text_entries(text)
                ]
            elif extension == ".csv":
                entries = read_raw_csv(raw_bytes, requested_text_column)
            else:
                raise ValueError("Raw preparation accepts .txt or .csv files.")
        else:
            entries = [
                {"review": review, "source": "", "date": ""}
                for review in parse_text_entries(pasted_text)
            ]

        if len(entries) > 50000:
            raise ValueError("This local prototype supports up to 50,000 raw records per preparation run.")
        records, summary = prepare_entries(entries, source_default)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    response = Response(make_annotation_csv(records), mimetype="text/csv; charset=utf-8")
    response.headers["Content-Disposition"] = (
        'attachment; filename="medisenti-annotation-draft.csv"'
    )
    response.headers["X-Preparation-Summary"] = json.dumps(summary)
    return response


@app.post("/api/train")
def train():
    global LAST_REPORT, TRAINED_MODELS

    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose a CSV file first."}), 400
    if not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please choose a .csv file."}), 400

    try:
        frame, summary = read_reviews(uploaded.read())
        sentiment = train_task(frame, "sentiment")
        aspect = train_task(frame, "aspect")
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    new_models = {
        "sentiment": sentiment["models_for_prediction"][sentiment["best_model"]],
        "aspect": aspect["models_for_prediction"][aspect["best_model"]],
    }
    new_report = {
        "summary": {
            **summary,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "sentiment_label_counts": sentiment["label_counts"],
            "aspect_label_counts": aspect["label_counts"],
        },
        "tasks": {
            "sentiment": {
                "models": sentiment["models"],
                "train_rows": sentiment["train_rows"],
                "test_rows": sentiment["test_rows"],
                "rating_proxy": sentiment["rating_proxy"],
                "pairwise_significance": sentiment["pairwise_significance"],
                "best_model": sentiment["best_model"],
                "best_model_name": sentiment["best_model_name"],
            },
            "aspect": {
                "models": aspect["models"],
                "train_rows": aspect["train_rows"],
                "test_rows": aspect["test_rows"],
                "pairwise_significance": aspect["pairwise_significance"],
                "best_model": aspect["best_model"],
                "best_model_name": aspect["best_model_name"],
            },
        },
        "method_notes": [
            "TF-IDF combines word unigrams/bigrams and character 3-5-grams to retain phrase context and tolerate spelling variation across English, Hausa, Nigerian Pidgin, and code-switched text.",
            "Text is not translated and language is not guessed. Optional human-entered language tags are used to report held-out subgroup metrics, not as prediction features.",
            "Negation and local-language terms, including Hausa 'ba' and Pidgin 'no dey', are deliberately retained.",
            "The best macro-F1 model for each task is retrained on all uploaded rows for preview predictions.",
            "Pairwise accuracy differences use an exact McNemar test with Holm correction at alpha 0.05.",
            "When 1-5 star ratings are provided, a rating-only sentiment proxy (1-2 Negative, 3 Neutral, 4-5 Positive) is compared on rated holdout rows; ratings are not model features and the proxy is not a substitute for reviewed sentiment labels.",
            f"The thesis proposes a target sample of {TARGET_SAMPLE_MIN} to {TARGET_SAMPLE_MAX} eligible records; smaller datasets should be treated as pilot evidence, not as meeting that target.",
            "Each row receives one aspect and one sentiment label. A multi-aspect comment must be annotated as separate aspect-sentiment rows; this classifier does not extract every aspect phrase from one comment.",
            "Related rows from the same source comment can appear in both sides of the random holdout split; this may overstate generalization and should be addressed in independent validation.",
            "Holdout statistical tests are exploratory and do not replace independent external validation.",
            "Uploaded review text is processed in memory and is not written to disk or sent to a database.",
        ],
    }
    with MODEL_LOCK:
        TRAINED_MODELS = new_models
        LAST_REPORT = new_report
    return jsonify(new_report)


@app.post("/api/predict")
def predict():
    with MODEL_LOCK:
        models_snapshot = dict(TRAINED_MODELS)
    if not models_snapshot:
        return jsonify({"error": "Train the models with a labeled CSV before previewing a review."}), 409

    payload = request.get_json(silent=True)
    review_value = payload.get("review") if isinstance(payload, dict) else None
    if not isinstance(review_value, str):
        return jsonify({"error": "Review text must be a string."}), 400
    review = review_value.strip()
    if not review:
        return jsonify({"error": "Enter review text to analyze."}), 400
    if len(review) > 5000:
        return jsonify({"error": "Review text must be 5,000 characters or fewer."}), 400

    redacted, redaction_count = redact_pii(review)
    result = {
        "sentiment": str(models_snapshot["sentiment"].predict([redacted])[0]),
        "aspect": str(models_snapshot["aspect"].predict([redacted])[0]),
        "pii_redactions": redaction_count,
        "note": "Predictions use the best macro-F1 models from the most recent training run.",
    }
    return jsonify(result)


@app.errorhandler(RequestEntityTooLarge)
def request_too_large(_error):
    return jsonify({"error": "CSV files must be 10 MB or smaller."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    default_host = "0.0.0.0" if ("PORT" in os.environ or "RENDER" in os.environ) else "127.0.0.1"
    host = os.environ.get("HOST", default_host)
    app.run(host=host, port=port, debug=False)
