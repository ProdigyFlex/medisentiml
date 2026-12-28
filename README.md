# MediSentiML local research prototype

This local app provides a descriptive customer-experience decision center for
labeled patient feedback. It also trains and compares a sentiment classifier
and an aspect classifier from an explicitly labeled patient-review CSV. It
compares Multinomial Naive Bayes, Linear SVM, and Random Forest
using a stratified 70/30 train/test split, TF-IDF features, and macro-averaged
precision, recall, and F1 alongside accuracy.
For each task it also reports paired exact McNemar tests on holdout correctness,
with Holm correction across the three model comparisons.

The app is an exploratory operational decision-support prototype, not a validated
clinical decision system. Feedback summaries depend on the supplied human labels;
they do not establish causes or replace management or clinical review.
A single model holdout split and its paired tests are exploratory and do not
establish generalizable performance or replace independent validation.

## Run on Windows

Install Python 3.10 or later, then open a terminal in this folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python server.py
```

Open <http://127.0.0.1:5000> in Chrome. Keep the terminal open while using the app.
Stop the local server with Ctrl+C.

Run the focused pipeline tests after installing the requirements:

```powershell
python -m unittest discover -s tests
```

For the thesis's reproducible Jupyter workflow, open
[`MediSentiML_Research_Pipeline.ipynb`](./MediSentiML_Research_Pipeline.ipynb)
in VS Code, select the project's `.venv` Python kernel, and set `CSV_PATH` to an
approved, anonymized dataset. The notebook reuses the app's pandas/scikit-learn
pipeline and exports aggregate metrics only; no dataset is included.

## Prepare the dataset

On the **Data sources** page, paste raw reviews or prepare a UTF-8 `.txt` or `.csv`
file. Text files support one review per line or multi-line reviews separated by
blank lines. For raw CSVs, the app detects columns named `review`, `text`,
`feedback`, `comment`, `complaint`, `suggestion`, or `message`; enter a column
name in the form if yours uses another header. The preparation step retains
source, date/timestamp, and star-rating metadata when provided.
Choose whether the input is from public online reviews or SERVICOM so that source
is recorded in the draft. Public reviews must be supplied as an approved export;
the app does not fetch or scrape them. Direct SERVICOM system access is not
connected until the institution's authorized API details are available.

Preparation normalizes Unicode and spacing, removes URLs/HTML tags, redacts
email and phone-like strings, drops empty entries, and flags short or repeated
reviews without silently discarding them. Each row is marked **Pending human
screening** with eligibility flags. Reviewers must confirm the study's criteria:
at least three words, relevance to an AKTH service aspect, subjective sentiment,
and a collection date from January 2021 through August 2026. Rows without a
valid date or outside this period must be resolved or excluded. Set
`eligibility_status` to `Eligible` or `Exclude`; the training endpoint rejects
pending or unknown statuses and excludes explicitly screened-out rows.
Hausa characters (including `ƙ`, `ɗ`, and `ɓ`), Nigerian Pidgin words,
punctuation, and negation are preserved. Text is not translated, and language
is not guessed. The downloaded annotation draft includes blank `language`,
`annotation_notes`, `sentiment`, and `aspect` fields.
Its first three columns are always `review`, `sentiment`, and `aspect`, matching
the training CSV schema; the label cells stay blank until reviewed by annotators.
After preparation finishes, use the displayed **Download prepared annotation CSV**
link to save the draft.
Annotators should record English, Hausa, Nigerian Pidgin, Mixed (code-switched),
or Other / unclear, and use notes for ambiguous expressions. Sentiment and
aspect gold labels must be reviewed by people familiar with the language and
local usage before training; unclear cases should be adjudicated rather than
forced into a label.

The training CSV needs these columns:

| Column | Meaning | Example |
| --- | --- | --- |
| `review` | An anonymized patient feedback text | `The nurse was kind but I waited a long time.` |
| `sentiment` | Manually reviewed gold label: Positive, Negative, or Neutral | `Negative` |
| `aspect` | Manually reviewed service category | `Waiting time` |
| `language` (optional) | Human-assessed language group: English, Hausa, Nigerian Pidgin, Mixed (code-switched), or Other / unclear | `Mixed (code-switched)` |
| `rating` (optional) | Original 1-5 star rating, used only as a separate polarity baseline | `1` |
| `eligibility_status` (prepared drafts) | Human screening decision: Eligible or Exclude | `Eligible` |
| `date` (required with `eligibility_status`) | Review date within the study period for included records | `2026-03-01` |

`review_text`/`text`, `polarity`/`label`, and `service_aspect`/`category` are
accepted aliases. Every row must have all three values. Use multiple examples for
each sentiment and aspect; each label needs at least two records, and both the
training and test split must have room for every label. More data per class is
strongly recommended.
For prepared drafts, complete screening before training. The endpoint excludes
rows explicitly marked `Exclude`, rejects pending or unknown screening labels,
and validates eligible dates against the study period.
The thesis proposes 1,500 to 2,500 eligible records; smaller datasets should be
reported as pilot evidence rather than as meeting that target.
Treat each row as one aspect-sentiment pair. If a single source comment mentions
multiple service aspects, annotate one row per aspect and retain the same
`record_id`; note that a row-level random split can then place related rows in
both train and test sets and overstate performance.
When ratings are available, the app reports a separate rating-only comparison
(1-2 stars = Negative, 3 = Neutral, 4-5 = Positive) on rated holdout rows. This
is a proxy baseline, not a model feature or a replacement for human labels.

## Patient experience decision center

Open **Stakeholder guide (PDF)** from the left navigation for the plain-language
user guide; it opens in a new tab and can be downloaded or printed from Chrome.

The **Decision center** supports two analysis methods:

* **Classify raw reviews with trained models**: upload a CSV with a `review`
  column. The current local server session's best sentiment and aspect models
  predict Positive/Neutral/Negative and a service aspect for every non-empty
  review. Optional `department` and human-entered `language` columns are
  retained. The page displays the aggregate findings and offers a
  **Download classified CSV** button.
* **Analyze supplied sentiment and aspect labels**: upload a CSV with `review`,
  `sentiment`, and `aspect`. The app summarizes the supplied labels without
  inferring them.

Download the appropriate template from the page to see the expected headers.
For the labeled method:

* **Patient feedback**: `review`, `sentiment`, and `aspect` are required.
  `department` and `language` are optional. Language is entered by a human as
  English, Hausa, Nigerian Pidgin, Mixed (code-switched), or Other / unclear;
  untagged rows remain visible as Not tagged. Labels must be reviewed by a
  person; sentiment must be Positive, Negative, or Neutral. The Decision Center
  summarizes supplied labels and does not infer them from a trained model.
  Patient-facing service aspects include Provider attitude, waiting time,
  records management, and clinical investigations. Older `Staff & nurses`
  aspect labels are reported as Provider attitude.

The Overview summarizes the number of patient reviews and the positive and
negative shares of classified or labeled feedback. Import the patient CSV in
the Decision Center to populate these measures and priority themes; its Overview
prompt opens that import screen. Feedback themes are ordered by negative-review
count, then negative share.
Themes with fewer than five feedback records are flagged as small samples.
Language summaries compare negative counts by language group and aspect, with
small samples flagged. They rely on accurate human tags and labels; the app does
not identify language or translate review text.
Managers should validate themes with patient representatives, service teams, and
other approved evidence before agreeing on an improvement.

The action plan is saved in browser storage on the current device/profile. It
does not save feedback text; export the decision report JSON to share or back up
the current analysis and actions. Re-import the patient CSV after a page refresh to
recreate the analysis.

The app does not scrape the web or connect to MongoDB. Uploaded CSVs are processed
in memory by the local server and are not saved there. Remove names and other
identifying details yourself before importing; automated redaction cannot
reliably detect every identifier. Do not upload identifiable health information.

The text pipeline combines Unicode-aware TF-IDF word unigrams/bigrams with
character 3-5-grams. Character features can help represent spelling variation
and related word forms, but they do not resolve meaning or guarantee accurate
Hausa/Pidgin predictions. Language tags are optional and used to report
held-out metrics by language group; they are not prediction inputs. Results for
groups with fewer than 10 test reviews are flagged as small samples. Review
group metrics with fluent speakers, and use enough labeled examples from each
language mix for meaningful evaluation. Predictions and model scores remain
exploratory until validated on representative, independently labeled data.

After training, open **Model evaluation** and use **Try a review with the
trained model** to preview sentiment and service-aspect predictions for a
de-identified review (up to 5,000 characters). The form is unavailable until a
model has been trained. It uses the best macro-F1 models from the current
training run; this preview does not demonstrate correctness. Assess model
quality using the holdout results and independently human-labeled examples.

The local app does not perform Google Maps/social-media scraping, connect to
SERVICOM, or store feedback in MongoDB Atlas. Those integrations require
institutional authorization, platform-compliant access methods, and an approved
privacy/security design; no credentials or patient records are sent to a cloud
service by this prototype. The current workflow accepts approved exports and
processes them locally. The Flask application and companion Jupyter notebook
share the Python/pandas/scikit-learn pipeline; retain the approved source
dataset separately.

The selected models are retrained on the full uploaded dataset for the review
preview. This preview is not an independent evaluation; use the displayed
holdout metrics when reporting test performance. The prototype includes
pairwise exact McNemar tests with Holm correction on that same holdout set; report
the test size and interpret results cautiously because small or non-independent
reviews can make significance tests unreliable.
