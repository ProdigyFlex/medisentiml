const navLinks = document.querySelectorAll('.nav-link');
const pageSections = document.querySelectorAll('.page-section');

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[character]);
}

function showPage(name) {
  const target = document.getElementById(`page-${name}`);
  if (!target) return;
  pageSections.forEach((section) => section.classList.toggle('active', section === target));
  navLinks.forEach((link) => link.classList.toggle('active', link.dataset.page === name));
  document.getElementById('breadcrumb-current').textContent = target.dataset.title;
  document.getElementById('sidebar').classList.remove('open');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

document.querySelectorAll('[data-page], [data-goto]').forEach((link) => {
  link.addEventListener('click', (event) => {
    event.preventDefault();
    showPage(link.dataset.page || link.dataset.goto);
  });
});

document.getElementById('menu-button').addEventListener('click', () => {
  document.getElementById('sidebar').classList.toggle('open');
});
document.getElementById('dismiss-note').addEventListener('click', () => {
  document.querySelector('.prototype-note').remove();
});

const FONT_SCALE_KEY = 'medisenti.font-scale.v1';
const fontScaleButtons = document.querySelectorAll('[data-font-scale]');

function applyFontScale(scale) {
  const valid = ['compact', 'standard', 'large'].includes(scale) ? scale : 'standard';
  document.documentElement.setAttribute('data-font-scale', valid);
  fontScaleButtons.forEach((btn) => {
    const isActive = btn.dataset.fontScale === valid;
    btn.classList.toggle('active', isActive);
    btn.setAttribute('aria-pressed', String(isActive));
  });
  try {
    localStorage.setItem(FONT_SCALE_KEY, valid);
  } catch (_err) {
    // Ignore storage restrictions
  }
}

fontScaleButtons.forEach((btn) => {
  btn.addEventListener('click', () => applyFontScale(btn.dataset.fontScale));
});

try {
  applyFontScale(localStorage.getItem(FONT_SCALE_KEY) || 'standard');
} catch (_err) {
  applyFontScale('standard');
}

document.querySelectorAll('[data-sample-review]').forEach((chip) => {
  chip.addEventListener('click', () => {
    const textarea = document.getElementById('prediction-review');
    if (!textarea) return;
    textarea.value = chip.dataset.sampleReview;
    textarea.focus();
  });
});

const csvUpload = document.getElementById('csv-upload');
const uploadZone = document.getElementById('upload-zone');
const uploadResult = document.getElementById('upload-result');
const trainButton = document.getElementById('train-button');
const selectedFileName = document.getElementById('selected-file-name');
const evaluationPanel = document.getElementById('evaluation-panel');
const predictionForm = document.getElementById('prediction-form');
const predictionSubmit = document.getElementById('prediction-submit');
const predictionStatus = document.getElementById('prediction-status');
const predictionResult = document.getElementById('prediction-result');
let selectedFile = null;
let latestReport = null;
let predictionModelsReady = false;

function setUploadMessage(message, isError) {
  uploadResult.textContent = message;
  uploadResult.classList.toggle('error', Boolean(isError));
}

function setPredictionAvailability(available, message) {
  predictionModelsReady = available;
  predictionSubmit.disabled = !available;
  if (decisionPredictMode) {
    decisionPredictMode.disabled = !available;
    if (!available && decisionPredictMode.checked) {
      document.getElementById('decision-label-mode').checked = true;
    }
  }
  if (typeof updateDecisionMode === 'function') updateDecisionMode();
  if (!latestReport) {
    document.getElementById('model-callout-title').textContent = available
      ? 'Trained models are ready for review previews'
      : 'No model has been trained yet';
    document.getElementById('model-callout-message').textContent = available
      ? 'The local server has trained models available. Holdout metrics are not available in this browser session; a preview alone does not establish accuracy.'
      : 'Import a labeled CSV from Data sources to train and compare the models locally. Metrics will only appear after an actual holdout evaluation.';
    document.querySelectorAll('.model-state').forEach((state) => {
      state.textContent = available ? 'Preview ready' : 'Not trained';
    });
  }
  predictionStatus.textContent = message || (available
    ? 'Trained models are ready. Predictions are exploratory; verify them against human labels.'
    : 'Train the models from Data sources before trying a review.');
  predictionStatus.classList.remove('error');
}

function setPredictionError(message) {
  predictionStatus.textContent = message;
  predictionStatus.classList.add('error');
}

function selectCsv(file) {
  selectedFile = null;
  trainButton.disabled = true;
  if (!file) {
    selectedFileName.textContent = 'No dataset selected';
    return;
  }
  if (!file.name.toLowerCase().endsWith('.csv')) {
    selectedFileName.textContent = 'No dataset selected';
    setUploadMessage('Please choose a CSV file.', true);
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    selectedFileName.textContent = 'No dataset selected';
    setUploadMessage('CSV files must be 10 MB or smaller.', true);
    return;
  }
  selectedFile = file;
  selectedFileName.textContent = file.name;
  trainButton.disabled = false;
  setUploadMessage('Ready to train. Required: review, sentiment, and aspect. If the file includes eligibility_status, screen every row as Eligible or Exclude and provide an in-period date for eligible rows.', false);
}

function createTable(headers, rows, className) {
  const table = document.createElement('table');
  table.className = className;
  const head = document.createElement('thead');
  const headerRow = document.createElement('tr');
  headers.forEach((value) => {
    const cell = document.createElement('th');
    cell.scope = 'col';
    cell.textContent = value;
    headerRow.append(cell);
  });
  head.append(headerRow);
  table.append(head);

  const body = document.createElement('tbody');
  rows.forEach((row) => {
    const rowElement = document.createElement('tr');
    row.forEach((value, index) => {
      const cell = document.createElement(index === 0 ? 'th' : 'td');
      if (index === 0) cell.scope = 'row';
      cell.textContent = String(value);
      rowElement.append(cell);
    });
    body.append(rowElement);
  });
  table.append(body);
  return table;
}

function renderTaskEvaluation(title, task, taskKey) {
  const section = document.createElement('section');
  section.className = 'evaluation-table-wrap';
  const heading = document.createElement('h3');
  heading.textContent = `${title} (test n=${task.test_rows})`;
  section.append(heading);

  const metricTable = createTable(
    ['Model', 'Accuracy', 'Macro precision', 'Macro recall', 'Macro F1'],
    Object.entries(task.models).map(([key, model]) => [
      model.name,
      `${(model.accuracy * 100).toFixed(1)}%`,
      `${(model.precision_macro * 100).toFixed(1)}%`,
      `${(model.recall_macro * 100).toFixed(1)}%`,
      `${(model.f1_macro * 100).toFixed(1)}%`
    ]),
    'evaluation-table'
  );
  metricTable.querySelectorAll('tbody tr').forEach((row, index) => {
    const modelKey = Object.keys(task.models)[index];
    if (modelKey === task.best_model) row.classList.add('best-row');
  });
  section.append(metricTable);

  const languageHeading = document.createElement('h3');
  languageHeading.textContent = 'Held-out results by language group';
  section.append(languageHeading);
  const languageRows = [];
  Object.entries(task.models).forEach(([key, model]) => {
    Object.entries(model.language_metrics || {}).forEach(([language, metrics]) => {
      languageRows.push([
        language,
        model.name,
        metrics.test_rows,
        Object.entries(metrics.label_support).map(([label, count]) => `${label} ${count}`).join(', '),
        `${(metrics.accuracy * 100).toFixed(1)}%`,
        `${(metrics.f1_macro * 100).toFixed(1)}%`,
        metrics.small_sample ? 'Small test group (n < 10); interpret cautiously' : 'Exploratory; verify with fluent reviewers'
      ]);
    });
  });
  if (languageRows.length) {
    section.append(createTable(
      ['Language group', 'Model', 'Test reviews', 'Observed labels', 'Accuracy', 'Macro F1', 'Interpretation'],
      languageRows,
      'evaluation-table'
    ));
  } else {
    const languageNote = document.createElement('p');
    languageNote.className = 'evaluation-note';
    languageNote.textContent = 'No language-tagged examples were available in this test split. Add the optional language column to the CSV and use English, Hausa, Nigerian Pidgin, Mixed (code-switched), or Other / unclear to inspect group results.';
    section.append(languageNote);
  }

  const significanceHeading = document.createElement('h3');
  significanceHeading.textContent = 'Paired accuracy significance test';
  section.append(significanceHeading);
  const significance = task.pairwise_significance;
  const significanceSummary = document.createElement('p');
  significanceSummary.className = 'evaluation-note';
  significanceSummary.textContent =
    `${significance.test}; Holm-adjusted alpha = ${significance.alpha}. ` +
    `The equal-accuracy null is ${significance.null_hypothesis_rejected ? 'rejected' : 'not rejected'} on this holdout set.`;
  section.append(significanceSummary);
  section.append(createTable(
    ['Model pair', 'Discordant reviews', 'Raw p', 'Holm-adjusted p', 'Result'],
    significance.comparisons.map((comparison) => [
      `${comparison.model_a} vs ${comparison.model_b}`,
      `${comparison.a_correct_b_wrong} / ${comparison.a_wrong_b_correct}`,
      comparison.p_value.toFixed(4),
      comparison.p_value_holm.toFixed(4),
      comparison.significant_at_0_05 ? 'Significant' : 'Not significant'
    ]),
    'evaluation-table'
  ));

  Object.entries(task.models).forEach(([key, model]) => {
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = `${model.name} confusion matrix`;
    details.append(summary);

    const matrixRows = model.confusion_matrix.map((counts, rowIndex) => [
      model.labels[rowIndex],
      ...counts.map((count) => `${count}`)
    ]);
    const matrix = createTable(
      ['Actual / predicted', ...model.labels],
      matrixRows,
      'evaluation-table'
    );
    const caption = document.createElement('p');
    caption.className = 'evaluation-note';
    caption.textContent = `Rows are actual labels; columns are predicted labels. Test support: ${Object.entries(model.test_support).map(([label, count]) => `${label} ${count}`).join(', ')}.${key === task.best_model ? ' This model is used for preview predictions.' : ''}`;
    details.append(matrix, caption);
    section.append(details);
  });

  section.dataset.task = taskKey;
  return section;
}

function renderEvaluation(report) {
  const sentimentTask = report.tasks.sentiment;
  Object.entries(sentimentTask.models).forEach(([key, model]) => {
    document.getElementById(`metric-${key}-accuracy`).textContent = `${(model.accuracy * 100).toFixed(1)}%`;
    document.getElementById(`metric-${key}-precision`).textContent = `${(model.precision_macro * 100).toFixed(1)}%`;
    document.getElementById(`metric-${key}-recall`).textContent = `${(model.recall_macro * 100).toFixed(1)}%`;
    document.getElementById(`metric-${key}-f1`).textContent = `${(model.f1_macro * 100).toFixed(1)}%`;
    const state = document.getElementById(`model-state-${key}`);
    state.textContent = key === sentimentTask.best_model ? 'Best sentiment F1' : 'Evaluated';
    state.classList.toggle('best', key === sentimentTask.best_model);
  });

  const summary = report.summary;
  document.getElementById('model-callout-title').textContent = 'Models trained and compared';
  document.getElementById('model-callout-message').textContent =
    `${summary.used_rows.toLocaleString()} labeled reviews; stratified 70/30 holdout. ` +
    `${summary.language_annotation_rows.toLocaleString()} rows have human-entered language tags. ` +
    `Best sentiment model: ${sentimentTask.best_model_name}. ` +
    `Best aspect model: ${report.tasks.aspect.best_model_name}. ` +
    `${summary.pii_redactions} email/phone-like strings redacted before fitting.`;
  document.getElementById('evaluation-summary').textContent =
    `${summary.used_rows.toLocaleString()} eligible rows · ${summary.input_rows - summary.dropped_rows - (summary.screened_out_rows || 0)} retained before PII filtering · ${summary.screened_out_rows || 0} explicitly excluded · random seed ${summary.random_state}`;

  const tables = document.getElementById('evaluation-tables');
  tables.replaceChildren(
    renderTaskEvaluation('Sentiment classification · held-out test set', sentimentTask, 'sentiment'),
    renderTaskEvaluation('Service aspect classification · held-out test set', report.tasks.aspect, 'aspect')
  );
  const notes = document.createElement('p');
  notes.className = 'evaluation-note';
  const methodNotes = [...report.method_notes];
  if (sentimentTask.rating_proxy) {
    const proxy = sentimentTask.rating_proxy;
    methodNotes.push(
      `Star-rating-only baseline on ${proxy.test_rows} rated holdout rows: ` +
      `${(proxy.accuracy * 100).toFixed(1)}% accuracy and ` +
      `${(proxy.f1_macro * 100).toFixed(1)}% macro F1.`
    );
  }
  notes.textContent = methodNotes.join(' ');
  tables.append(notes);
  evaluationPanel.hidden = false;
}

csvUpload.addEventListener('change', (event) => selectCsv(event.target.files[0]));
uploadZone.addEventListener('dragover', (event) => {
  event.preventDefault();
  uploadZone.classList.add('dragging');
});
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragging'));
uploadZone.addEventListener('drop', (event) => {
  event.preventDefault();
  uploadZone.classList.remove('dragging');
  selectCsv(event.dataTransfer.files[0]);
});

trainButton.addEventListener('click', async () => {
  if (!selectedFile) return;
  trainButton.disabled = true;
  setUploadMessage('Training and evaluating text classifiers for sentiment and aspect labels…', false);
  const formData = new FormData();
  formData.append('file', selectedFile);
  try {
    const response = await fetch('/api/train', { method: 'POST', body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Training failed.');
    latestReport = data;
    renderEvaluation(data);
    setPredictionAvailability(true);
    setUploadMessage(
      `Training complete: ${data.summary.used_rows.toLocaleString()} rows used; ` +
      `${data.summary.dropped_rows} incomplete rows skipped; ` +
      `${data.summary.screened_out_rows || 0} manually excluded rows; ` +
      `${data.summary.pii_redactions} email/phone-like strings redacted. See Model evaluation for test metrics.`,
      false
    );
  } catch (error) {
    const message = error instanceof TypeError
      ? 'Could not reach the local research server. In this folder, run python server.py, then open http://127.0.0.1:5000.'
      : error.message;
    setUploadMessage(message, true);
  } finally {
    trainButton.disabled = !selectedFile;
  }
});

predictionForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (predictionSubmit.disabled) return;
  const review = document.getElementById('prediction-review').value.trim();
  if (!review) {
    setPredictionError('Enter a review to classify.');
    return;
  }

  predictionSubmit.disabled = true;
  predictionResult.hidden = true;
  predictionStatus.classList.remove('error');
  predictionStatus.textContent = 'Classifying the review with the trained models…';
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ review })
    });
    const data = await response.json();
    if (!response.ok) {
      if (response.status === 409) {
        setPredictionAvailability(false, data.error || 'Train the models before predicting.');
        return;
      }
      throw new Error(data.error || 'Could not classify this review.');
    }

    const sentimentEl = document.getElementById('prediction-sentiment');
    sentimentEl.textContent = data.sentiment;
    const sentimentCard = sentimentEl.closest('.prediction-result-card');
    if (sentimentCard) {
      sentimentCard.classList.remove('tone-negative', 'tone-neutral');
      if (data.sentiment === 'Negative') sentimentCard.classList.add('tone-negative');
      else if (data.sentiment === 'Neutral') sentimentCard.classList.add('tone-neutral');
    }
    document.getElementById('prediction-aspect').textContent = data.aspect;
    document.getElementById('prediction-note').textContent =
      `${data.note} ${data.pii_redactions ? `${data.pii_redactions} email/phone-like item(s) were redacted before prediction.` : ''}`;
    predictionResult.hidden = false;
    predictionStatus.textContent =
      'Prediction complete. Compare it with a human-reviewed label; this result alone does not establish accuracy.';
  } catch (error) {
    setPredictionError(
      error instanceof TypeError
        ? 'Could not reach the local research server. Start it with python server.py and retry.'
        : error.message
    );
  } finally {
    predictionSubmit.disabled = !predictionModelsReady;
  }
});

document.getElementById('download-report-button').addEventListener('click', () => {
  if (!latestReport) return;
  const blob = new Blob([JSON.stringify(latestReport, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'medisenti-model-evaluation.json';
  link.click();
  URL.revokeObjectURL(url);
});

const rawTextInput = document.getElementById('raw-text-input');
const rawFileInput = document.getElementById('raw-file-input');
const rawFileName = document.getElementById('raw-file-name');
const prepareButton = document.getElementById('prepare-button');
const prepareResult = document.getElementById('prepare-result');
const preparationForm = document.getElementById('preparation-form');
const feedbackSource = document.getElementById('feedback-source');
let rawFile = null;
let preparedDownloadUrl = null;

function updatePrepareButton() {
  prepareButton.disabled = !rawFile && !rawTextInput.value.trim();
}

function releasePreparedDownload() {
  if (preparedDownloadUrl) {
    URL.revokeObjectURL(preparedDownloadUrl);
    preparedDownloadUrl = null;
  }
}

function setPreparationMessage(message, isError) {
  prepareResult.textContent = message;
  prepareResult.classList.toggle('error', Boolean(isError));
}

rawFileInput.addEventListener('change', (event) => {
  releasePreparedDownload();
  setPreparationMessage('', false);
  const file = event.target.files[0];
  rawFile = null;
  if (!file) {
    rawFileName.textContent = 'No file selected';
    updatePrepareButton();
    return;
  }
  if (!/\.(txt|csv)$/i.test(file.name)) {
    rawFileInput.value = '';
    rawFileName.textContent = 'No file selected';
    setPreparationMessage('Choose a .txt or .csv file.', true);
    updatePrepareButton();
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    rawFileInput.value = '';
    rawFileName.textContent = 'No file selected';
    setPreparationMessage('Files must be 10 MB or smaller.', true);
    updatePrepareButton();
    return;
  }
  rawFile = file;
  rawTextInput.value = '';
  rawFileName.textContent = file.name;
  setPreparationMessage('', false);
  updatePrepareButton();
});

rawTextInput.addEventListener('input', () => {
  releasePreparedDownload();
  setPreparationMessage('', false);
  if (rawTextInput.value.trim()) {
    rawFile = null;
    rawFileInput.value = '';
    rawFileName.textContent = 'Using pasted text';
  } else if (!rawFile) {
    rawFileName.textContent = 'No file selected';
  }
  updatePrepareButton();
});

preparationForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!rawFile && !rawTextInput.value.trim()) {
    return;
  }
  releasePreparedDownload();
  prepareButton.disabled = true;
  setPreparationMessage('Preparing the annotation CSV…', false);
  try {
    const response = await fetch(preparationForm.action, {
      method: 'POST',
      body: new FormData(preparationForm)
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.error || 'Could not prepare this input.');
    }

    const contentDisposition = response.headers.get('Content-Disposition') || '';
    const filenameMatch = /filename="?([^";]+)"?/i.exec(contentDisposition);
    const filename = filenameMatch ? filenameMatch[1] : 'medisenti-annotation-draft.csv';
    const preparationSummary = JSON.parse(
      response.headers.get('X-Preparation-Summary') || '{}'
    );
    const blob = await response.blob();
    preparedDownloadUrl = URL.createObjectURL(blob);

    setPreparationMessage(
      `CSV ready (${preparationSummary.prepared_records || 0} rows). Download and complete human screening before labeling: confirm aspect relevance, subjective sentiment, and the ${preparationSummary.outside_study_period || 0} record(s) flagged outside the study dates. Mark each row Eligible or Exclude before training.`,
      false
    );
    const downloadLink = document.createElement('a');
    downloadLink.href = preparedDownloadUrl;
    downloadLink.download = filename;
    downloadLink.className = 'button button-secondary';
    downloadLink.textContent = 'Download prepared annotation CSV';
    prepareResult.append(document.createElement('br'), downloadLink);
  } catch (error) {
    const message = error instanceof TypeError
      ? 'Could not reach the local research server. In this folder, run python server.py, then open http://127.0.0.1:5000.'
      : error.message;
    setPreparationMessage(message, true);
  } finally {
    updatePrepareButton();
  }
});

window.addEventListener('pagehide', releasePreparedDownload);

document.querySelectorAll('.source-import-button').forEach((button) => {
  button.addEventListener('click', () => {
    feedbackSource.value = button.dataset.source;
    document.getElementById('preparation-panel').scrollIntoView({ behavior: 'smooth' });
    rawFileInput.focus();
  });
});

const decisionInputs = {
  patient_feedback: document.getElementById('decision-patient-file')
};
const decisionModeInputs = document.querySelectorAll('input[name="decision-mode"]');
const decisionPredictMode = document.getElementById('decision-predict-mode');
const decisionModelStatus = document.getElementById('decision-model-status');
const decisionInputHelp = document.getElementById('decision-input-help');
const decisionTemplateLink = document.getElementById('decision-template-link');
const analyzeDecisionsButton = document.getElementById('analyze-decisions-button');
const decisionStatus = document.getElementById('decision-status');
const decisionReportPanel = document.getElementById('decision-report');
const downloadPredictionsButton = document.getElementById('download-predictions-button');
const actionStorageStatus = document.getElementById('action-storage-status');
const managerActionForm = document.getElementById('manager-action-form');
const managerActionRows = document.getElementById('manager-action-rows');
const actionEmptyState = document.getElementById('action-empty-state');
const exportActionPlanButton = document.getElementById('export-action-plan');
const ACTION_STORAGE_KEY = 'medisenti.manager-actions.v1';
const ACTION_STATUSES = ['Planned', 'In progress', 'Completed', 'Deferred'];
let currentDecisionReport = null;
let predictionsCsv = null;
let managerActions = [];
let actionStorageAvailable = true;

function setDecisionStatus(message, isError) {
  decisionStatus.textContent = message;
  decisionStatus.classList.toggle('error', Boolean(isError));
}

function updateDecisionMode() {
  const mode = document.querySelector('input[name="decision-mode"]:checked')?.value;
  const predictMode = mode === 'predict';
  decisionInputHelp.textContent = predictMode
    ? 'Raw CSV: a review column is required. Optional: department and language (English, Hausa, Nigerian Pidgin, Mixed, or Other / unclear).'
    : 'Labeled CSV: required review, sentiment (Positive/Neutral/Negative), and aspect. Optional: department and language.';
  decisionTemplateLink.href = predictMode
    ? '/api/decisions/template/raw'
    : '/api/decisions/template/patient';
  decisionTemplateLink.textContent = predictMode
    ? 'Download raw review template'
    : 'Download labeled feedback template';
  decisionModelStatus.textContent = predictMode
    ? (predictionModelsReady
      ? 'Trained models are ready for bulk classification.'
      : 'No trained models are available in this server session. Train models from Data sources first.')
    : 'This method analyzes sentiment and aspect labels supplied in the CSV.';
  decisionModelStatus.classList.toggle('error', predictMode && !predictionModelsReady);
  analyzeDecisionsButton.disabled = predictMode && !predictionModelsReady;
}

decisionModeInputs.forEach((input) => {
  input.addEventListener('change', updateDecisionMode);
});

function setActionStorageStatus(message, isError) {
  actionStorageStatus.textContent = message;
  actionStorageStatus.classList.toggle('error', Boolean(isError));
}

function disableActionEditing() {
  managerActionForm.querySelectorAll('input, textarea, button').forEach((field) => {
    field.disabled = true;
  });
  managerActionRows.querySelectorAll('button, select').forEach((field) => {
    field.disabled = true;
  });
}

function addEmptyMessage(container, message) {
  const paragraph = document.createElement('p');
  paragraph.className = 'empty-state';
  paragraph.textContent = message;
  container.replaceChildren(paragraph);
}

function createPriorityCard(aspect) {
  const card = document.createElement('article');
  const severityClass = aspect.negative_rate >= 50
    ? ' high-negative'
    : aspect.negative_rate >= 35
      ? ' mid-negative'
      : '';
  card.className = `priority-card${severityClass}`;
  const heading = document.createElement('div');
  heading.className = 'priority-card-heading';
  const title = document.createElement('h3');
  title.textContent = aspect.name;
  const sampleTag = document.createElement('span');
  sampleTag.className = aspect.small_sample ? 'sample-tag caution' : 'sample-tag';
  sampleTag.textContent = aspect.small_sample ? 'Small sample' : 'Review';
  heading.append(title, sampleTag);

  const evidence = document.createElement('p');
  evidence.className = 'priority-evidence';
  evidence.textContent =
    `${aspect.negative_count} negative of ${aspect.total_reviews} labeled patient reviews · ` +
    `${aspect.negative_rate}% negative`;
  const bar = document.createElement('div');
  bar.className = 'priority-bar';
  const fill = document.createElement('i');
  fill.style.width = `${Math.max(0, Math.min(100, aspect.negative_rate))}%`;
  bar.append(fill);

  const prompt = document.createElement('p');
  prompt.className = 'priority-prompt';
  prompt.textContent = aspect.management_prompt;
  const actionButton = document.createElement('button');
  actionButton.className = 'text-link-button';
  actionButton.type = 'button';
  actionButton.textContent = 'Add to action plan →';
  actionButton.addEventListener('click', () => {
    document.getElementById('action-focus').value = `Patient experience: ${aspect.name}`;
    document.getElementById('action-description').value = aspect.management_prompt;
    document.getElementById('action-focus').focus();
    document.getElementById('manager-action-form').scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
  card.append(heading, evidence, bar, prompt, actionButton);
  return card;
}

function renderPriorityList(summary) {
  const container = document.getElementById('patient-priorities');
  if (!summary) {
    addEmptyMessage(container, 'No patient feedback file provided.');
    return;
  }
  if (!summary.aspects.length) {
    addEmptyMessage(container, 'No labeled aspects were found.');
    return;
  }
  container.replaceChildren(...summary.aspects.map(createPriorityCard));
}

function renderLanguageBreakdown(report) {
  const container = document.getElementById('language-priorities');
  const summary = report.patient_feedback;
  const rows = summary.language_aspects.map((item) => [
      item.language,
      item.aspect,
      `${item.negative_count} / ${item.total_reviews}`,
      `${item.negative_rate}%`,
      item.small_sample ? 'Small sample' : 'Review'
    ]);
  if (!rows.length) {
    addEmptyMessage(container, 'No patient language tags were provided.');
    return;
  }
  container.replaceChildren(createTable(
    ['Language', 'Service aspect', 'Negative / total', 'Negative share', 'Sample'],
    rows,
    'evaluation-table'
  ));
}

function renderAspectCards(report) {
  const container = document.getElementById('aspect-detail-grid');
  const summary = report.patient_feedback;
  const cards = summary.aspects.map((aspect) => {
    const card = document.createElement('article');
    card.className = 'aspect-detail-card';
    const top = document.createElement('div');
    top.className = 'aspect-detail-top';
    const icon = document.createElement('span');
    icon.className = 'aspect-detail-icon';
    icon.textContent = 'P';
    const tag = document.createElement('span');
    tag.className = aspect.small_sample ? 'aspect-tone watch' : 'aspect-tone';
    tag.textContent = aspect.small_sample ? 'Small sample' : 'Patient feedback';
    top.append(icon, tag);
    const title = document.createElement('h2');
    title.textContent = aspect.name;
    const description = document.createElement('p');
    description.textContent = aspect.management_prompt;
    const stats = document.createElement('div');
    stats.className = 'aspect-detail-stats';
    const count = document.createElement('span');
    count.textContent = 'Negative feedback';
    const countValue = document.createElement('strong');
    countValue.textContent = `${aspect.negative_count} / ${aspect.total_reviews}`;
    count.append(countValue);
    const rate = document.createElement('span');
    rate.textContent = 'Negative share';
    const rateValue = document.createElement('strong');
    rateValue.textContent = `${aspect.negative_rate}%`;
    rate.append(rateValue);
    stats.append(count, rate);
    const progress = document.createElement('div');
    progress.className = 'mini-progress';
    const progressFill = document.createElement('i');
    progressFill.style.width = `${Math.max(0, Math.min(100, aspect.negative_rate))}%`;
    progress.append(progressFill);
    card.append(top, title, description, stats, progress);
    return card;
  });
  if (!cards.length) {
    addEmptyMessage(container, 'Import labeled feedback in the Decision center to see real aspect summaries.');
    return;
  }
  container.replaceChildren(...cards);
}

function renderOverview(report) {
  const patient = report.patient_feedback;
  const positiveRate = patient && Number.isFinite(patient.positive_rate)
    ? patient.positive_rate
    : patient && patient.total_reviews
      ? Math.round(patient.positive_count / patient.total_reviews * 1000) / 10
      : 0;
  document.getElementById('overview-patient-count').textContent =
    patient ? patient.total_reviews.toLocaleString() : '—';
  document.getElementById('overview-patient-positive').textContent =
    patient ? `${positiveRate}%` : '—';
  document.getElementById('overview-patient-negative').textContent =
    patient ? `${patient.negative_rate}%` : '—';

  const findings = patient.aspects.map((aspect) => ({
      ...aspect,
    }))
    .sort((left, right) =>
      right.negative_count - left.negative_count ||
      right.negative_rate - left.negative_rate
    )
    .slice(0, 5);
  const priorityList = document.getElementById('overview-priorities');
  if (findings.length) {
    priorityList.replaceChildren(...findings.map((finding) => {
      const item = document.createElement('div');
      item.className = 'decision-overview-item';
      const row = document.createElement('div');
      row.className = 'decision-overview-row';
      const title = document.createElement('strong');
      title.textContent = finding.name;
      const details = document.createElement('span');
      details.textContent =
        `${finding.negative_count} negative of ${finding.total_reviews} · ${finding.negative_rate}%`;
      row.append(title, details);
      const bar = document.createElement('div');
      bar.className = 'priority-bar';
      const fill = document.createElement('i');
      fill.style.width = `${Math.max(0, Math.min(100, finding.negative_rate))}%`;
      bar.append(fill);
      item.append(row, bar);
      return item;
    }));
  } else {
    const message = document.createElement('p');
    message.className = 'empty-state';
    message.textContent = 'Import labeled patient feedback in the Decision center to see real findings.';
    const importButton = document.createElement('button');
    importButton.className = 'button button-secondary';
    importButton.type = 'button';
    importButton.textContent = 'Import patient feedback';
    importButton.addEventListener('click', () => showPage('reviews'));
    priorityList.replaceChildren(message, importButton);
  }
}

function renderDecisionReport(report) {
  currentDecisionReport = report;
  predictionsCsv = report.predictions_csv || null;
  downloadPredictionsButton.hidden = !predictionsCsv;
  decisionReportPanel.hidden = false;
  const patient = report.patient_feedback;
  document.getElementById('decision-patient-total').textContent =
    patient.total_reviews.toLocaleString();
  document.getElementById('decision-patient-negative').textContent =
    formatFeedbackSummary(patient);

  renderPriorityList(patient);
  renderLanguageBreakdown(report);
  renderAspectCards(report);
  renderOverview(report);

  const limitations = document.getElementById('decision-limitations');
  limitations.replaceChildren(...report.limitations.map((limitation) => {
    const item = document.createElement('li');
    item.textContent = limitation;
    return item;
  }));
  const options = document.getElementById('decision-finding-options');
  const findings = patient.aspects.map((aspect) => `Patient experience: ${aspect.name}`);
  options.replaceChildren(...findings.map((finding) => {
    const option = document.createElement('option');
    option.value = finding;
    return option;
  }));
}

function formatFeedbackSummary(summary) {
  const quality = summary.data_quality;
  return `${summary.negative_count} negative (${summary.negative_rate}%) · ` +
    `${summary.positive_count} positive · ${summary.neutral_count} neutral · ` +
    `${quality.dropped_rows} incomplete skipped · ${quality.pii_redactions} contact details redacted`;
}

function isManagerAction(action) {
  return action &&
    typeof action.id === 'string' &&
    typeof action.focus === 'string' &&
    typeof action.description === 'string' &&
    typeof action.owner === 'string' &&
    typeof action.dueDate === 'string' &&
    ACTION_STATUSES.includes(action.status);
}

function persistManagerActions(nextActions) {
  if (!actionStorageAvailable) return false;
  try {
    localStorage.setItem(ACTION_STORAGE_KEY, JSON.stringify(nextActions));
  } catch (error) {
    actionStorageAvailable = false;
    setActionStorageStatus(`Could not save this action plan in browser storage: ${error.message}`, true);
    renderManagerActions();
    disableActionEditing();
    return false;
  }
  managerActions = nextActions;
  renderManagerActions();
  setActionStorageStatus('Action plan saved in this browser profile. Export a copy for sharing or backup.', false);
  return true;
}

function renderManagerActions() {
  managerActionRows.replaceChildren(...managerActions.map((action) => {
    const row = document.createElement('tr');
    [action.focus, action.description, action.owner, action.dueDate].forEach((value) => {
      const cell = document.createElement('td');
      cell.textContent = value;
      row.append(cell);
    });

    const statusCell = document.createElement('td');
    const statusSelect = document.createElement('select');
    statusSelect.className = 'action-status-select';
    statusSelect.setAttribute('aria-label', `Status for ${action.focus}`);
    ACTION_STATUSES.forEach((status) => {
      const option = document.createElement('option');
      option.value = status;
      option.textContent = status;
      statusSelect.append(option);
    });
    statusSelect.value = action.status;
    statusSelect.disabled = !actionStorageAvailable;
    statusSelect.addEventListener('change', () => {
      const updatedActions = managerActions.map((item) =>
        item.id === action.id ? { ...item, status: statusSelect.value } : item
      );
      persistManagerActions(updatedActions);
    });
    statusCell.append(statusSelect);
    row.append(statusCell);

    const removeCell = document.createElement('td');
    const removeButton = document.createElement('button');
    removeButton.className = 'action-remove-button';
    removeButton.type = 'button';
    removeButton.textContent = 'Remove';
    removeButton.disabled = !actionStorageAvailable;
    removeButton.addEventListener('click', () => {
      persistManagerActions(managerActions.filter((item) => item.id !== action.id));
    });
    removeCell.append(removeButton);
    row.append(removeCell);
    return row;
  }));
  actionEmptyState.hidden = managerActions.length > 0;
  exportActionPlanButton.disabled = !currentDecisionReport && managerActions.length === 0;
}

try {
  const savedActions = localStorage.getItem(ACTION_STORAGE_KEY);
  if (savedActions) {
    const parsedActions = JSON.parse(savedActions);
    if (!Array.isArray(parsedActions) || !parsedActions.every(isManagerAction)) {
      throw new Error('Saved action plan has an unsupported format.');
    }
    managerActions = parsedActions;
  }
  setActionStorageStatus('Action plan changes are saved in this browser profile.', false);
} catch (error) {
  actionStorageAvailable = false;
  setActionStorageStatus(`Could not load the saved action plan: ${error.message}`, true);
  disableActionEditing();
}
renderManagerActions();

managerActionForm.addEventListener('submit', (event) => {
  event.preventDefault();
  if (!actionStorageAvailable) return;
  const action = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    focus: document.getElementById('action-focus').value.trim(),
    description: document.getElementById('action-description').value.trim(),
    owner: document.getElementById('action-owner').value.trim(),
    dueDate: document.getElementById('action-due-date').value,
    status: 'Planned'
  };
  if (!isManagerAction(action)) {
    setActionStorageStatus('Complete the focus, action, owner, and target date before saving.', true);
    return;
  }
  if (persistManagerActions([...managerActions, action])) managerActionForm.reset();
});

analyzeDecisionsButton.addEventListener('click', async () => {
  const selectedFiles = Object.entries(decisionInputs)
    .filter(([, input]) => input.files.length)
    .map(([fieldName, input]) => [fieldName, input.files[0]]);
  if (!selectedFiles.length) {
    setDecisionStatus('Choose a patient feedback CSV.', true);
    return;
  }
  if (selectedFiles.some(([, file]) => !file.name.toLowerCase().endsWith('.csv'))) {
    setDecisionStatus('All decision evidence must be supplied as CSV files.', true);
    return;
  }
  const totalBytes = selectedFiles.reduce((sum, [, file]) => sum + file.size, 0);
  if (totalBytes > 10 * 1024 * 1024) {
    setDecisionStatus('The patient feedback CSV must be 10 MB or smaller.', true);
    return;
  }

  const mode = document.querySelector('input[name="decision-mode"]:checked')?.value;
  const predictMode = mode === 'predict';
  analyzeDecisionsButton.disabled = true;
  setDecisionStatus(
    predictMode
      ? 'Classifying the uploaded reviews with trained models…'
      : 'Analyzing uploaded evidence locally…',
    false
  );
  const formData = new FormData();
  selectedFiles.forEach(([fieldName, file]) => formData.append(fieldName, file));
  try {
    const endpoint = predictMode
      ? '/api/predict/bulk'
      : '/api/decisions/analyze';
    const response = await fetch(endpoint, {
      method: 'POST',
      body: formData
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Decision analysis failed.');
    renderDecisionReport(result);
    setDecisionStatus(
      predictMode
        ? 'Bulk classification complete. Verify model predictions and small samples before acting.'
        : 'Analysis complete. Findings are descriptive; review data quality and small samples before acting.',
      false
    );
    exportActionPlanButton.disabled = false;
  } catch (error) {
    setDecisionStatus(
      error instanceof TypeError
        ? 'Could not reach the local research server. Start it with python server.py and retry.'
        : error.message,
      true
    );
  } finally {
    analyzeDecisionsButton.disabled = false;
  }
});

downloadPredictionsButton.addEventListener('click', () => {
  if (!predictionsCsv) return;
  const blob = new Blob([predictionsCsv], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const download = document.createElement('a');
  download.href = url;
  download.download = 'medisenti-classified-patient-reviews.csv';
  download.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
});

exportActionPlanButton.addEventListener('click', () => {
  if (!currentDecisionReport && !managerActions.length) return;
  const report = {
    exported_at: new Date().toISOString(),
    decision_analysis: currentDecisionReport,
    manager_actions: managerActions
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const download = document.createElement('a');
  download.href = url;
  download.download = 'medisenti-decision-report.json';
  download.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
});

fetch('/api/health')
  .then((response) => {
    if (!response.ok) throw new Error('Local server unavailable.');
    return response.json();
  })
  .then((health) => {
    setPredictionAvailability(Boolean(health.trained));
    setUploadMessage('Local research server connected. Select a labeled CSV to begin.', false);
  })
  .catch(() => {
    setPredictionAvailability(false);
    setUploadMessage('Start the local service with python server.py, then open http://127.0.0.1:5000.', true);
  });

