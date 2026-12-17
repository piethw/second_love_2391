// Address of the API. The page chooses it by itself: the local API when the page is opened on this
// computer (localhost), the Cloud Run API everywhere else. So nothing has to be changed before a commit.
const IS_LOCAL = ["localhost", "127.0.0.1"].includes(window.location.hostname);
const API_URL = IS_LOCAL
  ? "http://localhost:8000"
  : "https://second-love-api-30785738818.europe-west1.run.app";



// Image types the API accepts (the same list as ALLOWED_CONTENT_TYPES in api/fast.py)
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
// After this many milliseconds the loading card says that the first request can take longer
// (the API needs about a minute to wake up after a pause)
const SLOW_HINT_MS = 8000;
// How long the Continue button waits for the gatekeeper before the questions start anyway
// (also long enough for a sleeping API to wake up)
const GATE_WAIT_MS = 20000;

// The result is "reuse" from this score on. It must be the same number as DECISION_THRESHOLD in api/fast.py.
// It is only used to turn the score of the API into the percentage on the result card.
const DECISION_THRESHOLD = 0.6;

// Icons for the result card, as inline SVG so that no extra file has to be loaded
const ICONS = {
  reuse: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 21s-7-4.4-9.3-9A5.3 5.3 0 0 1 12 6.3 5.3 5.3 0 0 1 21.3 12C19 16.6 12 21 12 21z"/></svg>',
  recycle: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 4v5h-5"/></svg>',
};

// Short helper: find an element of the page by its id
const $ = (id) => document.getElementById(id);

// Elements of the page, looked up once at the start
const fileInput = $("file-input");
const drop = $("drop");
const uploadArea = $("upload-area");
const uploadCard = $("upload");
const previewWrap = $("preview-wrap");
const preview = $("preview");
const continueBtn = $("continue");
const removeBtn = $("remove");
const errorEl = $("error");
const loading = $("loading");
const slowHint = $("slow-hint");
const result = $("result");
const questions = $("questions");
const gateHint = $("gate-hint");
const uploadActions = $("upload-actions");   // holds the Continue and Remove buttons
const garmentTypeEl = $("garment-type");   // the box above the questions: which type of garment
const typeTagEl = $("type-tag");
const typeLabelEl = $("type-label");
const typeValueEl = $("type-value");
const typeChangeBtn = $("type-change");
const typeNotedEl = $("type-noted");
const typePickEl = $("type-pick");
const typeChipsEl = $("type-chips");
const typeCancelBtn = $("type-cancel");


// State of the page
let selectedFile = null;   // the photo the person has chosen (null = none yet)
let slowTimer = null;      // timer for the "first request can take longer" hint
let gateToken = 0;   // counts the chosen photos, so a late gatekeeper answer for an old photo is ignored
let gatePromise = Promise.resolve();   // finished as soon as the gatekeeper has answered (or failed)
let gateDoubt = false;                 // true if the gatekeeper says: this is not a single garment

/**
 * Show an error message under the photo.
 * @param {string} message - the text for the person
 */
function showError(message) {
  errorEl.textContent = message;
  errorEl.classList.remove("hidden");
}

/** Hide the error message. */
function clearError() {
  errorEl.classList.add("hidden");
}

/**
 * The picture the page shows after the background step: what the person chose.
 * Background removed = the garment without background (the preview they saw and accepted),
 * step skipped = the original photo. So the page never jumps back to the background they just removed.
 * @returns {string} the address of the picture
 */
function shownPhotoSrc() {
  return cutoutFile && previewUrl ? previewUrl : preview.src;
}

/**
 * Scroll to the top edge of a card, so the person sees the new step from its beginning
 * (the page would otherwise stay where the last button was). Without animation if the
 * person asked their device for less motion.
 * @param {HTMLElement} card - the card to bring into view
 */
function scrollToCard(card) {
  card.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
}

/**
 * Take a chosen photo: check its type, show the preview and ask the gatekeeper in the background.
 * @param {File} file - the photo from the file input or from drag and drop
 */
function setFile(file) {
  clearError();
  if (!file) return;
  if (!ALLOWED_TYPES.includes(file.type)) {
    showError("Please choose a JPEG, PNG or WebP image.");
    return;
  }
  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  uploadArea.classList.add("hidden");
  previewWrap.classList.remove("hidden");
  removeBtn.classList.remove("hidden");
  continueBtn.disabled = false;
  clearGateDoubt();
  clearGarmentType();
  gatePromise = checkGate(file);   // runs in the background, Continue waits for it if needed
  checkGarmentType(file, gateToken);
}

/** Go back to the start: forget the photo and the answers and show the upload card again. */
function resetAll() {
  selectedFile = null;
  fileInput.value = "";
  preview.removeAttribute("src");
  uploadArea.classList.remove("hidden");
  previewWrap.classList.add("hidden");
  removeBtn.classList.add("hidden");
  continueBtn.disabled = true;
  gateToken += 1;                 // ignore a gatekeeper answer that is still on its way
  clearGateDoubt();
  clearGarmentType();
  resetQuestions();
  resetCutout();
  cutoutCard.classList.add("hidden");

  questions.classList.add("hidden");
  result.classList.add("hidden");
  loading.classList.add("hidden");
  uploadCard.classList.remove("hidden");
  clearError();
}

/**
 * Send the photo (and the answers the person gave) to the API and show the result.
 * Shows the loading card while waiting. If something goes wrong, the upload card comes back
 * with an error message, and the photo and the answers are kept.
 */
async function analyse() {
  if (!selectedFile) return;
  clearError();
  uploadCard.classList.add("hidden");
  questions.classList.add("hidden");
  loading.classList.remove("hidden");
  scrollToCard(loading);   // show the loading card from its top edge
  $("scan-img").src = shownPhotoSrc();
  slowHint.classList.add("hidden");
  slowTimer = setTimeout(() => slowHint.classList.remove("hidden"), SLOW_HINT_MS);

  const formData = new FormData();
  formData.append("file", cutoutFile || selectedFile);   // the cutout, or the original photo if the step was skipped
  // Only answers the person really gave are sent ("not sure" counts as no answer)
  QUESTIONS.forEach((q) => {
    const value = answers[q.key];
    if (value && value !== "not_sure") formData.append(q.key, value);
  });

  try {
    const response = await fetch(`${API_URL}/predict`, { method: "POST", body: formData });
    if (response.status === 415) throw new Error("This file type is not supported.");
    if (response.status === 400) throw new Error("The file could not be read as an image.");
    if (!response.ok) throw new Error("The server had a problem. Please try again.");
    showResult(await response.json());
  } catch (error) {
    loading.classList.add("hidden");
    uploadCard.classList.remove("hidden");
    const offline = error instanceof TypeError;
    showError(offline ? "Could not reach the service. Please check your connection and try again." : error.message);
  } finally {
    clearTimeout(slowTimer);
  }
}

/**
 * Fill the result card with the answer of the API and show it.
 * The API has already combined the photo and the answers, so the page only shows its decision.
 * @param {{label: string, score: number}} data - the JSON from /predict
 */
function showResult(data) {
  loading.classList.add("hidden");
  const isReuse = data.label === "reuse";

  result.classList.toggle("result-recycle", !isReuse);
  $("result-thumb").src = shownPhotoSrc();
  // Say what was analysed, so the background step does not look pointless
  $("result-photo-note").textContent = cutoutFile
    ? "Analysed with the background removed."
    : "Analysed with your original photo.";
  $("result-icon").innerHTML = isReuse ? ICONS.reuse : ICONS.recycle;
  $("result-title").textContent = isReuse
    ? "This garment looks suitable for reuse"
    : "This garment is better off recycled";
  $("result-text").textContent = isReuse
    ? "It appears to be in good shape and ready for someone new to enjoy."
    : "It looks too worn to be passed on, but its fibres can still be put to good use.";
  $("result-suggestion").textContent = isReuse
    ? "Donate it, resell it or swap it with a friend."
    : "Take it to a textile recycling point near you.";

  // Confidence in the statement shown. The score of the API is rescaled, so that the decision
  // threshold counts as 50 %: below it the result is "recycle", from it on "reuse". The number
  // shown is always the confidence of the statement on the page, so it is never below 50 %.
  const confidenceEl = $("result-confidence");
  const barEl = $("bar-fill");
  let percent = null;
  if (typeof data.score === "number") {
    const rescaled = data.score <= DECISION_THRESHOLD
      ? data.score * 0.5 / DECISION_THRESHOLD
      : 0.5 + (data.score - DECISION_THRESHOLD) * 0.5 / (1 - DECISION_THRESHOLD);
    percent = Math.round((isReuse ? rescaled : 1 - rescaled) * 100);
    confidenceEl.textContent = `Confidence for ${isReuse ? "reuse" : "recycle"}: ${percent} %`;
    confidenceEl.classList.remove("hidden");
    barEl.parentElement.classList.remove("hidden");
    barEl.style.width = "0";   // the bar grows after the card is shown
  } else {                    // an older API without a score: show no number
    confidenceEl.classList.add("hidden");
    barEl.parentElement.classList.add("hidden");
  }
  // The result of the answers alone is not shown, it would contradict the one statement
  $("result-answers").classList.add("hidden");

  result.classList.remove("hidden", "fade-in");
  void result.offsetWidth; // restart the animation
  result.classList.add("fade-in");
  scrollToCard(result);   // show the whole result card from its top edge
  $("result-title").focus({ preventScroll: true });
  if (percent !== null) {
    requestAnimationFrame(() => requestAnimationFrame(() => { barEl.style.width = `${percent}%`; }));
  }
}



// Connect the buttons and the drop zone to the functions above
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragover"); });
drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("dragover");
  setFile(e.dataTransfer.files[0]);
});
removeBtn.addEventListener("click", resetAll);
$("again").addEventListener("click", resetAll);
continueBtn.addEventListener("click", onContinue);

// ---------- Gatekeeper: does the photo show one garment? ----------
/**
 * Ask the gatekeeper (POST /gate) whether the photo shows one garment, and show a hint if not.
 * This is only a hint. The person can always go on, so every problem here is ignored.
 * @param {File} file - the chosen photo
 */
async function checkGate(file) {
  gateToken += 1;
  const myToken = gateToken;
  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch(`${API_URL}/gate`, { method: "POST", body: formData });
    if (!response.ok) return;                 // e.g. an older API without /gate: no hint
    const data = await response.json();
    if (myToken !== gateToken) return;        // another photo was chosen in the meantime
    if (data.checked && !data.is_clothing) showGateDoubt();
  } catch (error) {
    // Network problem: no hint, nothing else to do
  }
}

/**
 * The gatekeeper doubts the photo: show the hint and offer the choice.
 * "Choose another photo" becomes the main button and moves to the first place.
 * "Continue anyway" stays possible, because the gatekeeper can be wrong.
 * The button is moved in the page itself (not only with CSS), so that the order
 * for keyboard and screen reader users matches what is shown.
 */
function showGateDoubt() {
  gateDoubt = true;
  uploadCard.classList.add("gate-doubt");   // the CSS makes the photo smaller
  gateHint.classList.remove("hidden");
  continueBtn.textContent = "Continue anyway";
  continueBtn.classList.add("secondary");
  removeBtn.textContent = "Choose another photo";
  removeBtn.classList.remove("secondary");
  uploadActions.prepend(removeBtn);
  // Bring the hint into the middle of the screen, so nobody has to scroll to find it
  requestAnimationFrame(() => {
    gateHint.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "center" });
  });
}

/** Back to the normal state: no doubt, no hint, normal buttons in their normal order. */
function clearGateDoubt() {
  gateDoubt = false;
  uploadCard.classList.remove("gate-doubt");
  gateHint.classList.add("hidden");
  continueBtn.textContent = "Continue";
  continueBtn.classList.remove("secondary");
  removeBtn.textContent = "Remove photo";
  removeBtn.classList.add("secondary");
  uploadActions.append(removeBtn);
}

// ---------- Garment type: "We think this is ..." ----------
let typeGuess = null;     // what the model guessed for this photo (null = no hint)
let typeOptions = [];     // all type names from the API, for "Not right? Change"
let typeChoice = null;    // the type the person chose instead (null = none)

/**
 * Ask the API (POST /garment_type) which type of garment the photo shows, and show the guess above the questions.
 * The API only names a type when it is sure enough (otherwise garment_type is null).
 * It is shown only if the photo check has no doubt. This is only a hint, so every problem is ignored.
 * @param {File} file - the chosen photo
 * @param {number} myToken - the photo counter at the time of the call, a late answer for an old photo is ignored
 */
async function checkGarmentType(file, myToken) {
  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch(`${API_URL}/garment_type`, { method: "POST", body: formData });
    if (!response.ok) return;                  // e.g. an older API without /garment_type: nothing shown
    const data = await response.json();
    await gatePromise;                         // wait for the photo check, so we know if it has doubts
    if (myToken !== gateToken || gateDoubt) return;
    if (data.checked && data.garment_type) {
      typeGuess = data.garment_type;
      typeOptions = Array.isArray(data.types) ? data.types : [data.garment_type];
      typeChoice = null;
      showGarmentType("guess");
    }
  } catch (error) {
    // Network problem: nothing shown
  }
}

/**
 * Show the garment type box.
 * @param {"guess"|"pick"|"chosen"} mode - the model's guess, the person picks, or the person's choice
 */
function showGarmentType(mode) {
  garmentTypeEl.classList.remove("hidden");
  typeTagEl.classList.toggle("hidden", mode === "pick");
  typePickEl.classList.toggle("hidden", mode !== "pick");
  typeNotedEl.classList.toggle("hidden", mode !== "chosen");
  if (mode === "pick") {
    const current = typeChoice || typeGuess;
    typeChipsEl.replaceChildren(...typeOptions.map((name) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "type-chip";
      chip.textContent = name;
      chip.setAttribute("aria-pressed", String(name === current));
      chip.addEventListener("click", () => chooseGarmentType(name));
      return chip;
    }));
    (typeChipsEl.querySelector('[aria-pressed="true"]') || typeChipsEl.firstElementChild)?.focus();
    return;
  }
  typeLabelEl.textContent = mode === "chosen" ? "You chose" : "We think the category is";
  typeValueEl.textContent = mode === "chosen" ? typeChoice : typeGuess;
}

/** The person picked a type from the list. */
function chooseGarmentType(name) {
  typeChoice = name;
  showGarmentType("chosen");
  typeChangeBtn.focus();
}

typeChangeBtn.addEventListener("click", () => showGarmentType("pick"));
typeCancelBtn.addEventListener("click", () => {
  showGarmentType(typeChoice ? "chosen" : "guess");
  typeChangeBtn.focus();
});

/** Hide the garment type box and forget the guess and the choice. */
function clearGarmentType() {
  garmentTypeEl.classList.add("hidden");
  typeGuess = null;
  typeChoice = null;
  typeOptions = [];
  typeChipsEl.replaceChildren();
}


/**
 * Continue button: the questions only start when the gatekeeper has no doubt.
 * - Still waiting for the gatekeeper: wait for the answer (at most GATE_WAIT_MS).
 * - Gatekeeper doubts the photo: show the hint and stop. A second click on
 *   "Continue anyway" starts the questions.
 * - No doubt, or the gatekeeper could not be reached: start the questions.
 */
async function onContinue() {
  if (gateDoubt) {          // second click, the person wants to go on anyway
    startCutout();
    return;
  }
  continueBtn.disabled = true;
  continueBtn.textContent = "Checking your photo...";
  await Promise.race([gatePromise, new Promise((resolve) => setTimeout(resolve, GATE_WAIT_MS))]);
  continueBtn.disabled = false;
  if (gateDoubt) return;    // showGateDoubt has shown the hint and changed the buttons
  continueBtn.textContent = "Continue";
  startCutout();
}

// ---------- Optional questions ----------
// The three questions. The values are exactly the ones the API accepts (any other value gives
// error 422). Each entry has: key = name of the API field, label = row on the tag,
// title and hint = text above the answers, tone = colour of the small garment on the rail,
// cloth = outline of that garment (SVG path), options = [value, text, small text].
const QUESTIONS = [
  {
    key: "condition", label: "Condition", title: "What's the overall condition?", hint: "",
    tone: "var(--green)",
    cloth: "M26 28h8q6 8 12 0h8l4 16-8 6 6 68H24l6-68-8-6z",
    options: [
      ["good", "Good", "Looks almost new"],
      ["fair", "Fair", "Some signs of wear"],
      ["poor", "Poor", "Clearly worn"],
      ["not_sure", "Not sure", ""],
    ],
  },
  {
    key: "pilling", label: "Pilling", title: "Is there pilling?",
    hint: "Pilling means small fluff balls on the fabric.",
    tone: "var(--accent)",
    cloth: "M26 28h28l4 90H44l-4-60-4 60H22z",
    options: [
      ["none", "None or hardly any", ""],
      ["a_little", "A little", ""],
      ["a_lot", "A lot", ""],
      ["not_sure", "Not sure", ""],
    ],
  },
  {
    key: "stains", label: "Stains", title: "Are there any stains?", hint: "",
    tone: "#D9C9A8",
    cloth: "M28 28l12 8 12-8 16 16-8 10-6-6v52H26V48l-6 6-8-10z",
    options: [
      ["none", "None", ""],
      ["minor", "Small stains", ""],
      ["major", "Large or many stains", ""],
      ["not_sure", "Not sure", ""],
    ],
  },
];

// Elements of the questions card
const qProgress = $("progress");
const qSteps = $("steps");
const qSummary = $("q-summary");
const qTag = $("tag");
const qBack = $("q-back");
const qNext = $("q-next");
const qSkip = $("q-skip");
const qNoted = $("noted");
const qCount = $("q-count");
// True if the person asked their device for less motion: then the garment does not swing
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let answers = {};   // question key -> chosen value
// step 0 to 2 = the questions, step 3 = the overview. status: pending, answered or skipped
let qState = { step: 0, status: ["pending", "pending", "pending"], fromSummary: false };

// Build one hanger for the progress rail and one fieldset for each question
QUESTIONS.forEach((q, i) => {
  const dot = document.createElement("li");
  dot.className = "q-dot";
  dot.style.setProperty("--tone", q.tone);
  dot.innerHTML = '<svg viewBox="0 0 80 130" aria-hidden="true">' +
    '<path class="hanger" d="M40 11 12 27h56z M40 11V9a4 4 0 1 0-4-4"/>' +
    `<path class="cloth" d="${q.cloth}"/></svg>`;
  qProgress.appendChild(dot);

  const fieldset = document.createElement("fieldset");
  fieldset.className = "q-step hidden";
  let html = `<legend tabindex="-1">${q.title}</legend>`;
  if (q.hint) html += `<p class="q-hint">${q.hint}</p>`;
  html += '<div class="choices">';
  q.options.forEach(([value, name, small]) => {
    html += `<label class="choice"><input type="radio" name="${q.key}" value="${value}">` +
      '<span class="mark" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M6 12.5l4 4 8-9"/></svg></span>' +
      `<span class="txt"><strong>${name}</strong>${small ? `<small>${small}</small>` : ""}</span></label>`;
  });
  html += "</div>";
  fieldset.innerHTML = html;
  qSteps.appendChild(fieldset);

  fieldset.addEventListener("change", (e) => {
    if (e.target.type !== "radio") return;
    answers[q.key] = e.target.value;
    setStatus(i, "answered", true);
    qNoted.textContent = e.target.value === "not_sure" ? "No problem, we'll leave this one out." : "Noted.";
    qNoted.classList.add("show");
    updateNav();
  });

  // One row on the tag for each question
  const row = document.createElement("div");
  row.className = "tag-row";
  row.innerHTML = `<dt>${q.label}</dt><dd id="sum-${q.key}">Not answered</dd>` +
    `<button type="button" class="q-edit" data-edit="${i}">Change` +
    `<span class="visually-hidden"> ${q.label.toLowerCase()}</span></button>`;
  qTag.appendChild(row);
});

// "Change" on the tag: jump back to that question, and return to the overview afterwards
qTag.addEventListener("click", (e) => {
  const button = e.target.closest(".q-edit");
  if (button) go(parseInt(button.getAttribute("data-edit"), 10), true, true);
});

/** Write the chosen answers into the rows of the tag ("Not answered" for the others). */
function renderSummary() {
  QUESTIONS.forEach((q) => {
    const option = q.options.find((o) => o[0] === answers[q.key]);
    const cell = $(`sum-${q.key}`);
    cell.textContent = option ? option[1] : "Not answered";
    cell.classList.toggle("empty", !option);
  });
}

/**
 * Remember what happened to a question and update the rail.
 * @param {number} i - number of the question (0 to 2)
 * @param {string} status - "answered" or "skipped"
 * @param {boolean} [swing] - let the small garment swing when it lands
 */
function setStatus(i, status, swing) {
  qState.status[i] = status;
  updateProgress();
  if (swing && !reduceMotion) {
    const dot = qProgress.children[i];
    dot.classList.remove("swing");
    void dot.offsetWidth;   // restart the animation
    dot.classList.add("swing");
  }
}

/** Set the classes on the three hooks (current, answered, skipped). The CSS draws the rest. */
function updateProgress() {
  Array.from(qProgress.children).forEach((dot, i) => {
    dot.classList.toggle("answered", qState.status[i] === "answered");
    dot.classList.toggle("skipped", qState.status[i] === "skipped");
    dot.classList.toggle("current", qState.step === i);
  });
}

/** Set the text of the Next button and show or hide Back and "Skip questions" for the current step. */
function updateNav() {
  const i = qState.step;
  qBack.classList.remove("hidden");   // on the first question it goes back to the photo
  if (i === 3) {
    qNext.textContent = "Analyse photo";
    qSkip.classList.add("hidden");
    return;
  }
  const answered = Boolean(answers[QUESTIONS[i].key]);
  qSkip.classList.remove("hidden");
  if (qState.fromSummary) qNext.textContent = "Done";
  else if (i < 2) qNext.textContent = answered ? "Next" : "Skip this question";
  else qNext.textContent = answered ? "Review" : "Skip and review";
}

/**
 * Show one step of the questions card.
 * @param {number} step - 0 to 2 = the questions, 3 = the overview (tag)
 * @param {boolean} fromSummary - true if the person came from the overview to change an answer
 * @param {boolean} focus - move the keyboard focus to the new question, so screen readers read it
 */
function go(step, fromSummary, focus) {
  qState.step = step;
  qState.fromSummary = Boolean(fromSummary);
  qNoted.classList.remove("show");
  Array.from(qSteps.children).forEach((el, i) => {
    const show = i === step;
    el.classList.toggle("hidden", !show);
    if (show) { el.classList.remove("enter"); void el.offsetWidth; el.classList.add("enter"); }
  });
  qSummary.classList.toggle("hidden", step !== 3);
  if (step === 3) {
    renderSummary();
    qSummary.classList.remove("enter");
    void qSummary.offsetWidth;
    qSummary.classList.add("enter");
  }
  qCount.textContent = step < 3
    ? `Question ${step + 1} of 3${qState.fromSummary ? " · changing" : ""}`
    : "Overview";
  qCount.classList.toggle("centered", step === 3);
  updateProgress();
  updateNav();
  if (focus) {   // move the focus, so screen readers announce the new question
    scrollToCard(questions);   // and show the card from its top edge, so the person does not land in the middle of it
    const target = step === 3 ? $("q-summary-title") : qSteps.children[step].querySelector("legend");
    if (target) target.focus({ preventScroll: true });
  }
}

/** Leave the photo card and start the questions (called by the Continue button). */
function showQuestions() {
  $("q-thumb").src = shownPhotoSrc();
  uploadCard.classList.add("hidden");
  questions.classList.remove("hidden");
  go(0, false, true);
}

/** Back from the first question to the photo card. The answers given so far are kept. */
function backToPhoto() {
  questions.classList.add("hidden");
  uploadCard.classList.remove("hidden");
}

/** Forget all answers and start again at the first question (used by resetAll). */
function resetQuestions() {
  answers = {};
  qState = { step: 0, status: ["pending", "pending", "pending"], fromSummary: false };
  qSteps.querySelectorAll('input[type="radio"]').forEach((radio) => { radio.checked = false; });
  go(0, false, false);
}

// Next: go to the following question. On the overview this button starts the analysis.
qNext.addEventListener("click", () => {
  if (qState.step === 3) { analyse(); return; }
  const i = qState.step;
  if (!answers[QUESTIONS[i].key]) setStatus(i, "skipped");
  if (qState.fromSummary) { go(3, false, true); return; }
  go(i + 1, false, true);
});

// Back: one step back. From the first question it leads back to the photo.
qBack.addEventListener("click", () => {
  if (qState.fromSummary) { go(3, false, true); return; }
  if (qState.step === 3) { go(2, false, true); return; }
  if (qState.step === 0) { backFromQuestions(); return; }
  go(qState.step - 1, false, true);
});

// "Skip questions" goes straight to the analysis, answers already given are kept
qSkip.addEventListener("click", () => {
  QUESTIONS.forEach((q, i) => {
    if (!answers[q.key] && qState.status[i] === "pending") qState.status[i] = "skipped";
  });
  updateProgress();
  analyse();
});

// Start state of the questions card (hidden until the person presses Continue)
go(0, false, false);

// ---------- Optional step: remove the background with one click ----------
// The person clicks "Click to remove background". The photo is sent to the API (POST /cutout), which finds
// the garment on its own and returns a preview with a see-through background. The board shows it on a
// checkerboard, as in Canva. "Use this photo" asks for the final image (the garment on a black background,
// cut to the garment, because that is what the models were trained with) and uses it for the analysis
// instead of the original photo. The gatekeeper has already looked at the original photo.

// Elements of the step
const cutoutCard = $("cutout");
const boardEl = $("board");
const boardPhoto = $("board-photo");
const boardResult = $("board-result");
const cutoutStatus = $("cutout-status");
const cutoutRemove = $("cutout-remove");
const cutoutRemoveLabel = $("cutout-remove-label");     // the text of the button (the sparkle icon stays)
const cutoutUse = $("cutout-use");
const cutoutOriginal = $("cutout-original");

// State of the step
let cutoutRequest = null;     // AbortController of the request that is running
let previewUrl = null;        // address of the preview image (a blob), so it can be released
let cutoutSlowTimer = null;         // shows a hint when the first request takes long (the server wakes up)
let cutoutFile = null;        // the final cutout for the analysis (null = use the original photo)
let cutoutMissing = false;    // true if the API has no /cutout (an older version): the step is skipped

/** Show a short status text under the photo. */
function setCutoutStatus(text) {
  cutoutStatus.textContent = text;
}

/**
 * Show the right buttons: before the cutout "Click to remove background", afterwards "Use this photo"
 * (and a link to go back to the original photo).
 * @param {boolean} done - true if the preview of the cutout is shown
 */
function showCutoutButtons(done) {
  cutoutRemove.classList.toggle("hidden", done);
  cutoutUse.classList.toggle("hidden", !done);
  cutoutOriginal.classList.toggle("hidden", !done);
}

/**
 * Ask the API for a cutout.
 * @param {boolean} crop - true = the final image (cut to the garment, black background, square),
 *     false = a preview in the same frame as the photo, with a see-through background
 * @param {AbortSignal} [signal] - lets "back" or "skip" cancel the request
 * @returns {Promise<Blob>} the PNG image
 */
async function fetchCutout(crop, signal) {
  const formData = new FormData();
  formData.append("file", selectedFile);
  formData.append("crop", crop ? "true" : "false");
  formData.append("transparent", crop ? "false" : "true");
  const response = await fetch(`${API_URL}/cutout`, { method: "POST", body: formData, signal });
  if (response.status === 404) {                           // an older API without /cutout
    const error = new Error("The API has no cutout.");
    error.code = "missing";
    throw error;
  }
  if (response.status === 422) {                           // no garment found
    const error = new Error("No garment was found.");
    error.code = "garment";
    throw error;
  }
  if (!response.ok) throw new Error("The server had a problem.");
  return response.blob();
}

/** Show the preview image on top of the photo (or remove it when there is none). */
function showPreview(blob) {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  boardEl.classList.toggle("has-preview", Boolean(blob));   // the checkerboard shows behind the garment
  if (!blob) {
    boardResult.classList.add("hidden");
    boardResult.removeAttribute("src");
    return;
  }
  previewUrl = URL.createObjectURL(blob);
  boardResult.src = previewUrl;
  boardResult.classList.remove("hidden");
}

/** Stop a running request and the "this takes long" hint, and give the buttons their normal look back. */
function stopCutoutWork() {
  clearTimeout(cutoutSlowTimer);
  if (cutoutRequest) cutoutRequest.abort();
  cutoutRequest = null;
  boardEl.classList.remove("working");
  cutoutRemove.removeAttribute("aria-busy");
  cutoutRemoveLabel.textContent = "Remove background";
  cutoutUse.removeAttribute("aria-busy");
}

/** "Click to remove background": ask the API for the preview and show it on the checkerboard. */
async function removeBackground() {
  if (cutoutRemove.getAttribute("aria-busy") === "true") return;   // a request is already running
  stopCutoutWork();
  const controller = new AbortController();
  cutoutRequest = controller;
  cutoutRemove.setAttribute("aria-busy", "true");          // busy, but keeps its normal colours (readable text)
  cutoutRemoveLabel.textContent = "Removing the background...";
  boardEl.classList.add("working");
  setCutoutStatus("");
  // The first request after a break can take up to a minute (the server wakes up): say so
  cutoutSlowTimer = setTimeout(() => setCutoutStatus("This can take a moment the first time. Thank you for waiting."), 6000);
  try {
    const blob = await fetchCutout(false, controller.signal);
    showPreview(blob);
    showCutoutButtons(true);
    setCutoutStatus("Looks good? Then use this photo.");
  } catch (error) {
    if (error.name === "AbortError") return;               // cancelled by "back" or "skip"
    handleCutoutError(error);
  } finally {
    if (cutoutRequest === controller) stopCutoutWork();
  }
}

/** Show a friendly message for a problem with the cutout. */
function handleCutoutError(error) {
  if (error.code === "missing") {                          // an older API: go on without this step
    cutoutMissing = true;
    leaveCutout(null);
  } else if (error.code === "garment") {
    setCutoutStatus("We could not find the garment in this photo. You can skip this step.");
  } else if (error instanceof TypeError) {
    setCutoutStatus("Could not reach the service. Please check your connection.");
  } else {
    setCutoutStatus("The background could not be removed. You can try again or skip this step.");
  }
}

/** Back to the original photo: remove the preview, the person can click again. */
function showOriginal() {
  stopCutoutWork();
  showPreview(null);
  showCutoutButtons(false);
  setCutoutStatus("");
}

/** Forget everything about this step (used when the whole page starts again). */
function resetCutout() {
  showOriginal();
  cutoutFile = null;
  boardPhoto.removeAttribute("src");
}

/** Show this step (called after the photo check). If the API has no /cutout, go straight on. */
function startCutout() {
  if (cutoutMissing) {
    showQuestions();
    return;
  }
  uploadCard.classList.add("hidden");
  cutoutCard.classList.remove("hidden");
  if (boardPhoto.getAttribute("src") !== preview.src) {    // a new photo: start with a clean board
    showOriginal();
    cutoutFile = null;
    boardPhoto.src = preview.src;
  }
  cutoutCard.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  $("cutout-title").focus({ preventScroll: true });
}

/**
 * Leave this step and go on to the questions.
 * @param {File|null} file - the cutout for the analysis, or null to use the original photo
 */
function leaveCutout(file) {
  stopCutoutWork();
  cutoutFile = file;
  cutoutCard.classList.add("hidden");
  showQuestions();
}

/** Back from the first question: show this step again (with the preview, if there was one). */
function backFromQuestions() {
  questions.classList.add("hidden");
  if (cutoutMissing) uploadCard.classList.remove("hidden");
  else startCutout();
}

/** "Use this photo": ask the API for the final image (black background) and go on with it. */
async function useCutout() {
  if (cutoutUse.getAttribute("aria-busy") === "true") return;      // already running
  stopCutoutWork();
  cutoutUse.setAttribute("aria-busy", "true");
  setCutoutStatus("Preparing your garment...");
  try {
    const blob = await fetchCutout(true);
    leaveCutout(new File([blob], "cutout.png", { type: "image/png" }));
  } catch (error) {
    handleCutoutError(error);
  } finally {
    cutoutUse.removeAttribute("aria-busy");
  }
}

cutoutRemove.addEventListener("click", removeBackground);
cutoutUse.addEventListener("click", useCutout);
cutoutOriginal.addEventListener("click", showOriginal);

// Go back to the photo, or skip the step (the original photo is used then)
$("cutout-back").addEventListener("click", () => {
  stopCutoutWork();
  cutoutCard.classList.add("hidden");
  backToPhoto();
});
$("cutout-skip").addEventListener("click", () => leaveCutout(null));

// ---------- Clothes rail ----------
// Clone the garment set so the rail never shows a gap, even on wide screens.
const railTrack = document.querySelector(".rail-track");
if (railTrack) {
  const firstSet = railTrack.firstElementChild;
  const setWidth = firstSet.offsetWidth;
  const copies = Math.ceil(window.screen.width / setWidth) + 1;

  for (let i = 0; i < copies; i++) {
    railTrack.appendChild(firstSet.cloneNode(true));
  }

  // Move by exactly one set width, at about 40 pixels per second
  railTrack.style.setProperty("--shift", `-${setWidth}px`);
  railTrack.style.setProperty("--duration", `${setWidth / 40}s`);
  railTrack.classList.add("is-running");
}
