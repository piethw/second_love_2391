// Address of the API. Use the local one while testing, the Cloud Run one when deployed.
const API_URL = "http://localhost:8000";
// const API_URL = "https://second-love-api-30785738818.europe-west1.run.app";


// Image types the API accepts (the same list as ALLOWED_CONTENT_TYPES in api/fast.py)
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
// After this many milliseconds the loading card says that the first request can take longer
// (the API needs about a minute to wake up after a pause)
const SLOW_HINT_MS = 8000;
// How long the Continue button waits for the gatekeeper before the questions start anyway
// (also long enough for a sleeping API to wake up)
const GATE_WAIT_MS = 20000;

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
  gatePromise = checkGate(file);   // runs in the background, Continue waits for it if needed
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
  resetQuestions();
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
  $("scan-img").src = preview.src;
  slowHint.classList.add("hidden");
  slowTimer = setTimeout(() => slowHint.classList.remove("hidden"), SLOW_HINT_MS);

  const formData = new FormData();
  formData.append("file", selectedFile);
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
 * @param {{label: string, probability_reuse: number, answers_used: boolean,
 *          answers_probability_reuse: (number|null)}} data - the JSON from /predict
 */
function showResult(data) {
  loading.classList.add("hidden");
  const percent = Math.round(data.probability_reuse * 100);
  const isReuse = data.label === "reuse";
  const bar = $("bar-fill");

  result.classList.toggle("result-recycle", !isReuse);
  $("result-thumb").src = preview.src;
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
  $("result-confidence").textContent = `Confidence for reuse: ${percent} %`;

  // Only shown when the answers were really used by the API
  const answersLine = $("result-answers");
  if (data.answers_used && data.answers_probability_reuse !== null) {
    answersLine.textContent = `Based on your answers alone: ${Math.round(data.answers_probability_reuse * 100)} %`;
    answersLine.classList.remove("hidden");
  } else {
    answersLine.classList.add("hidden");
  }

  // Reset the bar, show the card, then let the bar grow
  bar.style.width = "0";
  result.classList.remove("hidden", "fade-in");
  void result.offsetWidth; // restart the animation
  result.classList.add("fade-in");
  requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = `${percent}%`; }));
  $("result-title").focus();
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

/**
 * Continue button: the questions only start when the gatekeeper has no doubt.
 * - Still waiting for the gatekeeper: wait for the answer (at most GATE_WAIT_MS).
 * - Gatekeeper doubts the photo: show the hint and stop. A second click on
 *   "Continue anyway" starts the questions.
 * - No doubt, or the gatekeeper could not be reached: start the questions.
 */
async function onContinue() {
  if (gateDoubt) {          // second click, the person wants to go on anyway
    showQuestions();
    return;
  }
  continueBtn.disabled = true;
  continueBtn.textContent = "Checking your photo...";
  await Promise.race([gatePromise, new Promise((resolve) => setTimeout(resolve, GATE_WAIT_MS))]);
  continueBtn.disabled = false;
  if (gateDoubt) return;    // showGateDoubt has shown the hint and changed the buttons
  continueBtn.textContent = "Continue";
  showQuestions();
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
    const target = step === 3 ? $("q-summary-title") : qSteps.children[step].querySelector("legend");
    if (target) target.focus({ preventScroll: true });
  }
}

/** Leave the photo card and start the questions (called by the Continue button). */
function showQuestions() {
  $("q-thumb").src = preview.src;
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
  if (qState.step === 0) { backToPhoto(); return; }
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
