// Address of the API. Use the local one while testing, the Cloud Run one when deployed.
// const API_URL = "http://localhost:8000";
const API_URL = "https://second-love-api-30785738818.europe-west1.run.app";

const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const SLOW_HINT_MS = 8000;

const ICONS = {
  reuse: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 21s-7-4.4-9.3-9A5.3 5.3 0 0 1 12 6.3 5.3 5.3 0 0 1 21.3 12C19 16.6 12 21 12 21z"/></svg>',
  recycle: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 4v5h-5"/></svg>',
};

const $ = (id) => document.getElementById(id);

const fileInput = $("file-input");
const drop = $("drop");
const uploadArea = $("upload-area");
const uploadCard = $("upload");
const previewWrap = $("preview-wrap");
const preview = $("preview");
const analyseBtn = $("analyse");
const removeBtn = $("remove");
const errorEl = $("error");
const loading = $("loading");
const slowHint = $("slow-hint");
const result = $("result");

let selectedFile = null;
let slowTimer = null;

function showError(message) {
  errorEl.textContent = message;
  errorEl.classList.remove("hidden");
}

function clearError() {
  errorEl.classList.add("hidden");
}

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
  analyseBtn.disabled = false;
}

function resetAll() {
  selectedFile = null;
  fileInput.value = "";
  preview.removeAttribute("src");
  uploadArea.classList.remove("hidden");
  previewWrap.classList.add("hidden");
  removeBtn.classList.add("hidden");
  analyseBtn.disabled = true;
  result.classList.add("hidden");
  loading.classList.add("hidden");
  uploadCard.classList.remove("hidden");
  clearError();
}

async function analyse() {
  if (!selectedFile) return;
  clearError();
  uploadCard.classList.add("hidden");
  loading.classList.remove("hidden");
  $("scan-img").src = preview.src;
  slowHint.classList.add("hidden");
  slowTimer = setTimeout(() => slowHint.classList.remove("hidden"), SLOW_HINT_MS);

  const formData = new FormData();
  formData.append("file", selectedFile);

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

  // Reset the bar, show the card, then let the bar grow
  bar.style.width = "0";
  result.classList.remove("hidden", "fade-in");
  void result.offsetWidth; // restart the animation
  result.classList.add("fade-in");
  requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = `${percent}%`; }));
  $("result-title").focus();
}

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
analyseBtn.addEventListener("click", analyse);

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
