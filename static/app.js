const form = document.querySelector("#prediction-form");
const message = document.querySelector("#message");
const priceValue = document.querySelector("#price-value");
const rangeValue = document.querySelector("#range-value");
const historyList = document.querySelector("#history-list");
const sampleButton = document.querySelector("#sample-button");

const samples = [
  {
    present_price: "8.5",
    kms_driven: "45000",
    owner: "0",
    model_year: "2018",
    fuel_type: "Petrol",
    seller_type: "Dealer",
    transmission: "Manual",
  },
  {
    present_price: "12.9",
    kms_driven: "38000",
    owner: "0",
    model_year: "2020",
    fuel_type: "Diesel",
    seller_type: "Dealer",
    transmission: "Automatic",
  },
  {
    present_price: "5.2",
    kms_driven: "62000",
    owner: "1",
    model_year: "2016",
    fuel_type: "CNG",
    seller_type: "Individual",
    transmission: "Manual",
  },
];

let sampleIndex = 0;

function formatNumber(value, digits = 2) {
  return Number(value).toLocaleString("en-IN", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function formPayload() {
  const data = new FormData(form);
  return Object.fromEntries(data.entries());
}

function fillForm(values) {
  Object.entries(values).forEach(([name, value]) => {
    const field = form.elements[name];
    if (field) {
      field.value = value;
    }
  });
}

function setMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

async function loadMetadata() {
  const response = await fetch("/api/metadata");
  const data = await response.json();
  document.querySelector("#metric-r2").textContent = data.metrics.r2.toFixed(3);
  document.querySelector("#metric-mae").textContent = `${data.metrics.mae.toFixed(2)} L`;
  document.querySelector("#metric-rows").textContent = data.dataset.rows_after_cleaning;
  document.querySelector("#db-state").textContent = data.supabase_configured ? "Supabase" : "Local";
  document.querySelector("#model-year").max = data.dataset.current_year;
}

async function loadHistory() {
  const response = await fetch("/api/history");
  const data = await response.json();
  const items = data.items || [];

  if (!items.length) {
    historyList.innerHTML = '<p class="muted">No predictions yet.</p>';
    return;
  }

  historyList.innerHTML = items
    .map((item) => {
      const inputs = item.inputs || {};
      const price = item.prediction_price ?? item.selling_price ?? 0;
      const label = `${inputs.model_year || "--"} ${inputs.fuel_type || "car"}`;
      return `
        <div class="history-item">
          <span>${label}<br><span class="muted">${inputs.kms_driven || 0} km</span></span>
          <strong>${formatNumber(price)} L</strong>
        </div>
      `;
    })
    .join("");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = form.querySelector("button[type='submit']");
  button.disabled = true;
  setMessage("Calculating resale estimate...");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(formPayload()),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    priceValue.textContent = formatNumber(data.prediction.selling_price);
    rangeValue.textContent = `${formatNumber(data.prediction.lower_estimate)} - ${formatNumber(
      data.prediction.upper_estimate
    )} lakh INR`;
    setMessage(data.warning || "Prediction ready.");
    await loadHistory();
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    button.disabled = false;
  }
});

sampleButton.addEventListener("click", () => {
  sampleIndex = (sampleIndex + 1) % samples.length;
  fillForm(samples[sampleIndex]);
  setMessage("Sample values loaded.");
});

loadMetadata()
  .then(loadHistory)
  .catch((error) => setMessage(error.message, true));
