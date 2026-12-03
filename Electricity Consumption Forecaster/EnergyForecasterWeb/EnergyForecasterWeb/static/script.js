
const predictButton = document.getElementById('predict');
const statusBox = document.getElementById('status');
const resultsBox = document.getElementById('results');
const bestResultBox = document.getElementById('bestResult');
const modelCardsBox = document.getElementById('modelCards');

function getHistory() {
  const cards = Array.from(document.querySelectorAll('.day-card'));

  return cards.map(card => ({
    total_kwh: card.querySelector('.total').value.trim() === ''
      ? NaN : Number(card.querySelector('.total').value),

    peak_kwh: card.querySelector('.peak').value.trim() === ''
      ? NaN : Number(card.querySelector('.peak').value),

    temperature: card.querySelector('.temp').value.trim() === ''
      ? NaN : Number(card.querySelector('.temp').value)
  }));
}

function checkInputs(history) {
  const familyInput = document.getElementById('family').value.trim();
  const family = Number(familyInput);

  if (familyInput === '' || !Number.isInteger(family) || family < 1 || family > 30) {
    throw new Error('Please enter a valid number of family members (1–30).');
  }

  history.forEach((day, i) => {

    if (![day.total_kwh, day.peak_kwh, day.temperature].every(Number.isFinite)) {
      throw new Error(`Please complete all fields for Day ${i + 1}.`);
    }

    if (day.total_kwh <= 0 || day.total_kwh > 20) {
      throw new Error(`Day ${i + 1}: total usage must be between 0.01 and 20 kWh.`);
    }

    if (day.peak_kwh < 0 || day.peak_kwh > day.total_kwh) {
      throw new Error(`Day ${i + 1}: peak usage cannot exceed total usage.`);
    }

    if (day.temperature < -20 || day.temperature > 60) {
      throw new Error(`Day ${i + 1}: temperature must be between -20°C and 60°C.`);
    }
  });
}

function renderResults(data) {
  const bestName = data.best_model;
  const bestKwh = data.best_prediction;
  const bestMetric = data.validation_metrics[bestName];

  bestResultBox.innerHTML = `
    <div class="small">Best-performing model based on validation RMSE</div>
    <div class="big">${bestKwh.toFixed(2)} kWh</div>
    <div class="model-name">${bestName}</div>
    <div class="metric-row" style="border-color:#ffffff35">
      <span>Validation MAE <b>${bestMetric.MAE.toFixed(2)} kWh</b></span>
      <span>RMSE <b>${bestMetric.RMSE.toFixed(2)} kWh</b></span>
    </div>
  `;

  const names = Object.keys(data.predictions);

  modelCardsBox.innerHTML = names.map(name => {
    const metric = data.validation_metrics[name];

    return `
      <div class="model-card">
        <h3>${name}</h3>
        <div class="value">
          ${data.predictions[name].toFixed(2)}
          <span class="unit">kWh</span>
        </div>
        <div class="metric-row">
          <span>Validation MAE</span>
          <b>${metric.MAE.toFixed(2)}</b>
        </div>
        <div class="metric-row">
          <span>Validation RMSE</span>
          <b>${metric.RMSE.toFixed(2)}</b>
        </div>
        <div class="metric-row">
          <span>Validation R²</span>
          <b>${metric.R2.toFixed(3)}</b>
        </div>
      </div>
    `;
  }).join('');

  resultsBox.classList.remove('hidden');
  resultsBox.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

predictButton.addEventListener('click', async () => {

  statusBox.textContent = '';
  resultsBox.classList.add('hidden');

  try {
    const history = getHistory();

    checkInputs(history);

    const payload = {
      household_size: Number(document.getElementById('family').value),
      has_ac: document.getElementById('ac').value,
      model: document.getElementById('model').value,
      history: history
    };

    predictButton.disabled = true;
    predictButton.textContent = 'Calculating predictions…';

    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(payload)
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || 'Prediction request failed.');
    }

    renderResults(data);

  } catch (error) {
    statusBox.textContent = error.message;

  } finally {
    predictButton.disabled = false;
    predictButton.innerHTML = `Predict Tomorrow's Consumption <span>→</span>`;
  }
});
