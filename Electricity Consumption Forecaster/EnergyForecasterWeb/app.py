from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
from pathlib import Path

BASE = Path(__file__).parent
bundle = joblib.load(BASE / 'models.joblib')
models = bundle['models']
FEATURES = bundle['features']
app = Flask(__name__)


def build_features(payload):
    household_size = int(payload.get('household_size', 0))
    has_ac = payload.get('has_ac')
    history = payload.get('history')
    if not isinstance(history, list) or len(history) != 3:
        raise ValueError('Please provide exactly three days of history.')
    if household_size < 1 or household_size > 30:
        raise ValueError('Family members must be between 1 and 30.')
    if has_ac not in (True, False, 'Yes', 'No'):
        raise ValueError('AC status must be Yes or No.')
    ac_flag = 1 if has_ac in (True, 'Yes') else 0
    # Form displays most recent first: history[0] is lag-1.
    energy = [float(x['total_kwh']) for x in history]
    peak = [float(x['peak_kwh']) for x in history]
    temp = [float(x['temperature']) for x in history]
    for day in history:
        if not all(k in day for k in ('total_kwh','peak_kwh','temperature')):
            raise ValueError('Each day needs total, peak-hours and temperature values.')
        total=float(day['total_kwh']); peakval=float(day['peak_kwh']); t=float(day['temperature'])
        if not np.isfinite([total,peakval,t]).all():
            raise ValueError('Inputs must be valid numbers.')
        if total <= 0 or total > 20:
            raise ValueError('Daily total electricity must be greater than 0 and at most 20 kWh.')
        if peakval < 0 or peakval > total:
            raise ValueError('Peak-hours usage must be between 0 and the total electricity used that day.')
        if t < -20 or t > 60:
            raise ValueError('Temperature must be between -20°C and 60°C.')
    e1,e2,e3=energy
    p1,p2,p3=peak
    t1,t2,t3=temp
    feat={
        'Household_Size':household_size,'ac_flag':ac_flag,'size_x_ac':household_size*ac_flag,
        'energy_lag1':e1,'energy_lag2':e2,'energy_lag3':e3,
        'energy_roll_mean_3':float(np.mean(energy),'float64'),
        'energy_roll_std_3':float(np.std(energy,ddof=1)),
        'energy_diff_lag1_lag2':e1-e2,
        # Three-day history is the only history supplied by the UI, so use it as the expanding-mean proxy.
        'energy_expanding_mean':float(np.mean(energy)),
        'peak_lag1':p1,'peak_roll_mean_3':float(np.mean(peak)),
        'peak_share_lag1':p1/e1,
        'temp_lag1':t1,'temp_roll_mean_3':float(np.mean(temp)),
        'ac_x_temp_lag1':ac_flag*t1
    }
    return {k:feat[k] for k in FEATURES}


@app.route('/')
def home():
    return render_template('index.html', model_names=list(models.keys()), best_model=bundle['best_model'], metrics=bundle['validation_metrics'])


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        payload=request.get_json(force=True)
        features=build_features(payload)
        x=np.array([[features[k] for k in FEATURES]],dtype=float)
        model_choice=payload.get('model','All Models')
        if model_choice not in ('All Models', *models.keys()):
            return jsonify({'error':'Please select a valid model.'}),400
        selected=models if model_choice=='All Models' else {model_choice:models[model_choice]}
        predictions={name:round(float(model.predict(x)[0]),2) for name,model in selected.items()}
        best=bundle['best_model']
        best_prediction=predictions.get(best)
        if best_prediction is None:
            best_prediction=round(float(models[best].predict(x)[0]),2)
        return jsonify({'predictions':predictions,'best_model':best,'best_prediction':best_prediction,
                      'validation_metrics':bundle['validation_metrics'],'training_rows':bundle['training_rows'],
                      'features_used':FEATURES})
    except (ValueError,TypeError,KeyError) as exc:
        return jsonify({'error':str(exc)}),400

if __name__ == '__main__':
    print('Model winner on validation:',bundle['best_model'])
    app.run(debug=True, host='127.0.0.1', port=5000)
