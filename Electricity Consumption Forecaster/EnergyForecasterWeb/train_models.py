import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from pathlib import Path

BASE = Path(__file__).parent
CSV_PATH = BASE / 'household_energy_consumption.csv'
TARGET = 'Energy_Consumption_kWh'
PEAK = 'Peak_Hours_Usage_kWh'
TEMP = 'Avg_Temperature_C'
FEATURES = [
    'Household_Size','ac_flag','size_x_ac',
    'energy_lag1','energy_lag2','energy_lag3','energy_roll_mean_3','energy_roll_std_3',
    'energy_diff_lag1_lag2','energy_expanding_mean',
    'peak_lag1','peak_roll_mean_3','peak_share_lag1',
    'temp_lag1','temp_roll_mean_3','ac_x_temp_lag1'
]


def make_training_table(raw):
    data = raw.copy()
    data['Date'] = pd.to_datetime(data['Date'], format='%Y-%m-%d', errors='coerce')
    data['ac_flag'] = (data['Has_AC'].str.lower() == 'yes').astype(int)
    data = data.sort_values(['Household_ID','Date']).reset_index(drop=True)
    # Exclude partial 8-Apr date as the source notebook does.
    counts = data.groupby('Date')['Household_ID'].nunique()
    complete_dates = counts[counts == data['Household_ID'].nunique()].index
    data = data[data['Date'].isin(complete_dates)].copy()
    g = data.groupby('Household_ID', sort=False)
    for lag in (1,2,3):
        data[f'energy_lag{lag}'] = g[TARGET].shift(lag)
    eprev = data[['energy_lag1','energy_lag2','energy_lag3']]
    data['energy_roll_mean_3'] = eprev.mean(axis=1).where(eprev.notna().sum(axis=1)>=2)
    data['energy_roll_std_3'] = eprev.std(axis=1,ddof=1).where(eprev.notna().sum(axis=1)>=2)
    data['energy_diff_lag1_lag2'] = data['energy_lag1'] - data['energy_lag2']
    data['energy_expanding_mean'] = eprev.mean(axis=1) # deployment has 3-day history; use same 3-day proxy
    data['peak_lag1'] = g[PEAK].shift(1)
    pprev = pd.concat([g[PEAK].shift(k) for k in (1,2,3)], axis=1)
    data['peak_roll_mean_3'] = pprev.mean(axis=1).where(pprev.notna().sum(axis=1)>=2)
    data['peak_share_lag1'] = data['peak_lag1'] / data['energy_lag1']
    data['temp_lag1'] = g[TEMP].shift(1)
    tprev = pd.concat([g[TEMP].shift(k) for k in (1,2,3)], axis=1)
    data['temp_roll_mean_3'] = tprev.mean(axis=1).where(tprev.notna().sum(axis=1)>=2)
    data['ac_x_temp_lag1'] = data['ac_flag'] * data['temp_lag1']
    data['size_x_ac'] = data['Household_Size'] * data['ac_flag']
    data = data.dropna(subset=FEATURES + [TARGET]).copy()
    return data


def main():
    df = pd.read_csv(CSV_PATH)
    table = make_training_table(df)
    # Use last available complete target date for a chronological validation check.
    dates = sorted(table['Date'].unique())
    validation_date = dates[-1]
    train = table[table['Date'] < validation_date]
    val = table[table['Date'] == validation_date]
    model_specs = {
        'Decision Tree': (DecisionTreeRegressor(random_state=42), [
            {'max_depth':6,'min_samples_leaf':10,'min_samples_split':20},
            {'max_depth':None,'min_samples_leaf':30,'min_samples_split':20},
        ]),
        'Random Forest': (RandomForestRegressor(n_estimators=60,random_state=42,n_jobs=-1), [
            {'max_depth':8,'min_samples_leaf':10,'max_features':0.8},
            {'max_depth':None,'min_samples_leaf':30,'max_features':0.8},
        ]),
        'Gradient Boosting': (GradientBoostingRegressor(random_state=42,loss='squared_error'), [
            {'n_estimators':80,'learning_rate':0.05,'max_depth':2,'subsample':0.8},
            {'n_estimators':120,'learning_rate':0.05,'max_depth':3,'subsample':0.8},
        ])
    }
    tuned = {}
    val_metrics = {}
    for name,(base,choices) in model_specs.items():
        best_rmse = float('inf'); best_params=None; best_pred=None
        for params in choices:
            model=base.set_params(**params)
            model.fit(train[FEATURES],train[TARGET])
            pred=model.predict(val[FEATURES])
            rmse=np.sqrt(mean_squared_error(val[TARGET],pred))
            if rmse<best_rmse:
                best_rmse=rmse; best_params=params; best_pred=pred
        tuned[name]=best_params
        val_metrics[name]={'MAE':float(mean_absolute_error(val[TARGET],best_pred)), 'RMSE':float(best_rmse), 'R2':float(r2_score(val[TARGET],best_pred))}
    # Refit chosen parameter configurations on all available eligible rows for the live demo.
    deployed={}
    for name,(base,_) in model_specs.items():
        m=base.set_params(**tuned[name]).fit(table[FEATURES],table[TARGET])
        deployed[name]=m
    best_model=min(val_metrics,key=lambda n: val_metrics[n]['RMSE'])
    bundle={'models':deployed,'features':FEATURES,'tuned_params':tuned,'validation_metrics':val_metrics,
            'best_model':best_model,'training_rows':int(len(table)),'training_households':int(table['Household_ID'].nunique()),
            'training_dates':[str(d.date()) for d in sorted(table['Date'].unique())],
            'feature_note':'No same-day target features; only the 3 input history days are used for lags and rolling values.'}
    joblib.dump(bundle,BASE/'models.joblib')
    print('Training table:',table.shape)
    print('Tuning validation date:',validation_date.date(), 'validation rows:',len(val))
    print('Best model:',best_model)
    print('Validation metrics:',val_metrics)
    print('Models saved:',BASE/'models.joblib')
if __name__=='__main__': main()
