import numpy as np
from scipy.optimize import curve_fit
from scipy.interpolate import make_smoothing_spline
import pandas as pd

def double_exp(x, a1, k1, a2, k2, c):
  return a1 * np.exp(-k1 * x) + a2 * np.exp(-k2 * x) + c

def single_exp(x, a1, k1, c):
    return a1 * np.exp(-k1 * x) + c

def preprocess(df):
    df.columns = ['current']
    time = np.linspace(0, 15, len(df))
    df['time'] = time
    df = df[['time', 'current']]
    df['current_pA'] = df['current']*1e12
    return df

def load_current_data(file_name = ''):
   df = pd.read_excel(file_name, header=None)
   df = preprocess(df)
   return df

def load_time_ranges(file_name = ''):
   df = pd.read_excel(file_name)
   df.columns = ['low', 'high', 'notes']
   return df

def subset_by_range(df : pd.DataFrame, range_sec=(0,1)) -> pd.DataFrame:
    plt_df = df[df['time'] >= range_sec[0]]
    plt_df = plt_df[plt_df['time'] < range_sec[1]]
    return plt_df

def get_calculated_range_df(df_current: pd.DataFrame, range_sec=(0,1), threshold = 1e-4, buffer=10) -> pd.DataFrame:
    df = subset_by_range(df=df_current, range_sec=range_sec)
    min_index = df['current_pA'].idxmin()
    spl = make_smoothing_spline(df[min_index:min_index+200]['time'], df['current_pA'][min_index:min_index+200], lam=None)
    smoothed = np.array(spl(df['time'][min_index:min_index+200]))
    dy_dt = np.diff(smoothed)/np.diff(df['time'][min_index:min_index+200])
    for i, x in enumerate(dy_dt):
        if x < threshold:
            break

    return df[min_index:min_index+i+buffer]

def get_double_exp_p0_vals(calc_range_df : pd.DataFrame):
    vars = {}
    vars["c"] = calc_range_df['current'][-1]
    y_span = calc_range_df['current'][0] - vars['c']
    vars['a1'] = 0.7*y_span
    vars['a2'] = 0.3*y_span

    x_span = calc_range_df['time'][-1] - calc_range_df['time'][0]
    vars['k2'] = 1e-3 / x_span
    vars['k1'] = 5.0 / np.median(np.diff(calc_range_df['time']))
    return vars

def get_single_exp_p0_vals(calc_range_df : pd.DataFrame):
    vars = {}
    vars["c"] = calc_range_df['current'][-1]
    y_span = calc_range_df['current'][0] - vars['c']
    vars['a1'] = y_span

    x_span = calc_range_df['time'][-1] - calc_range_df['time'][0]
    vars['k1'] = 1e-3 / x_span
    return vars

def fit_double_exp(df_current: pd.DataFrame, range_sec=(0,1), threshold = 1e-4, buffer=10):
    df = get_calculated_range_df(df_current, range_sec, threshold, buffer)
    p0 = get_double_exp_p0_vals(df)

    bounds = (
    [-np.inf, 0, -np.inf, 0, -np.inf], # Lower bounds (keeps amplitudes and rates positive)
    [0, np.inf, 0, np.inf, np.inf],  # Upper bounds    
)

    # 4. Perform the curve fit
    popt, pcov = curve_fit(double_exp, df['time'], df['current'], p0=p0, bounds=bounds)

    # Calculate standard errors for the fitted parameters
    perr = np.sqrt(np.diag(pcov))

    param_names = ["a1", "k1", "a2", "k2", "c"]
    results = {}
    for name, val, err in zip(param_names, popt, perr):
        results[name] = {'val' : val, 'err' : err}

    preds = double_exp(df['time'], *popt)
    df['predictions'] = preds
    return results, popt, df

def fit_single_exp(df_current: pd.DataFrame, range_sec=(0,1), threshold = 1e-4, buffer=10):
    df = get_calculated_range_df(df_current, range_sec, threshold, buffer)
    p0 = get_single_exp_p0_vals(df)

    bounds = (
    [-np.inf, 0, -np.inf, 0, -np.inf], # Lower bounds (keeps amplitudes and rates positive)
    [0, np.inf, 0, np.inf, np.inf],  # Upper bounds    
)

    # 4. Perform the curve fit
    popt, pcov = curve_fit(single_exp, df['time'], df['current'], p0=p0, bounds=bounds)

    # Calculate standard errors for the fitted parameters
    perr = np.sqrt(np.diag(pcov))

    param_names = ["a1", "k1", "c"]
    results = {}
    for name, val, err in zip(param_names, popt, perr):
        results[name] = {'val' : val, 'err' : err}

    preds = single_exp(df['time'], *popt)
    df['predictions'] = preds
    return results, popt, df