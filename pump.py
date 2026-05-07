import os
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb

warnings.filterwarnings('ignore')

DATA_DIR = 'dataset/'
TRAIN_FILE = os.path.join(DATA_DIR, 'sales.csv')
SAMPLE_SUB_FILE = os.path.join(DATA_DIR, 'sample_submission.csv')
OUT_FILE = 'submission.csv'
MODEL_BACKEND = os.getenv('MODEL_BACKEND', 'chronos').lower()  # chronos | lgb
CHRONOS_MODEL_NAME = os.getenv('CHRONOS_MODEL_NAME', 'amazon/chronos-2')
CHRONOS_QUANTILES = [0.1, 0.5, 0.9]

SEED = 42
TARGETS = ['Revenue', 'COGS']

LAGS = [1, 2, 3, 7, 14, 21, 28, 30, 60, 90, 180, 365, 730]
WINDOWS = [7, 14, 30, 60, 90, 180, 365]

LGB_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.03,
    'num_leaves': 63,
    'max_depth': -1,
    'min_child_samples': 20,
    'feature_fraction': 0.85,
    'bagging_fraction': 0.85,
    'bagging_freq': 5,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'n_estimators': 5000,
    'random_state': SEED,
    'verbose': -1,
    'n_jobs': -1,
}


def load_data():
    train = pd.read_csv(TRAIN_FILE, parse_dates=['Date'])
    sample_sub = pd.read_csv(SAMPLE_SUB_FILE, parse_dates=['Date'])
    train = train.sort_values('Date').reset_index(drop=True)
    return train, sample_sub


def get_chronos_device_map():
    override = os.getenv('CHRONOS_DEVICE_MAP')
    if override:
        return override
    try:
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def load_chronos_pipeline(model_name):
    device_map = get_chronos_device_map()
    print(f"[chronos] Loading {model_name} with device_map='{device_map}'")
    try:
        from chronos import Chronos2Pipeline
        pipeline = Chronos2Pipeline.from_pretrained(model_name, device_map=device_map)
        print('[chronos] Using Chronos2Pipeline')
    except Exception:
        from chronos import BaseChronosPipeline
        pipeline = BaseChronosPipeline.from_pretrained(model_name, device_map=device_map)
        print('[chronos] Chronos2Pipeline unavailable, fallback to BaseChronosPipeline')
    return pipeline


def build_chronos_covariates(train_df, sample_sub, aux_daily):
    all_dates_df = pd.DataFrame(
        {'Date': pd.concat([train_df['Date'], sample_sub['Date']], ignore_index=True)}
    )
    all_dates_df = all_dates_df.drop_duplicates('Date').sort_values('Date').reset_index(drop=True)

    features_all = add_static_features(all_dates_df)
    features_all = add_aux_lag_features(features_all, aux_daily)
    feature_cols = [c for c in features_all.columns if c != 'Date']
    features_all[feature_cols] = features_all[feature_cols].fillna(0.0)

    context_cov = (
        features_all[features_all['Date'].isin(train_df['Date'])]
        .rename(columns={'Date': 'timestamp'})
        .reset_index(drop=True)
    )
    future_cov = (
        features_all[features_all['Date'].isin(sample_sub['Date'])]
        .rename(columns={'Date': 'timestamp'})
        .reset_index(drop=True)
    )
    return context_cov, future_cov, feature_cols


def extract_chronos_point_forecast(pred_df, target_col, prediction_length):
    # Handle common Chronos outputs: median quantile column, mean column, or long-format quantiles.
    for col in [target_col, '0.5', '0.50', 'median', 'mean', 'prediction', 'yhat']:
        if col in pred_df.columns and pd.api.types.is_numeric_dtype(pred_df[col]):
            values = pred_df[col].astype(float).to_numpy()
            if len(values) >= prediction_length:
                return values[-prediction_length:]

    for q_col in ['quantile', 'quantile_level']:
        for v_col in ['prediction', 'value', 'forecast', 'yhat']:
            if q_col in pred_df.columns and v_col in pred_df.columns:
                q = pred_df[q_col].astype(str).str.strip()
                is_median = q.isin(['0.5', '0.50', '0.500', '50', 'median'])
                if is_median.any():
                    values = pred_df.loc[is_median, v_col].astype(float).to_numpy()
                    if len(values) >= prediction_length:
                        return values[-prediction_length:]

    numeric_cols = [c for c in pred_df.columns if pd.api.types.is_numeric_dtype(pred_df[c])]
    if numeric_cols:
        values = pred_df[numeric_cols[0]].astype(float).to_numpy()
        if len(values) >= prediction_length:
            return values[-prediction_length:]

    raise ValueError(
        f'Could not extract {prediction_length} point forecasts from Chronos output columns: {list(pred_df.columns)}'
    )


def predict_with_chronos(pipeline, train_df, sample_sub, target_col, context_cov, future_cov, covariate_cols):
    prediction_length = len(sample_sub)
    context_df = train_df[['Date', target_col]].rename(columns={'Date': 'timestamp'}).copy()
    context_df = context_df.merge(context_cov, on='timestamp', how='left')
    context_df['item_id'] = target_col
    context_df = context_df[['item_id', 'timestamp', target_col] + covariate_cols]

    future_df = future_cov.copy()
    future_df['item_id'] = target_col
    future_df = future_df[['item_id', 'timestamp'] + covariate_cols]

    try:
        pred_df = pipeline.predict_df(
            context_df,
            future_df=future_df,
            prediction_length=prediction_length,
            quantile_levels=CHRONOS_QUANTILES,
            id_column='item_id',
            timestamp_column='timestamp',
            target=target_col,
        )
    except TypeError:
        # Older pipeline APIs may not support future_df; retry without it.
        pred_df = pipeline.predict_df(
            context_df,
            prediction_length=prediction_length,
            quantile_levels=CHRONOS_QUANTILES,
            id_column='item_id',
            timestamp_column='timestamp',
            target=target_col,
        )

    if 'item_id' in pred_df.columns:
        pred_df = pred_df[pred_df['item_id'].astype(str) == str(target_col)].copy()

    preds = extract_chronos_point_forecast(pred_df, target_col, prediction_length)
    preds = np.maximum(preds, 0.0)
    return preds


def build_submission_with_chronos(train_df, sample_sub, aux_daily):
    pipeline = load_chronos_pipeline(CHRONOS_MODEL_NAME)
    context_cov, future_cov, covariate_cols = build_chronos_covariates(train_df, sample_sub, aux_daily)
    print(f'  [chronos] Using {len(covariate_cols)} known covariates')
    submission = sample_sub[['Date']].copy()

    for target_col in TARGETS:
        print(f"  [chronos] Forecasting {target_col}")
        submission[target_col] = predict_with_chronos(
            pipeline,
            train_df,
            sample_sub,
            target_col,
            context_cov,
            future_cov,
            covariate_cols,
        )

    return submission


def save_submission(submission, sample_sub, out_file):
    submission = submission[['Date', 'Revenue', 'COGS']].copy()
    submission['Revenue'] = submission['Revenue'].round(2)
    submission['COGS'] = submission['COGS'].round(2)

    assert len(submission) == len(sample_sub), 'Submission length mismatch'
    assert (submission['Date'].values == sample_sub['Date'].values).all(), 'Submission order mismatch'
    assert submission[['Revenue', 'COGS']].isna().sum().sum() == 0, 'NaN in predictions'

    out = submission.copy()
    out['Date'] = out['Date'].dt.strftime('%Y-%m-%d')
    out.to_csv(out_file, index=False)

    print(f'  Saved {len(out)} rows to {out_file}')
    print('  Order preserved identical to sample_submission.csv')
    print('\n  Preview:')
    print(out.head(10).to_string(index=False))


def try_read_csv(name, parse_dates=None):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path, parse_dates=parse_dates or [])
    except Exception:
        return pd.read_csv(path)


def find_date_col(df):
    if df is None:
        return None
    for c in df.columns:
        if 'date' in c.lower() or c.lower() in ('day', 'ds', 'timestamp', 'created_at', 'order_date'):
            try:
                pd.to_datetime(df[c].head(10))
                return c
            except Exception:
                continue
    return None


def build_auxiliary_daily_features():
    daily = {}

    wt = try_read_csv('web_traffic.csv')
    if wt is not None:
        dcol = find_date_col(wt)
        if dcol is not None:
            wt[dcol] = pd.to_datetime(wt[dcol], errors='coerce')
            num_cols = wt.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                agg = wt.groupby(dcol)[num_cols].sum().reset_index()
                agg.columns = ['Date'] + [f'wt_{c}' for c in num_cols]
                daily['web_traffic'] = agg

    orders = try_read_csv('orders.csv')
    if orders is not None:
        dcol = find_date_col(orders)
        if dcol is not None:
            orders[dcol] = pd.to_datetime(orders[dcol], errors='coerce')
            agg = orders.groupby(dcol).size().reset_index(name='orders_count')
            agg = agg.rename(columns={dcol: 'Date'})
            num_cols = [c for c in orders.select_dtypes(include=[np.number]).columns
                        if c.lower() not in ('order_id', 'customer_id', 'id')]
            if num_cols:
                agg2 = orders.groupby(dcol)[num_cols].mean().reset_index()
                agg2 = agg2.rename(columns={dcol: 'Date'})
                agg2.columns = ['Date'] + [f'orders_{c}_mean' for c in num_cols]
                agg = agg.merge(agg2, on='Date', how='left')
            daily['orders'] = agg

    promos = try_read_csv('promotions.csv')
    if promos is not None:
        start_col = None
        end_col = None
        for c in promos.columns:
            lc = c.lower()
            if 'start' in lc:
                start_col = c
            elif 'end' in lc or 'expir' in lc:
                end_col = c
        if start_col and end_col:
            promos[start_col] = pd.to_datetime(promos[start_col], errors='coerce')
            promos[end_col] = pd.to_datetime(promos[end_col], errors='coerce')
            valid = promos.dropna(subset=[start_col, end_col])
            if len(valid) > 0:
                min_d = valid[start_col].min()
                max_d = valid[end_col].max()
                if pd.notna(min_d) and pd.notna(max_d):
                    rng = pd.date_range(min_d, max_d, freq='D')
                    counts = []
                    for d in rng:
                        active = ((valid[start_col] <= d) & (valid[end_col] >= d)).sum()
                        counts.append(active)
                    daily['promotions'] = pd.DataFrame({'Date': rng, 'promo_active_count': counts})

    returns = try_read_csv('returns.csv')
    if returns is not None:
        dcol = find_date_col(returns)
        if dcol is not None:
            returns[dcol] = pd.to_datetime(returns[dcol], errors='coerce')
            agg = returns.groupby(dcol).size().reset_index(name='returns_count')
            agg = agg.rename(columns={dcol: 'Date'})
            daily['returns'] = agg

    reviews = try_read_csv('reviews.csv')
    if reviews is not None:
        dcol = find_date_col(reviews)
        if dcol is not None:
            reviews[dcol] = pd.to_datetime(reviews[dcol], errors='coerce')
            agg = reviews.groupby(dcol).size().reset_index(name='reviews_count')
            agg = agg.rename(columns={dcol: 'Date'})
            rating_cols = [c for c in reviews.columns if 'rating' in c.lower() or 'score' in c.lower() or 'star' in c.lower()]
            if rating_cols:
                rc = rating_cols[0]
                agg2 = reviews.groupby(dcol)[rc].mean().reset_index()
                agg2 = agg2.rename(columns={dcol: 'Date', rc: 'reviews_rating_mean'})
                agg = agg.merge(agg2, on='Date', how='left')
            daily['reviews'] = agg

    shipments = try_read_csv('shipments.csv')
    if shipments is not None:
        dcol = find_date_col(shipments)
        if dcol is not None:
            shipments[dcol] = pd.to_datetime(shipments[dcol], errors='coerce')
            agg = shipments.groupby(dcol).size().reset_index(name='shipments_count')
            agg = agg.rename(columns={dcol: 'Date'})
            daily['shipments'] = agg

    payments = try_read_csv('payments.csv')
    if payments is not None:
        dcol = find_date_col(payments)
        if dcol is not None:
            payments[dcol] = pd.to_datetime(payments[dcol], errors='coerce')
            agg = payments.groupby(dcol).size().reset_index(name='payments_count')
            agg = agg.rename(columns={dcol: 'Date'})
            daily['payments'] = agg

    order_items = try_read_csv('order_items.csv')
    if order_items is not None:
        dcol = find_date_col(order_items)
        if dcol is None:
            orders_ref = try_read_csv('orders.csv')
            orders_dcol = find_date_col(orders_ref) if orders_ref is not None else None
            if orders_ref is not None and orders_dcol is not None and 'order_id' in order_items.columns and 'order_id' in orders_ref.columns:
                orders_ref[orders_dcol] = pd.to_datetime(orders_ref[orders_dcol], errors='coerce')
                merged = order_items.merge(orders_ref[['order_id', orders_dcol]], on='order_id', how='left')
                merged = merged.rename(columns={orders_dcol: 'Date'})
                merged['Date'] = pd.to_datetime(merged['Date'], errors='coerce')
                agg = merged.groupby('Date').size().reset_index(name='items_count')
                qty_cols = [c for c in order_items.columns if 'quantity' in c.lower() or 'qty' in c.lower()]
                if qty_cols:
                    merged2 = merged.groupby('Date')[qty_cols[0]].sum().reset_index()
                    merged2 = merged2.rename(columns={qty_cols[0]: 'items_qty_sum'})
                    agg = agg.merge(merged2, on='Date', how='left')
                daily['order_items'] = agg
        else:
            order_items[dcol] = pd.to_datetime(order_items[dcol], errors='coerce')
            agg = order_items.groupby(dcol).size().reset_index(name='items_count')
            agg = agg.rename(columns={dcol: 'Date'})
            daily['order_items'] = agg

    if not daily:
        return None

    merged = None
    for name, df in daily.items():
        df = df.sort_values('Date').reset_index(drop=True)
        df = df.groupby('Date', as_index=False).sum(numeric_only=True)
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df, on='Date', how='outer')
    merged = merged.sort_values('Date').reset_index(drop=True)
    return merged


def vn_lunar_new_year_dates():
    return pd.to_datetime([
        '2012-01-23', '2013-02-10', '2014-01-31', '2015-02-19',
        '2016-02-08', '2017-01-28', '2018-02-16', '2019-02-05',
        '2020-01-25', '2021-02-12', '2022-02-01', '2023-01-22',
        '2024-02-10', '2025-01-29', '2026-02-17',
    ])


def add_vn_holiday_features(df):
    df = df.copy()
    tet_dates = vn_lunar_new_year_dates()

    def days_to_nearest_tet(d):
        diffs = [(t - d).days for t in tet_dates]
        near = [x for x in diffs if abs(x) <= 90]
        return min(near, key=abs) if near else 999

    df['days_to_tet'] = df['Date'].apply(days_to_nearest_tet)
    df['is_tet_window'] = df['days_to_tet'].between(-7, 7).astype(int)
    df['is_pre_tet_shopping'] = df['days_to_tet'].between(-30, -8).astype(int)
    df['is_post_tet_lull'] = df['days_to_tet'].between(1, 14).astype(int)

    m, d = df['Date'].dt.month, df['Date'].dt.day
    df['is_new_year'] = ((m == 1) & (d == 1)).astype(int)
    df['is_reunification_day'] = ((m == 4) & (d == 30)).astype(int)
    df['is_labour_day'] = ((m == 5) & (d == 1)).astype(int)
    df['is_national_day'] = ((m == 9) & (d == 2)).astype(int)
    df['is_hung_kings'] = ((m == 4) & d.between(8, 12)).astype(int)
    return df


def add_ecommerce_event_features(df):
    df = df.copy()
    m, d = df['Date'].dt.month, df['Date'].dt.day

    df['is_double_day_sale'] = (
        ((m == 9) & (d == 9)) | ((m == 10) & (d == 10)) |
        ((m == 11) & (d == 11)) | ((m == 12) & (d == 12))
    ).astype(int)
    df['is_pre_double_day'] = (
        ((m == 9) & d.between(6, 8)) | ((m == 10) & d.between(7, 9)) |
        ((m == 11) & d.between(8, 10)) | ((m == 12) & d.between(9, 11))
    ).astype(int)
    df['is_black_friday_window'] = ((m == 11) & d.between(23, 30)).astype(int)
    df['is_christmas_window'] = ((m == 12) & d.between(20, 26)).astype(int)
    df['is_year_end_sale'] = ((m == 12) & d.between(26, 31)).astype(int)
    df['is_womens_day'] = ((m == 3) & d.between(6, 9)).astype(int)
    df['is_vn_womens_day'] = ((m == 10) & d.between(18, 21)).astype(int)
    df['is_valentine'] = ((m == 2) & d.between(12, 15)).astype(int)
    df['is_back_to_school'] = (((m == 8) & (d >= 15)) | ((m == 9) & (d <= 5))).astype(int)
    return df


def add_calendar_features(df):
    df = df.copy()
    d = df['Date']
    df['year'] = d.dt.year
    df['month'] = d.dt.month
    df['day'] = d.dt.day
    df['day_of_week'] = d.dt.dayofweek
    df['day_of_year'] = d.dt.dayofyear
    df['week_of_year'] = d.dt.isocalendar().week.astype(int)
    df['quarter'] = d.dt.quarter
    df['is_weekend'] = (d.dt.dayofweek >= 5).astype(int)
    df['is_month_start'] = d.dt.is_month_start.astype(int)
    df['is_month_end'] = d.dt.is_month_end.astype(int)
    df['is_quarter_start'] = d.dt.is_quarter_start.astype(int)
    df['is_quarter_end'] = d.dt.is_quarter_end.astype(int)
    df['is_year_start'] = d.dt.is_year_start.astype(int)
    df['is_year_end'] = d.dt.is_year_end.astype(int)
    df['days_since_epoch'] = (d - pd.Timestamp('2012-01-01')).dt.days

    for period, prefix in [(7, 'w'), (30.44, 'm'), (365.25, 'y')]:
        df[f'sin_{prefix}'] = np.sin(2 * np.pi * df['days_since_epoch'] / period)
        df[f'cos_{prefix}'] = np.cos(2 * np.pi * df['days_since_epoch'] / period)
    for k in [2, 3, 4]:
        df[f'sin_y{k}'] = np.sin(2 * np.pi * k * df['days_since_epoch'] / 365.25)
        df[f'cos_y{k}'] = np.cos(2 * np.pi * k * df['days_since_epoch'] / 365.25)
    return df


def add_static_features(df):
    df = add_calendar_features(df)
    df = add_vn_holiday_features(df)
    df = add_ecommerce_event_features(df)
    return df


def add_aux_lag_features(df, aux_daily, lag_days=(365, 730)):
    if aux_daily is None or len(aux_daily) == 0:
        return df
    df = df.copy()
    aux_cols = [c for c in aux_daily.columns if c != 'Date']
    for lag in lag_days:
        shifted = aux_daily.copy()
        shifted['Date'] = shifted['Date'] + pd.Timedelta(days=lag)
        shifted = shifted.rename(columns={c: f'{c}_lag{lag}' for c in aux_cols})
        df = df.merge(shifted, on='Date', how='left')

    for c in aux_cols:
        seasonal = aux_daily[['Date', c]].copy()
        seasonal['month'] = seasonal['Date'].dt.month
        seasonal['day'] = seasonal['Date'].dt.day
        profile = seasonal.groupby(['month', 'day'])[c].mean().reset_index()
        profile = profile.rename(columns={c: f'{c}_seasonal'})
        tmp = df.copy()
        tmp['month_key'] = tmp['Date'].dt.month
        tmp['day_key'] = tmp['Date'].dt.day
        tmp = tmp.merge(
            profile.rename(columns={'month': 'month_key', 'day': 'day_key'}),
            on=['month_key', 'day_key'], how='left'
        )
        df[f'{c}_seasonal'] = tmp[f'{c}_seasonal'].values
    return df


def compute_lag_rolling_from_series(series, lags, windows):
    out = pd.DataFrame(index=series.index)
    for lag in lags:
        out[f'lag_{lag}'] = series.shift(lag)
    shifted = series.shift(1)
    for w in windows:
        out[f'rollmean_{w}'] = shifted.rolling(w, min_periods=1).mean()
        out[f'rollstd_{w}'] = shifted.rolling(w, min_periods=1).std()
        out[f'rollmin_{w}'] = shifted.rolling(w, min_periods=1).min()
        out[f'rollmax_{w}'] = shifted.rolling(w, min_periods=1).max()
        out[f'rollmedian_{w}'] = shifted.rolling(w, min_periods=1).median()
    for base in [7, 30, 365]:
        out[f'diff_{base}'] = series.shift(1) - series.shift(1 + base)
        out[f'ratio_{base}'] = series.shift(1) / (series.shift(1 + base).abs() + 1e-6)
    return out


def build_training_matrix(train_df, target, aux_daily):
    df = train_df[['Date', target]].sort_values('Date').reset_index(drop=True)
    static = add_static_features(df[['Date']])
    static = add_aux_lag_features(static, aux_daily)
    static = static.drop(columns=['Date'])

    series = df.set_index('Date')[target]
    lag_roll = compute_lag_rolling_from_series(series, LAGS, WINDOWS).reset_index(drop=True)
    lag_roll.columns = [f'{target}_{c}' for c in lag_roll.columns]

    full = pd.concat([df, static, lag_roll], axis=1)
    full = full.dropna(subset=[f'{target}_lag_{max(LAGS)}']).reset_index(drop=True)
    feat_cols = [c for c in full.columns if c not in ['Date', target]]
    return full, feat_cols


def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def run_time_series_cv(X, y, params, n_splits=5, test_size=180):
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    fold_results = []
    best_iters = []
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X), 1):
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X.iloc[tr_idx], y.iloc[tr_idx],
            eval_set=[(X.iloc[va_idx], y.iloc[va_idx])],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
        )
        pred = model.predict(X.iloc[va_idx], num_iteration=model.best_iteration_)
        mae, rmse, r2 = compute_metrics(y.iloc[va_idx], pred)
        fold_results.append((mae, rmse, r2))
        best_iters.append(model.best_iteration_)
        print(f'  Fold {fold}: MAE={mae:,.2f}  RMSE={rmse:,.2f}  R2={r2:.4f}  iters={model.best_iteration_}')
    avg = np.mean(fold_results, axis=0)
    print(f'  CV Avg : MAE={avg[0]:,.2f}  RMSE={avg[1]:,.2f}  R2={avg[2]:.4f}')
    return avg, int(np.median(best_iters))


def train_final_model(train_df, target, params, n_estimators, aux_daily):
    full, feat_cols = build_training_matrix(train_df, target, aux_daily)
    model = lgb.LGBMRegressor(**{**params, 'n_estimators': n_estimators})
    model.fit(full[feat_cols], full[target])
    return model, feat_cols


def recursive_predict(train_df, test_dates, target, model, feat_cols, aux_daily):
    history = train_df[['Date', target]].sort_values('Date').reset_index(drop=True)
    test_dates = pd.to_datetime(pd.Series(test_dates)).sort_values().reset_index(drop=True)

    all_dates_df = pd.DataFrame({'Date': pd.concat([history['Date'], test_dates], ignore_index=True)})
    all_dates_df = all_dates_df.drop_duplicates('Date').sort_values('Date').reset_index(drop=True)
    static_all = add_static_features(all_dates_df)
    static_all = add_aux_lag_features(static_all, aux_daily)
    static_all = static_all.set_index('Date')

    series = history.set_index('Date')[target].copy().astype(float)
    predictions = {}

    for current_date in test_dates:
        series.loc[current_date] = np.nan
        series = series.sort_index()
        lag_roll = compute_lag_rolling_from_series(series, LAGS, WINDOWS)
        lag_roll.columns = [f'{target}_{c}' for c in lag_roll.columns]

        row_lag = lag_roll.loc[[current_date]].reset_index(drop=True)
        row_static = static_all.loc[[current_date]].reset_index(drop=True)
        X_row = pd.concat([row_static, row_lag], axis=1)
        X_row = X_row.reindex(columns=feat_cols)

        pred = float(model.predict(X_row)[0])
        predictions[pd.Timestamp(current_date)] = pred
        series.loc[current_date] = pred

    return predictions


def print_feature_importance(model, feat_cols, top_n=25):
    imp = pd.DataFrame({
        'feature': feat_cols,
        'gain': model.booster_.feature_importance(importance_type='gain'),
        'split': model.booster_.feature_importance(importance_type='split'),
    }).sort_values('gain', ascending=False)
    print(f'\n  Top {top_n} features by gain:')
    print(imp.head(top_n).to_string(index=False))
    return imp


def main():
    print('=' * 70)
    print('DATATHON 2026 - Sales Forecasting (Revenue + COGS)')
    print('=' * 70)

    print('\n[1] Loading data')
    train, sample_sub = load_data()
    print(f'  Train: {train.shape}  {train["Date"].min().date()} -> {train["Date"].max().date()}')
    print(f'  Sample submission: {sample_sub.shape}  {sample_sub["Date"].min().date()} -> {sample_sub["Date"].max().date()}')

    if MODEL_BACKEND == 'chronos':
        print('\n[2] Building auxiliary daily features for Chronos covariates')
        aux_daily = build_auxiliary_daily_features()
        if aux_daily is not None:
            print(f'  Aux features: {aux_daily.shape[1] - 1} cols  {len(aux_daily)} dates')
        else:
            print('  No auxiliary features found; using calendar-only covariates')

        print('\n[3] Chronos-2 forecasting')
        submission = build_submission_with_chronos(train, sample_sub, aux_daily)
        print('\n' + '=' * 70)
        print('[4] Building submission file')
        print('=' * 70)
        save_submission(submission, sample_sub, OUT_FILE)
        print('\nDone.')
        return

    print('\n[2] Building auxiliary daily features from 12 aux files')
    aux_daily = build_auxiliary_daily_features()
    if aux_daily is not None:
        print(f'  Aux features: {aux_daily.shape[1] - 1} cols  {len(aux_daily)} dates')
        print(f'  Aux date range: {aux_daily["Date"].min().date()} -> {aux_daily["Date"].max().date()}')
        print(f'  Aux columns: {[c for c in aux_daily.columns if c != "Date"]}')
    else:
        print('  No auxiliary features found')

    test_dates = sample_sub['Date'].tolist()
    submission = sample_sub[['Date']].copy()
    cv_summary = {}

    for target in TARGETS:
        print('\n' + '=' * 70)
        print(f'Target: {target}')
        print('=' * 70)

        print('\n[3] Building training features')
        full, feat_cols = build_training_matrix(train, target, aux_daily)
        X, y = full[feat_cols], full[target]
        print(f'  Features: {len(feat_cols)}  Rows: {len(X)}')

        print('\n[4] Time-series cross-validation')
        cv_avg, best_iter = run_time_series_cv(X, y, LGB_PARAMS, n_splits=5, test_size=180)
        cv_summary[target] = cv_avg

        print(f'\n[5] Training final model (iters={best_iter})')
        model, used_feats = train_final_model(train, target, LGB_PARAMS, best_iter, aux_daily)

        print('\n[6] Recursive forecasting on test set')
        preds_map = recursive_predict(train, test_dates, target, model, used_feats, aux_daily)
        submission[target] = submission['Date'].map(preds_map).values

        print_feature_importance(model, used_feats, top_n=25)

    print('\n' + '=' * 70)
    print('[7] Building submission file')
    print('=' * 70)

    save_submission(submission, sample_sub, OUT_FILE)

    print('\n' + '=' * 70)
    print('[8] CV Summary')
    print('=' * 70)
    for target, (mae, rmse, r2) in cv_summary.items():
        print(f'  {target:>8}: MAE={mae:,.2f}  RMSE={rmse:,.2f}  R2={r2:.4f}')
    print('\nDone.')


if __name__ == '__main__':
    main()