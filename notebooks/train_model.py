from pathlib import Path
import json, re, warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'notebooks' / 'data' / 'house_prices.csv'
OUT = ROOT / 'notebooks' / 'outputs'
MODEL_DIR = ROOT / 'models'
OUT.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(exist_ok=True)


def parse_amount(value):
    if pd.isna(value): return np.nan
    s = str(value).strip().lower().replace(',', '').replace('₹', '')
    if s in {'', 'nan', 'call for price', 'call'}: return np.nan
    try:
        if 'lac' in s: return float(re.findall(r'[0-9]+(?:\.[0-9]+)?', s)[0]) * 1e5
        if 'cr' in s: return float(re.findall(r'[0-9]+(?:\.[0-9]+)?', s)[0]) * 1e7
        nums = re.findall(r'[0-9]+(?:\.[0-9]+)?', s)
        return float(nums[0]) if nums else np.nan
    except (ValueError, IndexError): return np.nan


def parse_area(value):
    if pd.isna(value): return np.nan
    s = str(value).lower().replace(',', '')
    nums = re.findall(r'[0-9]+(?:\.[0-9]+)?', s)
    if not nums: return np.nan
    number = float(nums[0])
    if 'sqm' in s or 'm²' in s or 'sq m' in s: number *= 10.764
    return number


def parse_floor(value):
    if pd.isna(value): return np.nan
    s = str(value).lower().strip()
    if 'ground' in s: return 0
    if 'basement' in s: return -1
    nums = re.findall(r'\d+', s)
    return float(nums[0]) if nums else np.nan


def prepare(df):
    d = df.copy()
    d['price_clean'] = d['Amount(in rupees)'].apply(parse_amount)
    d['carpet_area_sqft'] = d['Carpet Area'].apply(parse_area)
    d['super_area_sqft'] = d['Super Area'].apply(parse_area)
    d['plot_area_sqft'] = d['Plot Area'].apply(parse_area)
    d['floor_num'] = d['Floor'].apply(parse_floor)
    for col in ['Bathroom', 'Balcony']:
        d[col] = pd.to_numeric(d[col], errors='coerce')
    d['location'] = d['location'].fillna('other').astype(str).str.strip().str.lower()
    top_locations = d['location'].value_counts().head(50).index
    d['location_grouped'] = d['location'].where(d['location'].isin(top_locations), 'other')
    d['Furnishing'] = d['Furnishing'].fillna('Unknown').astype(str)
    d['Transaction'] = d['Transaction'].fillna('Unknown').astype(str)
    d['Ownership'] = d['Ownership'].fillna('Unknown').astype(str)
    d['facing'] = d['facing'].fillna('Unknown').astype(str)
    d = d.dropna(subset=['price_clean'])
    d = d[(d['price_clean'] > 0)]
    d['area_for_filter'] = d['carpet_area_sqft'].fillna(d['super_area_sqft'])
    ppsf = d['price_clean'] / d['area_for_filter'].replace(0, np.nan)
    lo, hi = ppsf.quantile([0.01, 0.99])
    d = d[ppsf.isna() | ppsf.between(lo, hi)]
    features = ['carpet_area_sqft', 'floor_num', 'Bathroom', 'Balcony', 'location_grouped', 'Furnishing', 'Transaction', 'Ownership', 'facing']
    d = d[features + ['price_clean']].rename(columns={'Bathroom':'bathroom', 'Balcony':'balcony'})
    return d, sorted(top_locations.tolist()) + ['other']


def plot_eda(d):
    sns.set_theme(style='whitegrid')
    plt.figure(figsize=(8,5)); sns.histplot(np.log10(d['price_clean']), bins=60, color='#2563eb'); plt.xlabel('log10(price in INR)'); plt.title('Target price distribution (log scale)'); plt.tight_layout(); plt.savefig(OUT/'01_price_distribution.png', dpi=150); plt.close()
    area = d.dropna(subset=['carpet_area_sqft']).sample(min(12000, len(d)), random_state=42)
    plt.figure(figsize=(8,5)); sns.scatterplot(data=area, x='carpet_area_sqft', y='price_clean', alpha=.25, s=12); plt.yscale('log'); plt.xlabel('Carpet area (sqft)'); plt.ylabel('Price (INR, log scale)'); plt.title('Price vs carpet area'); plt.tight_layout(); plt.savefig(OUT/'02_price_vs_area.png', dpi=150); plt.close()
    top = d.groupby('location_grouped')['price_clean'].mean().nlargest(15).sort_values()
    plt.figure(figsize=(8,6)); top.plot(kind='barh', color='#0f766e'); plt.xlabel('Average price (INR)'); plt.title('Average price by top locations'); plt.tight_layout(); plt.savefig(OUT/'03_location_prices.png', dpi=150); plt.close()
    sample = d[d['Bathroom'].notna()].copy() if 'Bathroom' in d else d.copy()
    plt.figure(figsize=(8,5)); sns.boxplot(data=sample, x='bathroom', y='price_clean', showfliers=False, color='#f59e0b'); plt.yscale('log'); plt.xlabel('Bathrooms'); plt.ylabel('Price (INR, log scale)'); plt.title('Price by number of bathrooms'); plt.tight_layout(); plt.savefig(OUT/'04_bathroom_prices.png', dpi=150); plt.close()


def main():
    raw = pd.read_csv(DATA)
    d, locations = prepare(raw)
    if len(d) > 60000: d = d.sample(60000, random_state=42)
    plot_eda(d)
    numeric = ['carpet_area_sqft','floor_num','bathroom','balcony']
    categorical = ['location_grouped','Furnishing','Transaction','Ownership','facing']
    prep = ColumnTransformer([('num', Pipeline([('impute', SimpleImputer(strategy='median')),('scale', StandardScaler())]), numeric), ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical)])
    X, y = d[numeric+categorical], d['price_clean']
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,random_state=42)
    models = {'LinearRegression': LinearRegression(), 'RandomForest': RandomForestRegressor(n_estimators=120, max_depth=24, min_samples_leaf=2, random_state=42, n_jobs=-1)}
    results=[]; fitted={}
    for name, reg in models.items():
        pipe=Pipeline([('prep', prep),('reg',reg)]); pipe.fit(X_train,y_train); pred=pipe.predict(X_test)
        results.append({'model':name,'MAE':mean_absolute_error(y_test,pred),'RMSE':mean_squared_error(y_test,pred)**.5,'R2':r2_score(y_test,pred)}); fitted[name]=(pipe,pred)
    metrics=pd.DataFrame(results).sort_values('RMSE'); metrics.to_csv(OUT/'metrics.csv',index=False)
    winner=metrics.iloc[0]['model']; pipe,pred=fitted[winner]
    joblib.dump(pipe, MODEL_DIR/'house_price.pkl')
    json.dump(locations, open(MODEL_DIR/'locations.json','w'), ensure_ascii=False, indent=2)
    plt.figure(figsize=(7,6)); plt.scatter(y_test, pred, alpha=.25, s=10); lim=[min(y_test.min(),pred.min()),max(y_test.max(),pred.max())]; plt.plot(lim,lim,'r--'); plt.xlabel('Actual price (INR)'); plt.ylabel('Predicted price (INR)'); plt.title(f'Predicted vs actual — {winner}'); plt.tight_layout(); plt.savefig(OUT/'05_predicted_vs_actual.png',dpi=150); plt.close()
    summary={'raw_rows':len(raw),'clean_rows':len(d),'winner':winner,'metrics':results,'features':numeric+categorical,'locations':len(locations)}
    json.dump(summary,open(OUT/'summary.json','w'),indent=2)
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
