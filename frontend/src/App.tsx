import { useState } from 'react';
import locations from './locations.json';
import { predictPrice } from './api/predictionClient';
import type { PredictionRequest } from './types/prediction';
import './styles.css';

const initial: PredictionRequest = {location: locations[0] || 'other', carpet_area_sqft: 850, floor_num: 3, bathroom: 2, balcony: 1, furnishing: 'Semi-Furnished', transaction: 'Resale', ownership: 'Freehold', facing: 'East'};
const money = (n: number) => n >= 1e7 ? `₹ ${(n/1e7).toFixed(2)} Cr` : `₹ ${(n/1e5).toFixed(2)} Lac`;

export default function App() {
  const [form, setForm] = useState(initial); const [result, setResult] = useState<number|null>(null); const [error, setError] = useState(''); const [loading, setLoading] = useState(false);
  const update = (key: keyof PredictionRequest, value: string) => setForm({...form, [key]: ['carpet_area_sqft','floor_num','bathroom','balcony'].includes(key) ? Number(value) : value});
  async function submit(e: React.FormEvent) { e.preventDefault(); setError(''); setResult(null); if (form.carpet_area_sqft <= 0) {setError('يجب أن تكون مساحة السجاد أكبر من صفر.'); return;} setLoading(true); try {setResult((await predictPrice(form)).predicted_price);} catch {setError('تعذر الوصول إلى الخادم. تأكد من تشغيل FastAPI على المنفذ 8000.');} finally {setLoading(false);} }
  return <main><section className="card"><p className="eyebrow">REAL ESTATE ML</p><h1>House Price Predictor</h1><p className="intro">أدخل مواصفات العقار للحصول على تقدير فوري للسعر.</p><form onSubmit={submit}>
    <label>الموقع<select value={form.location} onChange={e=>update('location',e.target.value)}>{locations.map(x=><option key={x}>{x}</option>)}</select></label>
    <label>مساحة السجاد (قدم²)<input type="number" min="1" value={form.carpet_area_sqft} onChange={e=>update('carpet_area_sqft',e.target.value)} required/></label>
    <div className="grid"><label>الطابق<input type="number" min="-1" value={form.floor_num} onChange={e=>update('floor_num',e.target.value)}/></label><label>الحمامات<input type="number" min="0" value={form.bathroom} onChange={e=>update('bathroom',e.target.value)}/></label><label>الشرفات<input type="number" min="0" value={form.balcony} onChange={e=>update('balcony',e.target.value)}/></label></div>
    <div className="grid"><label>التأثيث<select value={form.furnishing} onChange={e=>update('furnishing',e.target.value)}><option>Furnished</option><option>Semi-Furnished</option><option>Unfurnished</option></select></label><label>المعاملة<select value={form.transaction} onChange={e=>update('transaction',e.target.value)}><option>New Property</option><option>Resale</option></select></label></div>
    <div className="grid"><label>الملكية<input value={form.ownership} onChange={e=>update('ownership',e.target.value)}/></label><label>الاتجاه<input value={form.facing} onChange={e=>update('facing',e.target.value)}/></label></div>
    {error && <p className="error">{error}</p>}<button disabled={loading}>{loading ? 'جارٍ الحساب...' : 'تقدير السعر'}</button>
  </form>{result !== null && <div className="result"><span>السعر المتوقع</span><strong>{money(result)}</strong><small>التقدير مبني على نموذج Random Forest مدرّب على بيانات عقارية هندية.</small></div>}</section></main>;
}
