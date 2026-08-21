import type { PredictionRequest, PredictionResponse } from '../types/prediction';

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export async function predictPrice(payload: PredictionRequest): Promise<PredictionResponse> {
  const response = await fetch(`${API_BASE}/predict`, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || 'تعذر الاتصال بخدمة التنبؤ');
  }
  return response.json();
}
