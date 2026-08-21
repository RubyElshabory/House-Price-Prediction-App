from contextlib import asynccontextmanager
from pathlib import Path
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .schemas.prediction import PredictionRequest, PredictionResponse
from .services.preprocessing import request_to_frame

MODEL_PATH = Path(__file__).resolve().parents[2] / 'models' / 'house_price.pkl'

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield
    app.state.model = None

app = FastAPI(title='House Price Prediction API', version='1.0.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173'], allow_credentials=True, allow_methods=['*'], allow_headers=['*'])

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.post('/predict', response_model=PredictionResponse)
def predict(request: PredictionRequest):
    frame = request_to_frame(request)
    value = float(app.state.model.predict(frame)[0])
    return {'predicted_price': max(0.0, value)}
