from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()
model = joblib.load('optimized_price_model.joblib')

class RentalInput(BaseModel):
    nb_of_guests: int
    nb_of_bedrooms: float # float pour accepter les NULL/NaN en entrée si besoin
    nb_of_beds: int
    nb_of_bathrooms: float
    country: str
    city: str
    type: str

@app.post("/predict")
def get_prediction(data: RentalInput):
    # Transformation en DataFrame pour le pipeline
    df_input = pd.DataFrame([data.dict()])
    
    # Le pipeline gère automatiquement l'encodage et les types
    prediction = model.predict(df_input)[0]
    
    return {
        "suggested_price": round(prediction, 2),
        "yield_optimized_15": round(prediction * 1.15, 2)
    }