from fastapi import FastAPI
import pickle
import numpy as np

app = FastAPI()

with open("financial_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.get("/")
def home():
    return {"message": "Financial Health Prediction API"}

@app.post("/predict")
def predict(income: float, expenses: float, savings: float, loans: float):
    data = np.array([[income, expenses, savings, loans]])
    scaled = scaler.transform(data)
    prediction = model.predict(scaled)
    return {"prediction": int(prediction[0])}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
