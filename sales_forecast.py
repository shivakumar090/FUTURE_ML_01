import os
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

# Get absolute path of this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define correct paths
data_path = os.path.join(BASE_DIR, "data", "sales.csv")
output_dir = os.path.join(BASE_DIR, "outputs")
output_path = os.path.join(output_dir, "sales_forecast.png")

# Ensure outputs folder exists
os.makedirs(output_dir, exist_ok=True)

# Load data
data = pd.read_csv(data_path)

# Rename columns for Prophet
data = data.rename(columns={"date": "ds", "sales": "y"})

# Train model
model = Prophet()
model.fit(data)

# Create future dates
future = model.make_future_dataframe(periods=6, freq="M")

# Predict
forecast = model.predict(future)

# Plot and save
model.plot(forecast)
plt.title("Sales Forecast")
plt.savefig(output_path)
plt.show()
