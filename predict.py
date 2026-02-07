import pandas as  pd
import joblib

# load trained model
model = joblib.load("travel_time_model.pkl")

sample_input = {
    "distance_km" : 22.5,
    "average_speed_kmph" : 100.4,
    "time_of_day" : 1,
    "traffic_density_level": 2
}

input_df = pd.DataFrame([sample_input])

prediction= model.predict(input_df)
print("Predictied Time travel(minutes):",round(prediction[0],2))