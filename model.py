import requests
import pandas as pd

from datetime import date, timedelta
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.model_selection import train_test_split


class WeatherPredictionModel:

    def __init__(self):
        self.temp_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        )

        self.rain_model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        )

        self.is_trained = False
        self.city = None

    # Find any city
    def get_coordinates(self, city):

        url = "https://geocoding-api.open-meteo.com/v1/search"

        response = requests.get(
            url,
            params={
                "name": city.strip(),
                "count": 10,
                "language": "en",
                "format": "json"
            },
            timeout=30
        )

        response.raise_for_status()

        results = response.json().get("results", [])

        if not results:
            raise ValueError(
                f"City '{city}' not found. Check spelling."
            )

        # Prefer exact city-name match
        exact = [
            item for item in results
            if item.get("name", "").lower() == city.strip().lower()
        ]

        selected = exact[0] if exact else results[0]

        return (
            selected["latitude"],
            selected["longitude"],
            selected["name"],
            selected.get("country", "Unknown")
        )

    # Download historical weather
    def download_historical_data(self, city):

        lat, lon, city_name, country = self.get_coordinates(city)

        end_date = date.today() - timedelta(days=5)
        start_date = date(2015, 1, 1)

        url = "https://archive-api.open-meteo.com/v1/archive"

        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": (
                "temperature_2m_mean,"
                "temperature_2m_max,"
                "temperature_2m_min,"
                "relative_humidity_2m_mean,"
                "wind_speed_10m_mean,"
                "precipitation_sum"
            ),
            "timezone": "auto"
        }

        response = requests.get(
            url,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        daily = response.json()["daily"]

        df = pd.DataFrame(daily)
        df = df.dropna()

        if df.empty:
            raise ValueError("No historical data available.")

        df.to_csv("historical_weather.csv", index=False)

        self.city = city_name

        return df

    # Train ML models
    def train(self, city):

        df = self.download_historical_data(city)

        features = [
            "temperature_2m_mean",
            "relative_humidity_2m_mean",
            "wind_speed_10m_mean",
            "precipitation_sum"
        ]

        df["next_temperature"] = (
            df["temperature_2m_max"].shift(-1)
        )

        df["next_rain"] = (
            df["precipitation_sum"].shift(-1) > 0.1
        ).astype(int)

        df = df.dropna()

        X = df[features]
        y_temp = df["next_temperature"]
        y_rain = df["next_rain"]

        if len(df) < 100:
            raise ValueError("Not enough historical records.")

        # Keep chronological order for testing
        split_index = int(len(df) * 0.8)

        X_train = X.iloc[:split_index]
        X_test = X.iloc[split_index:]

        y_train = y_temp.iloc[:split_index]
        y_test = y_temp.iloc[split_index:]

        self.temp_model.fit(X_train, y_train)

        temp_predictions = self.temp_model.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            temp_predictions
        )

        # Rain model
        self.rain_model.fit(
            X.iloc[:split_index],
            y_rain.iloc[:split_index]
        )

        rain_predictions = self.rain_model.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_rain.iloc[split_index:],
            rain_predictions
        )

        self.is_trained = True

        return {
            "city": self.city,
            "records": len(df),
            "mae": round(float(mae), 2),
            "accuracy": round(float(accuracy * 100), 2)
        }

    # Predict next day
    def predict_next_day(
        self,
        temperature,
        humidity,
        wind_speed,
        precipitation=0
    ):

        if not self.is_trained:
            raise ValueError("Train model first.")

        features = pd.DataFrame([{
            "temperature_2m_mean": temperature,
            "relative_humidity_2m_mean": humidity,
            "wind_speed_10m_mean": wind_speed,
            "precipitation_sum": precipitation
        }])

        predicted_temp = self.temp_model.predict(
            features
        )[0]

        probabilities = self.rain_model.predict_proba(
            features
        )[0]

        classes = list(self.rain_model.classes_)

        if 1 in classes:
            rain_probability = (
                probabilities[classes.index(1)] * 100
            )
        else:
            rain_probability = 0

        return {
            "temperature": round(float(predicted_temp), 1),
            "rain_probability": round(float(rain_probability), 1)
        }


# Test model
if __name__ == "__main__":

    model = WeatherPredictionModel()

    city = input("Enter any city name: ")

    try:
        print("\nDownloading historical data...")

        result = model.train(city)

        print("\nMODEL TRAINED SUCCESSFULLY")
        print("City:", result["city"])
        print("Records:", result["records"])
        print("Temperature MAE:", result["mae"], "°C")
        print("Rain Model Accuracy:", result["accuracy"], "%")

    except Exception as e:
        print("Error:", e)