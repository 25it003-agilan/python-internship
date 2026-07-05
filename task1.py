import requests
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime, timedelta
import numpy as np

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

class WeatherDashboard:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "http://api.openweathermap.org/data/2.5"
        self.cities = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata']
        self.data = []
    
    def fetch_current_weather(self, city):
        """Fetch current weather data for a city"""
        url = f"{self.base_url}/weather"
        params = {
            'q': city,
            'appid': self.api_key,
            'units': 'metric'  # Celsius
        }
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data for {city}: {e}")
            return None
    
    def fetch_forecast(self, city):
        """Fetch 5-day forecast for a city"""
        url = f"{self.base_url}/forecast"
        params = {
            'q': city,
            'appid': self.api_key,
            'units': 'metric',
            'cnt': 40  # 5 days * 8 readings per day
        }
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching forecast for {city}: {e}")
            return None
    
    def collect_data(self):
        """Collect weather data from all cities"""
        print("Fetching weather data...")
        
        for city in self.cities:
            current = self.fetch_current_weather(city)
            if current:
                self.data.append({
                    'city': city,
                    'temperature': current['main']['temp'],
                    'humidity': current['main']['humidity'],
                    'pressure': current['main']['pressure'],
                    'wind_speed': current['wind']['speed'],
                    'description': current['weather'][0]['description'],
                    'feels_like': current['main']['feels_like']
                })
        
        self.df = pd.DataFrame(self.data)
        print(f"Data collected for {len(self.data)} cities")
        return self.df
    
    def create_dashboard(self):
        """Create visualization dashboard"""
        fig = plt.figure(figsize=(16, 12))
        fig.suptitle('Weather Data Analytics Dashboard', fontsize=20, fontweight='bold', y=0.98)
        
        # Plot 1: Temperature Comparison (Bar Chart)
        plt.subplot(2, 2, 1)
        colors = sns.color_palette('husl', len(self.df))
        bars = plt.bar(self.df['city'], self.df['temperature'], color=colors, edgecolor='black', alpha=0.8)
        plt.title('Temperature Comparison Across Cities (°C)', fontsize=14, fontweight='bold')
        plt.xlabel('City', fontsize=12)
        plt.ylabel('Temperature (°C)', fontsize=12)
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}°C', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Humidity Comparison (Bar Chart)
        plt.subplot(2, 2, 2)
        bars2 = plt.bar(self.df['city'], self.df['humidity'], color='skyblue', edgecolor='black', alpha=0.8)
        plt.title('Humidity Comparison Across Cities (%)', fontsize=14, fontweight='bold')
        plt.xlabel('City', fontsize=12)
        plt.ylabel('Humidity (%)', fontsize=12)
        plt.xticks(rotation=45)
        
        for bar in bars2:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.0f}%', ha='center', va='bottom', fontweight='bold')
        
        # Plot 3: Wind Speed vs Temperature (Scatter Plot)
        plt.subplot(2, 2, 3)
        scatter = plt.scatter(self.df['temperature'], self.df['wind_speed'], 
                             s=100, c=self.df['humidity'], cmap='YlOrRd', 
                             edgecolors='black', linewidth=1, alpha=0.7)
        plt.colorbar(scatter, label='Humidity (%)')
        plt.title('Wind Speed vs Temperature', fontsize=14, fontweight='bold')
        plt.xlabel('Temperature (°C)', fontsize=12)
        plt.ylabel('Wind Speed (m/s)', fontsize=12)
        
        # Add city labels to points
        for i, row in self.df.iterrows():
            plt.annotate(row['city'], (row['temperature'], row['wind_speed']),
                        textcoords="offset points", xytext=(5,5), fontsize=9)
        
        # Plot 4: Weather Conditions (Horizontal Bar Chart)
        plt.subplot(2, 2, 4)
        weather_desc = self.df['description'].value_counts()
        colors4 = sns.color_palette('Set2', len(weather_desc))
        bars4 = plt.barh(weather_desc.index, weather_desc.values, color=colors4, edgecolor='black', alpha=0.8)
        plt.title('Weather Conditions Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Number of Cities', fontsize=12)
        plt.ylabel('Weather Condition', fontsize=12)
        
        for bar in bars4:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{int(width)}', ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('weather_dashboard.png', dpi=300, bbox_inches='tight')
        print("Dashboard saved as 'weather_dashboard.png'")
        plt.show()
    
    def create_forecast_visualization(self, city):
        """Create forecast visualization for a specific city"""
        forecast_data = self.fetch_forecast(city)
        
        if not forecast_data:
            print(f"No forecast data available for {city}")
            return
        
        # Extract forecast data
        timestamps = []
        temperatures = []
        humidities = []
        
        for item in forecast_data['list']:
            timestamps.append(datetime.fromtimestamp(item['dt']))
            temperatures.append(item['main']['temp'])
            humidities.append(item['main']['humidity'])
        
        # Create forecast dashboard
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        fig.suptitle(f'5-Day Weather Forecast for {city}', fontsize=16, fontweight='bold')
        
        # Temperature forecast
        ax1.plot(timestamps, temperatures, marker='o', linewidth=2, color='red', markersize=6)
        ax1.set_title('Temperature Forecast (°C)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Date/Time', fontsize=12)
        ax1.set_ylabel('Temperature (°C)', fontsize=12)
        ax1.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        # Humidity forecast
        ax2.plot(timestamps, humidities, marker='s', linewidth=2, color='blue', markersize=6)
        ax2.set_title('Humidity Forecast (%)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date/Time', fontsize=12)
        ax2.set_ylabel('Humidity (%)', fontsize=12)
        ax2.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{city}_forecast.png', dpi=300, bbox_inches='tight')
        print(f"Forecast saved as '{city}_forecast.png'")
        plt.show()

def main():
    # Replace with your OpenWeatherMap API key
    API_KEY = 'YOUR_API_KEY_HERE'
    
    if API_KEY == 'YOUR_API_KEY_HERE':
        print("Please replace 'YOUR_API_KEY_HERE' with your actual OpenWeatherMap API key")
        print("Get your free API key from: https://openweathermap.org/api")
        return
    
    # Create dashboard instance
    dashboard = WeatherDashboard(API_KEY)
    
    # Collect data
    dashboard.collect_data()
    
    # Display collected data
    print("\nCollected Weather Data:")
    print(dashboard.df.to_string(index=False))
    
    # Create main dashboard
    dashboard.create_dashboard()
    
    # Create forecast for first city
    if dashboard.cities:
        dashboard.create_forecast_visualization(dashboard.cities[0])

if __name__ == "__main__":
    main()