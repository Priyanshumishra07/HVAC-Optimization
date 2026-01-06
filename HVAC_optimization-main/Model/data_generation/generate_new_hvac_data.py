import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class HVACDataGenerator:
    def __init__(self, csv_file_path):
        """
        Initialize the HVAC data generator with the original dataset
        """
        self.csv_file_path = csv_file_path
        self.df = None
        self.label_encoders = {}
        self.categorical_columns = [
            'zone_id', 'zone_type', 'zone_function', 'zone_orientation',
            'weather_condition', 'solar_presence', 'is_weekend', 'occupancy_level',
            'zoning_mode', 'merge_key_weather'
        ]
        self.numerical_columns = [
            'hour', 'day_of_week', 'zone_capacity', 'zone_area_sq_m',
            'occupancy_count', 'occupancy_pct', 'occupancy_t_minus_1h', 'occupancy_t_minus_2h',
            'departing_flights_next_2h', 'arriving_flights_next_2h', 'baseline_cooling_load',
            'load_t_minus_1h', 'standard_setpoint', 'adjusted_setpoint',
            'occupancy_t-1', 'cooling_load_t-1', 'rolling_avg_occupancy_3h',
            'rolling_max_occupancy_6h', 'rolling_std_cooling_3h', 'occupancy_delta',
            'occupancy_rate', 'hour_sin', 'hour_cos', 'day_of_week_sin', 'day_of_week_cos',
            'recommended_setpoint', 'sin_hour', 'cos_hour', 'sin_day_of_week', 'cos_day_of_week',
            'external_temperature', 'relative_humidity', 'solar_radiation', 'wind_speed',
            'dew_point', 'temperature_humidity_index'
        ]
        
    def load_and_prepare_data(self):
        """
        Load the original data and prepare it for analysis
        """
        print("Loading original data...")
        self.df = pd.read_csv(self.csv_file_path)
        
        # Convert timestamp to datetime
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'], dayfirst=True)
        self.df = self.df.sort_values('timestamp').reset_index(drop=True)
        
        # Remove the columns we don't want to generate
        columns_to_remove = ['predicted_cooling_load_kWh', 'optimized_cooling_load_kWh', 'actual_cooling_load_kWh']
        self.df = self.df.drop(columns=columns_to_remove, errors='ignore')
        
        print(f"Data shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        
        return self.df
    
    def analyze_patterns(self):
        """
        Analyze patterns in the data for generation
        """
        print("Analyzing data patterns...")
        
        # Analyze temporal patterns
        self.df['hour'] = self.df['timestamp'].dt.hour
        self.df['day_of_week'] = self.df['timestamp'].dt.dayofweek
        
        # Calculate statistics for numerical columns
        self.numerical_stats = {}
        for col in self.numerical_columns:
            if col in self.df.columns:
                self.numerical_stats[col] = {
                    'mean': self.df[col].mean(),
                    'std': self.df[col].std(),
                    'min': self.df[col].min(),
                    'max': self.df[col].max(),
                    'trend': self.df[col].diff().mean()
                }
        
        # Analyze categorical patterns
        self.categorical_patterns = {}
        for col in self.categorical_columns:
            if col in self.df.columns:
                value_counts = self.df[col].value_counts()
                self.categorical_patterns[col] = {
                    'values': value_counts.index.tolist(),
                    'probabilities': (value_counts / len(self.df)).tolist()
                }
        
        print("Pattern analysis completed!")
    
    def generate_temporal_features(self, start_date, num_records):
        """
        Generate temporal features based on patterns
        """
        timestamps = []
        hours = []
        days_of_week = []
        
        current_date = start_date
        
        for i in range(num_records):
            timestamps.append(current_date)
            hours.append(current_date.hour)
            days_of_week.append(current_date.weekday())
            
            # Add some randomness to time progression
            time_increment = timedelta(hours=1)
            if random.random() < 0.1:  # 10% chance to skip an hour
                time_increment = timedelta(hours=2)
            
            current_date += time_increment
        
        return timestamps, hours, days_of_week
    
    def generate_numerical_features(self, num_records, hours, days_of_week):
        """
        Generate numerical features based on learned patterns
        """
        generated_data = {}
        
        for col in self.numerical_columns:
            if col in self.df.columns:
                stats = self.numerical_stats[col]
                
                # Generate base values
                base_values = np.random.normal(stats['mean'], stats['std'], num_records)
                
                # Add temporal patterns
                if col in ['hour_sin', 'sin_hour']:
                    base_values = np.sin(2 * np.pi * np.array(hours) / 24)
                elif col in ['hour_cos', 'cos_hour']:
                    base_values = np.cos(2 * np.pi * np.array(hours) / 24)
                elif col in ['day_of_week_sin', 'sin_day_of_week']:
                    base_values = np.sin(2 * np.pi * np.array(days_of_week) / 7)
                elif col in ['day_of_week_cos', 'cos_day_of_week']:
                    base_values = np.cos(2 * np.pi * np.array(days_of_week) / 7)
                elif 'occupancy' in col.lower():
                    # Occupancy patterns - higher during day, lower at night
                    hour_factor = np.array(hours)
                    day_factor = np.array(days_of_week)
                    
                    # Peak hours (8-18) have higher occupancy
                    peak_hours = ((hour_factor >= 8) & (hour_factor <= 18)).astype(float)
                    weekend_factor = ((day_factor >= 5) & (day_factor <= 6)).astype(float) * 0.7
                    
                    base_values = base_values * (1 + 0.5 * peak_hours) * (1 - 0.3 * weekend_factor)
                
                # Ensure values are within reasonable bounds
                base_values = np.clip(base_values, stats['min'], stats['max'])
                generated_data[col] = base_values
        
        return generated_data
    
    def generate_categorical_features(self, num_records):
        """
        Generate categorical features based on learned patterns
        """
        generated_data = {}
        
        for col in self.categorical_columns:
            if col in self.df.columns:
                patterns = self.categorical_patterns[col]
                values = patterns['values']
                probabilities = patterns['probabilities']
                
                # Generate categorical values based on learned probabilities
                generated_values = np.random.choice(values, size=num_records, p=probabilities)
                generated_data[col] = generated_values
        
        return generated_data
    
    def generate_new_data(self, start_date=None, num_records=1000, output_file=None):
        """
        Generate new HVAC data based on learned patterns
        """
        if start_date is None:
            # Start from the last timestamp in the original data
            last_timestamp = self.df['timestamp'].max()
            start_date = last_timestamp + timedelta(hours=1)
        
        print(f"Generating {num_records} new records starting from {start_date}")
        
        # Generate temporal features
        timestamps, hours, days_of_week, months, days_of_year = self.generate_temporal_features(
            start_date, num_records
        )
        
        # Generate numerical features
        numerical_data = self.generate_numerical_features(num_records, hours, days_of_week)
        
        # Generate categorical features
        categorical_data = self.generate_categorical_features(num_records)
        
        # Combine all data
        new_data = {
            'timestamp': timestamps,
            'hour': hours,
            'day_of_week': days_of_week
        }
        
        # Add numerical features
        for col, values in numerical_data.items():
            new_data[col] = values
        
        # Add categorical features
        for col, values in categorical_data.items():
            new_data[col] = values
        
        # Create DataFrame
        new_df = pd.DataFrame(new_data)
        
        # Add derived features
        new_df['is_weekend'] = new_df['day_of_week'].isin([5, 6]).astype(str)
        
        # Ensure all required columns are present
        for col in self.df.columns:
            if col not in new_df.columns and col != 'timestamp':
                if col in self.numerical_columns:
                    new_df[col] = np.random.normal(0, 1, num_records)
                elif col in self.categorical_columns:
                    new_df[col] = 'Unknown'
        
        # Only reorder columns that exist in both DataFrames
        common_columns = [col for col in self.df.columns if col in new_df.columns]
        new_df = new_df[common_columns]
        
        print(f"Generated {len(new_df)} new records")
        
        # Save to file if specified
        if output_file:
            new_df.to_csv(output_file, index=False)
            print(f"Data saved to {output_file}")
        
        return new_df

def main():
    """
    Main function to generate new HVAC data
    """
    # Initialize generator
    generator = HVACDataGenerator('hvac_with_weather.csv')
    
    # Load and prepare data
    generator.load_and_prepare_data()
    
    # Analyze patterns
    generator.analyze_patterns()
    
    # Generate new data
    # You can specify a custom start date or let it start from the last timestamp
    start_date = datetime(2024, 12, 1, 0, 0, 0)  # Custom start date
    
    new_data = generator.generate_new_data(
        start_date=start_date,
        num_records=5000,  # Generate 5000 new records
        output_file='generated_hvac_data.csv'  # Save to file
    )
    
    print("\nGenerated data preview:")
    print(new_data.head())
    print(f"\nGenerated data shape: {new_data.shape}")
    
    return new_data

if __name__ == "__main__":
    # Generate new data
    new_data = main()
    
    # You can also access the data as a variable
    print(f"\nNew data variable contains {len(new_data)} records")
    print("Columns in generated data:", list(new_data.columns))