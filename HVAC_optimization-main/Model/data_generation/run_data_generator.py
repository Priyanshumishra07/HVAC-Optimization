#!/usr/bin/env python3
"""
Simple script to run the HVAC data generator
"""

from generate_new_hvac_data import HVACDataGenerator
from datetime import datetime
import pandas as pd

def generate_new_data_example():
    """
    Example of how to use the HVAC data generator
    """
    
    # Initialize the generator
    generator = HVACDataGenerator('hvac_with_weather.csv')
    
    # Load and analyze the original data
    print("Step 1: Loading and analyzing original data...")
    generator.load_and_prepare_data()
    generator.analyze_patterns()
    
    # Generate new data
    print("\nStep 2: Generating new data...")
    
    # Option 1: Generate data starting from a specific date
    start_date = datetime(2024, 12, 1, 0, 0, 0)
    new_data_1 = generator.generate_new_data(
        start_date=start_date,
        num_records=1000,
        output_file='generated_hvac_data_1.csv'
    )
    
    # Option 2: Generate data continuing from the last timestamp
    new_data_2 = generator.generate_new_data(
        start_date=None,  # Will start from last timestamp + 1 hour
        num_records=2000,
        output_file='generated_hvac_data_2.csv'
    )
    
    # Option 3: Generate data and save as variable only (no file)
    new_data_3 = generator.generate_new_data(
        start_date=datetime(2024, 12, 15, 0, 0, 0),
        num_records=500,
        output_file=None  # No file saved
    )
    
    print("\nStep 3: Summary of generated data:")
    print(f"Dataset 1: {len(new_data_1)} records saved to 'generated_hvac_data_1.csv'")
    print(f"Dataset 2: {len(new_data_2)} records saved to 'generated_hvac_data_2.csv'")
    print(f"Dataset 3: {len(new_data_3)} records in variable 'new_data_3'")
    
    # Show preview of generated data
    print("\nPreview of generated data (first 5 rows):")
    print(new_data_1.head())
    
    print("\nColumns in generated data:")
    print(list(new_data_1.columns))
    
    # Check that predicted and optimized cooling load columns are NOT present
    excluded_columns = ['predicted_cooling_load_kWh', 'optimized_cooling_load_kWh', 'actual_cooling_load_kWh']
    missing_columns = [col for col in excluded_columns if col not in new_data_1.columns]
    print(f"\nExcluded columns (as requested): {missing_columns}")
    
    return new_data_1, new_data_2, new_data_3

if __name__ == "__main__":
    # Run the example
    data1, data2, data3 = generate_new_data_example()
    
    print("\n" + "="*50)
    print("Data generation completed successfully!")
    print("="*50)
    
    # You can now use data1, data2, data3 as variables in your code
    print(f"\nYou can now use these variables:")
    print(f"- data1: {len(data1)} records")
    print(f"- data2: {len(data2)} records") 
    print(f"- data3: {len(data3)} records")