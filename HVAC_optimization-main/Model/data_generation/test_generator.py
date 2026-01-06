#!/usr/bin/env python3
"""
Simple test script for the HVAC data generator
"""

import sys
import traceback

try:
    from generate_new_hvac_data import HVACDataGenerator
    from datetime import datetime
    
    print("Starting HVAC data generator test...")
    
    # Initialize generator
    generator = HVACDataGenerator('hvac_with_weather.csv')
    
    # Load data
    print("Loading data...")
    df = generator.load_and_prepare_data()
    print(f"Loaded data shape: {df.shape}")
    
    # Analyze patterns
    print("Analyzing patterns...")
    generator.analyze_patterns()
    
    # Generate new data
    print("Generating new data...")
    start_date = datetime(2024, 12, 1, 0, 0, 0)
    
    new_data = generator.generate_new_data(
        start_date=start_date,
        num_records=100,  # Small number for testing
        output_file='test_generated_data.csv'
    )
    
    print(f"Successfully generated {len(new_data)} records!")
    print(f"Data shape: {new_data.shape}")
    print(f"Columns: {list(new_data.columns)}")
    
    # Check that excluded columns are not present
    excluded_columns = ['predicted_cooling_load_kWh', 'optimized_cooling_load_kWh', 'actual_cooling_load_kWh']
    missing_columns = [col for col in excluded_columns if col not in new_data.columns]
    print(f"Excluded columns (as requested): {missing_columns}")
    
    print("\nFirst 3 rows of generated data:")
    print(new_data.head(3))
    
    print("\nTest completed successfully!")
    
except Exception as e:
    print(f"Error occurred: {e}")
    print("Full traceback:")
    traceback.print_exc()
    sys.exit(1)