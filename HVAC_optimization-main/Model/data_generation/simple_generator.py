#!/usr/bin/env python3
"""
Simplified HVAC data generator with append functionality
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

def generate_new_hvac_data(csv_file_path, num_records=1000, output_file=None, append_mode=False):
    """
    Generate new HVAC data based on the original dataset
    
    Args:
        csv_file_path: Path to original data file
        num_records: Number of records to generate
        output_file: File to save/append data to
        append_mode: If True, append to existing file. If False, create new file.
    """
    print("Loading original data...")
    df = pd.read_csv(csv_file_path)
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], dayfirst=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Remove the columns we don't want to generate
    columns_to_remove = ['predicted_cooling_load_kWh', 'optimized_cooling_load_kWh', 'actual_cooling_load_kWh']
    df = df.drop(columns=columns_to_remove, errors='ignore')
    
    print(f"Original data shape: {df.shape}")
    
    # Determine start date for new data
    if append_mode and output_file and os.path.exists(output_file):
        # If appending and file exists, start from the last timestamp in the existing file
        existing_df = pd.read_csv(output_file)
        existing_df['timestamp'] = pd.to_datetime(existing_df['timestamp'])
        last_timestamp = existing_df['timestamp'].max()
        start_date = last_timestamp + timedelta(hours=1)
        print(f"Appending to existing file. Starting from: {start_date}")
    else:
        # If creating new file or file doesn't exist, start from the last timestamp in original data
        last_timestamp = df['timestamp'].max()
        start_date = last_timestamp + timedelta(hours=1)
        print(f"Creating new file. Starting from: {start_date}")
    
    print(f"Generating {num_records} new records starting from {start_date}")
    
    # Generate new timestamps
    timestamps = []
    current_date = start_date
    for i in range(num_records):
        timestamps.append(current_date)
        current_date += timedelta(hours=1)
    
    # Create new data based on patterns from original data
    new_data = {}
    
    # Generate temporal features
    new_data['timestamp'] = timestamps
    new_data['hour'] = [t.hour for t in timestamps]
    new_data['day_of_week'] = [t.weekday() for t in timestamps]
    
    # Generate numerical features based on original data patterns
    for col in df.columns:
        if col not in ['timestamp', 'hour', 'day_of_week'] and df[col].dtype in ['int64', 'float64']:
            # Use statistics from original data
            mean_val = df[col].mean()
            std_val = df[col].std()
            min_val = df[col].min()
            max_val = df[col].max()
            
            # Generate values with some randomness
            values = np.random.normal(mean_val, std_val, num_records)
            values = np.clip(values, min_val, max_val)
            new_data[col] = values
    
    # Generate categorical features
    for col in df.columns:
        if col not in ['timestamp', 'hour', 'day_of_week'] and df[col].dtype == 'object':
            # Get unique values and their frequencies
            value_counts = df[col].value_counts()
            values = value_counts.index.tolist()
            probabilities = (value_counts / len(df)).tolist()
            
            # Generate categorical values based on original frequencies
            new_data[col] = np.random.choice(values, size=num_records, p=probabilities)
    
    # Create DataFrame
    new_df = pd.DataFrame(new_data)
    
    # Add derived features
    new_df['is_weekend'] = new_df['day_of_week'].isin([5, 6]).astype(str)
    
    print(f"Generated {len(new_df)} new records")
    print(f"New data shape: {new_df.shape}")
    
    # Save to file if specified
    if output_file:
        if append_mode and os.path.exists(output_file):
            # Append to existing file
            new_df.to_csv(output_file, mode='a', header=False, index=False)
            print(f"Appended {len(new_df)} records to {output_file}")
            
            # Read the updated file to show total records
            updated_df = pd.read_csv(output_file)
            print(f"Total records in {output_file}: {len(updated_df)}")
        else:
            # Create new file
            new_df.to_csv(output_file, index=False)
            print(f"Created new file {output_file} with {len(new_df)} records")
    
    return new_df

def main():
    """
    Main function to generate new HVAC data
    """
    # Example 1: Create new file (original behavior)
    print("="*50)
    print("EXAMPLE 1: Creating new file")
    print("="*50)
    
    new_data_1 = generate_new_hvac_data(
        csv_file_path='../hvac_with_weather.csv',
        num_records=1000,  # Generate 1000 new records
        output_file='new_generated_data.csv',  # Create new file
        append_mode=False  # Create new file
    )
    
    # Example 2: Append to existing file
    print("\n" + "="*50)
    print("EXAMPLE 2: Appending to existing file")
    print("="*50)
    
    new_data_2 = generate_new_hvac_data(
        csv_file_path='../hvac_with_weather.csv',
        num_records=500,  # Generate 500 more records
        output_file='generated_hvac_data.csv',  # Append to existing file
        append_mode=True  # Append mode
    )
    
    # Example 3: Generate data as variable only (no file)
    print("\n" + "="*50)
    print("EXAMPLE 3: Generate data as variable only")
    print("="*50)
    
    new_data_3 = generate_new_hvac_data(
        csv_file_path='../hvac_with_weather.csv',
        num_records=200,  # Generate 200 records
        output_file=None,  # No file saved
        append_mode=False
    )
    
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Example 1: {len(new_data_1)} records in new file")
    print(f"Example 2: {len(new_data_2)} records appended to existing file")
    print(f"Example 3: {len(new_data_3)} records in variable only")
    
    # Check that excluded columns are not present
    excluded_columns = ['predicted_cooling_load_kWh', 'optimized_cooling_load_kWh', 'actual_cooling_load_kWh']
    missing_columns = [col for col in excluded_columns if col not in new_data_1.columns]
    print(f"\nExcluded columns (as requested): {missing_columns}")
    
    return new_data_1, new_data_2, new_data_3

if __name__ == "__main__":
    # Generate new data
    data1, data2, data3 = main()
    
    # You can also access the data as variables
    print(f"\nData variables contain:")
    print(f"- data1: {len(data1)} records")
    print(f"- data2: {len(data2)} records")
    print(f"- data3: {len(data3)} records")
    print("Data generation completed successfully!")
    
    print("\n" + "="*50)
    print("USAGE INSTRUCTIONS:")
    print("="*50)
    print("1. To create a new file:")
    print("   generate_new_hvac_data(csv_file_path, num_records, output_file, append_mode=False)")
    print()
    print("2. To append to existing file:")
    print("   generate_new_hvac_data(csv_file_path, num_records, output_file, append_mode=True)")
    print()
    print("3. To generate data as variable only:")
    print("   generate_new_hvac_data(csv_file_path, num_records, output_file=None)") 