# HVAC Optimization with PatchTST Model

This repository contains an advanced HVAC load prediction and optimization system using the PatchTST (Patch Time Series Transformer) model.

## 🏗️ Project Structure

```
model_2/
├── Model/
│   ├── HVAC_model_PatchTST.ipynb          # Main model implementation notebook
│   ├── patchtst_occupancy_cooling_model.pkl # Trained PatchTST model
│   ├── scaler (1).pkl                     # Data scaler for preprocessing
│   ├── label_encoders (1).pkl             # Label encoders for categorical variables
│   ├── hvac_with_weather.csv              # Combined dataset with weather and HVAC data
│   ├── data_generation/                   # Data generation tools
│   │   ├── simple_generator.py            # Main data generator script
│   │   ├── generated_hvac_data.csv        # Generated synthetic data
│   │   ├── requirements_generator.txt     # Dependencies for data generation
│   │   └── test_generator.py              # Test script for data generation
│   └── seperate datasets/                 # Separate datasets
│       ├── synthetic_airport_weather.csv  # Weather data
│       └── hvac_features_final_engineered.csv # Engineered features
```

## 🚀 Key Features

### 1. **PatchTST Model Implementation**
- **Architecture**: Patch Time Series Transformer for time series prediction
- **Input**: 46 features × 48 time steps
- **Output**: 3 target variables (cooling load predictions)
- **Performance**: R² scores of 0.37-0.45 with strong correlation coefficients

### 2. **Data Generation System**
- **Automatic data generation** based on learned patterns
- **Append mode** to update existing CSV files
- **Excludes target columns** (predicted/optimized/actual cooling load)
- **Maintains data quality** and statistical patterns

### 3. **Model Performance**
| Target Variable | MAE | RMSE | R² | Pearson r |
|----------------|-----|------|----|-----------|
| predicted_cooling_load_kWh | 24.32 | 31.62 | 0.371 | 0.609 |
| optimized_cooling_load_kWh | 25.91 | 33.98 | 0.454 | 0.673 |
| actual_cooling_load_kWh | 26.30 | 34.31 | 0.448 | 0.669 |

## 📊 Data Generation Usage

### Quick Start
```bash
cd Model/data_generation
python simple_generator.py
```

### Custom Usage
```python
from simple_generator import generate_new_hvac_data

# Append to existing file
new_data = generate_new_hvac_data(
    csv_file_path='../hvac_with_weather.csv',
    num_records=1000,
    output_file='generated_hvac_data.csv',
    append_mode=True
)
```

### Available Modes
1. **Create new file**: `append_mode=False`
2. **Append to existing**: `append_mode=True`
3. **Variable only**: `output_file=None`

## 🔧 Installation

```bash
# Install dependencies
pip install -r Model/data_generation/requirements_generator.txt

# For model training (additional dependencies)
pip install tsai torch transformers
```

## 📈 Model Architecture

- **Framework**: TSai library with PatchTST
- **Context Window**: 48 time steps
- **Forecast Horizon**: 1 step ahead
- **Features**: 46 input features including weather, occupancy, and zone data
- **Training**: 80/20 train-validation split with MSE loss

## 🎯 Key Advantages

1. **Superior Performance**: PatchTST architecture outperforms traditional models
2. **Multi-target Prediction**: Predicts 3 different cooling load variables simultaneously
3. **Comprehensive Features**: Uses weather, occupancy, and zone data
4. **Automatic Data Generation**: Maintains data quality for continuous training
5. **Scalable**: Easy to extend and modify for different HVAC systems

## 📝 Files Description

- **`HVAC_model_PatchTST.ipynb`**: Complete model implementation and training
- **`patchtst_occupancy_cooling_model.pkl`**: Trained model (7.9MB)
- **`simple_generator.py`**: Main data generation script with append functionality
- **`generated_hvac_data.csv`**: Synthetic data for testing and training

## 🤝 Contributing

This project is part of a collaborative effort to improve HVAC optimization using advanced machine learning techniques.

## 📄 License

This project is open source and available under the MIT License.

---

**Repository**: [https://github.com/SmitBangare/HVAC_optimization](https://github.com/SmitBangare/HVAC_optimization)

**Model Performance**: Achieves significant improvements over baseline models with R² scores around 0.37-0.45 and strong correlation coefficients (0.61-0.67).

