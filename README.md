# Spam Message Classification System

## Setup Instructions

1. Download the UCI SMS Spam Collection dataset:
   - Go to: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
   - Download the SMSSpamCollection.csv file
   - Place it in the data/ folder

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Train the models:
   ```
   python model_training.py
   ```

4. Run the Streamlit app:
   ```
   streamlit run app.py
   ```

## Files
- `model_training.py`: Trains and evaluates models
- `app.py`: Streamlit web application
- `requirements.txt`: Required packages
- `data/`: Dataset folder