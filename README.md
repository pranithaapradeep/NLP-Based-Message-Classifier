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
<img width="1919" height="822" alt="Screenshot 2026-02-05 134532" src="https://github.com/user-attachments/assets/0bbfea2a-2ea2-46fd-9b05-ef0cf2c40854" />
<img width="1919" height="829" alt="Screenshot 2026-02-05 134510" src="https://github.com/user-attachments/assets/481f41a0-8e11-4a40-9a21-bedeb84781a9" />
<img width="1919" height="824" alt="Screenshot 2026-02-05 134456" src="https://github.com/user-attachments/assets/16fe52b7-514d-43b1-8a09-a418ead591a2" />
<img width="1913" height="823" alt="Screenshot 2026-02-05 134445" src="https://github.com/user-attachments/assets/820cac14-74b3-478a-80f9-5b7803457223" />
<img width="1918" height="812" alt="Screenshot 2026-02-05 134437" src="https://github.com/user-attachments/assets/b1475351-4f62-4fb2-9980-702b8440b30b" />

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
