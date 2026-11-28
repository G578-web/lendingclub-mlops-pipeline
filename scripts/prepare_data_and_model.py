import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

print("Loading data in chunks to manage memory limits...")
columns_to_keep = ['loan_amnt', 'term', 'int_rate', 'annual_inc', 'dti', 'loan_status']
finished_statuses = ['Fully Paid', 'Charged Off', 'Default']

# Read the CSV in chunks of 50k rows
chunk_iterator = pd.read_csv('accepted_2007_to_2018Q4.csv', usecols=columns_to_keep, chunksize=50000)

valid_rows = []
rows_collected = 0

for chunk in chunk_iterator:
    # Drop missing values
    chunk = chunk.dropna()
    # Filter for completed loans only
    chunk = chunk[chunk['loan_status'].isin(finished_statuses)]

    valid_rows.append(chunk)
    rows_collected += len(chunk)

    # Stop reading once we reach the required amount of data
    if rows_collected >= 10000:
        print(f"Collected {rows_collected} valid rows. Stopping reader.")
        break

# Combine the chunks into a single dataframe
df = pd.concat(valid_rows, ignore_index=True)

print("Mapping target variable to 1 (Paid) and 0 (Default)...")
status_mapping = {'Fully Paid': 1, 'Charged Off': 0, 'Default': 0}
df['loan_status'] = df['loan_status'].map(status_mapping)

print("Cleaning the 'term' column...")
df['term'] = df['term'].astype(str).str.extract(r'(\d+)').astype(float)

print("Sampling 6,500 rows for the pipeline...")
df_mini = df.sample(n=6500, random_state=67)

# Split the dataset three ways:
#   5000 -> labeled training seed (initial model + training_data.csv)
#   1000 -> labeled "incoming" pool, fed into retraining one increment at a time
#    500 -> label-free inference data (ingestion/prediction batches)
df_train = df_mini.iloc[:5000]
df_incoming = df_mini.iloc[5000:6000]
df_inference = df_mini.iloc[6000:]

print("Training the Random Forest model on many rows...")
features = ['loan_amnt', 'term', 'int_rate', 'annual_inc', 'dti']
X = df_train[features]
y = df_train['loan_status']

# Split training data into train/test for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate on held-out test set
print("\n--- Model Evaluation on Test Set ---")
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=['Default (0)', 'Fully Paid (1)']))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("-----------------------------------\n")

print("Saving model artifact...")
os.makedirs('model_service', exist_ok=True)
joblib.dump(model, 'model_service/model.pkl')

os.makedirs('data', exist_ok=True)

# Labeled training seed for the training DAG (kept WITH the target column).
training_cols = features + ['loan_status']
training_path = 'data/training_data.csv'
df_train[training_cols].to_csv(training_path, index=False)
print(f"Saved {len(df_train)} labeled training rows to {training_path}")

# Labeled "incoming" pool: the training DAG folds one increment into the
# training set per run, so each retrain actually sees new labeled data.
incoming_dir = 'data/incoming_data'
os.makedirs(incoming_dir, exist_ok=True)
n_increments = 5
incoming = df_incoming[training_cols].reset_index(drop=True)
step = -(-len(incoming) // n_increments)  # ceiling division
for i in range(n_increments):
    chunk = incoming.iloc[i * step:(i + 1) * step]
    if chunk.empty:
        continue
    chunk.to_csv(os.path.join(incoming_dir, f'increment_{i + 1:02d}.csv'), index=False)
print(f"Saved {len(incoming)} labeled rows as {n_increments} increments in {incoming_dir}/")

print("Generating inference dataset...")
# Remove the target variable so the API can predict it later
df_inference_no_labels = df_inference.drop(columns=['loan_status'])
inference_path = 'data/inference.csv'
df_inference_no_labels.to_csv(inference_path, index=False)
print(f"Saved {len(df_inference_no_labels)} inference rows to {inference_path}")
print("Next: split into 10-row ingestion files, e.g.")
print(f"  python scripts/split_data.py {inference_path} data/raw_data 30")

print("Script execution complete. Model and data generated successfully.")
