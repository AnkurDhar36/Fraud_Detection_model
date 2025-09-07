import pandas as pd
import numpy as np
import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import lightgbm as lgb
import warnings

# Suppress warnings for a cleaner output
warnings.filterwarnings('ignore')

def generate_transactions_dataset(
    num_customers=1000,
    num_terminals=200,
    num_transactions=500000,
    start_date="2024-01-01",
    days=90
):
    """
    Generates a synthetic transaction dataset based on the rules provided in the PDF document.
    """
    print("Step 1: Generating base transaction data... 📈")
    start_time = datetime.datetime.strptime(start_date, "%Y-%m-%d")
    end_time = start_time + datetime.timedelta(days=days)

    # Generate lists of unique customer and terminal IDs [cite: 25, 26]
    customer_ids = np.arange(1, num_customers + 1)
    terminal_ids = np.arange(1, num_terminals + 1)

    # Create a base DataFrame of transactions
    df = pd.DataFrame({
        'TRANSACTION_ID': np.arange(1, num_transactions + 1),
        'CUSTOMER_ID': np.random.choice(customer_ids, size=num_transactions),
        'TERMINAL_ID': np.random.choice(terminal_ids, size=num_transactions),
        'TX_DATETIME': [start_time + datetime.timedelta(seconds=s) for s in np.random.randint(0, int((end_time - start_time).total_seconds()), num_transactions)],
        'TX_AMOUNT': np.round(np.random.lognormal(mean=2.5, sigma=1, size=num_transactions) + 1, 2),
        'TX_FRAUD': 0  # Initialize all as non-fraudulent [cite: 28]
    })
    df = df.sort_values('TX_DATETIME').reset_index(drop=True)

    print("Step 2: Applying fraud scenarios based on the document rules... 🕵️")
    # Scenario 1: Any transaction with an amount > 220 is fraud [cite: 7]
    df.loc[df['TX_AMOUNT'] > 220, 'TX_FRAUD'] = 1

    # Scenario 2: Compromised Terminals
    # Every day, two random terminals are compromised for the next 28 days [cite: 10, 11]
    compromised_terminals = {}
    for day in range(days):
        current_date = start_time + datetime.timedelta(days=day)
        chosen_terminals = np.random.choice(terminal_ids, size=2, replace=False)
        compromised_until = current_date + datetime.timedelta(days=28)
        for terminal in chosen_terminals:
            compromised_terminals[terminal] = compromised_until

    for terminal_id, compromised_until in compromised_terminals.items():
        start_compromise = compromised_until - datetime.timedelta(days=28)
        df.loc[(df['TERMINAL_ID'] == terminal_id) &
               (df['TX_DATETIME'] >= start_compromise) &
               (df['TX_DATETIME'] <= compromised_until), 'TX_FRAUD'] = 1

    # Scenario 3: Compromised Customers
    # Every day, three random customers are selected. For the next 14 days, 1/3 of their transactions are fraudulent and the amount is multiplied by 5 [cite: 14, 15]
    compromised_customers = {}
    for day in range(days):
        current_date = start_time + datetime.timedelta(days=day)
        chosen_customers = np.random.choice(customer_ids, size=3, replace=False)
        compromised_until = current_date + datetime.timedelta(days=14)
        for customer in chosen_customers:
            compromised_customers[customer] = compromised_until

    for customer_id, compromised_until in compromised_customers.items():
        start_compromise = compromised_until - datetime.timedelta(days=14)
        customer_transactions_idx = df[(df['CUSTOMER_ID'] == customer_id) &
                                       (df['TX_DATETIME'] >= start_compromise) &
                                       (df['TX_DATETIME'] <= compromised_until)].index
        
        if not customer_transactions_idx.empty:
            num_fraud_tx = len(customer_transactions_idx) // 3
            fraudulent_indices = np.random.choice(customer_transactions_idx, size=num_fraud_tx, replace=False)
            df.loc[fraudulent_indices, 'TX_FRAUD'] = 1
            df.loc[fraudulent_indices, 'TX_AMOUNT'] *= 5

    print(f"Data generation complete. Total fraudulent transactions: {df['TX_FRAUD'].sum()} ({df['TX_FRAUD'].mean() * 100:.2f}%)\n")
    return df

# --- Main Script Logic ---

# 1. Generate the Dataset
# This creates the data based on the rules specified in the PDF [cite: 6]
transactions_df = generate_transactions_dataset()

# 2. Feature Engineering
print("Step 3: Engineering new features to capture transaction patterns... 🛠️")
# Extract time-based features
transactions_df['TX_HOUR'] = transactions_df['TX_DATETIME'].dt.hour
transactions_df['TX_DAY_OF_WEEK'] = transactions_df['TX_DATETIME'].dt.dayofweek

# Create features that track the spending habits of customers, as suggested in the document [cite: 18]
# And features to track terminal activity, as suggested for compromised terminals [cite: 13]
transactions_df_indexed = transactions_df.set_index('TX_DATETIME')
transactions_df['CUSTOMER_AVG_SPEND_7D'] = transactions_df_indexed.groupby('CUSTOMER_ID')['TX_AMOUNT'].rolling('7d').mean().values
transactions_df['CUSTOMER_TX_COUNT_7D'] = transactions_df_indexed.groupby('CUSTOMER_ID')['TRANSACTION_ID'].rolling('7d').count().values
transactions_df['TERMINAL_TX_COUNT_7D'] = transactions_df_indexed.groupby('TERMINAL_ID')['TRANSACTION_ID'].rolling('7d').count().values

# Fill any NaN values that result from the rolling windows (e.g., for the first few transactions)
transactions_df.fillna(0, inplace=True)
print("Feature engineering complete.\n")

# 3. Data Preparation
print("Step 4: Preparing data for training the model... 🧹")
# Define which columns are features and which one is the target
features = [
    'TX_AMOUNT', 'TX_HOUR', 'TX_DAY_OF_WEEK',
    'CUSTOMER_AVG_SPEND_7D', 'CUSTOMER_TX_COUNT_7D', 'TERMINAL_TX_COUNT_7D'
]
target = 'TX_FRAUD'

X = transactions_df[features]
y = transactions_df[target]

# Split data into training and testing sets (80% train, 20% test)
# 'shuffle=False' is used to respect the time series nature of the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Scale numerical features to a standard range
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Data successfully split and scaled.\n")

# 4. Model Training
print("Step 5: Training the LightGBM classification model... 🤖")
# Calculate a weight for the positive class (fraud) to handle the imbalanced dataset
fraud_ratio = y_train.value_counts()[0] / y_train.value_counts()[1]
lgbm = lgb.LGBMClassifier(objective='binary',
                          metric='auc',
                          n_estimators=1000,
                          learning_rate=0.05,
                          random_state=42,
                          scale_pos_weight=fraud_ratio, # Crucial for imbalanced data
                          n_jobs=-1)

# Train the model with early stopping to prevent overfitting
lgbm.fit(X_train_scaled, y_train,
         eval_set=[(X_test_scaled, y_test)],
         eval_metric='auc',
         callbacks=[lgb.early_stopping(100, verbose=True)])
print("\nModel training complete.\n")

# 5. Model Evaluation
print("Step 6: Evaluating model performance on the test set... 📊")
y_pred = lgbm.predict(X_test_scaled)
y_pred_proba = lgbm.predict_proba(X_test_scaled)[:, 1]

# Display key performance metrics
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Not Fraud (0)', 'Fraud (1)']))

print("\n--- Confusion Matrix ---")
print("             Predicted")
print("            Legit  Fraud")
cm = confusion_matrix(y_test, y_pred)
print(f"Actual Legit: {cm[0]}")
print(f"Actual Fraud: {cm[1]}")

print(f"\n--- ROC AUC Score ---")
print(f"{roc_auc_score(y_test, y_pred_proba):.4f}")

# Display the most important features the model used
print("\n--- Top Feature Importances ---")
feature_imp = pd.DataFrame(sorted(zip(lgbm.feature_importances_, X.columns)), columns=['Value','Feature'])
print(feature_imp.sort_values(by="Value", ascending=False).head(10))