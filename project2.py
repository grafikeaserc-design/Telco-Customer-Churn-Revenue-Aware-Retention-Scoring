# %% [markdown]
# # Generating dataset of 2,000 users
# * Account_Age_Months: How long they've been subscribed.
# * Monthly_Bill_INR: How much money they pay us every month.
# * Usage_Hours_Per_Month: How much time they actually spend inside our application.
# * Support_Tickets_Raised: How many times they've complained or asked for help.
# * Churn : 1 if they left, 0 if they stayed.

import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(24)

# 1. Initialize 2,000 unique users
num_users = 2000
user_ids = [f"USER_{i:04d}" for i in range(1, num_users + 1)]

# 2. Synthesize features
account_age = np.random.randint(1, 24, size=num_users) # 1 to 24 months
monthly_bill = np.random.uniform(299, 2999, size=num_users) # ₹299 to ₹2,999
usage_hours = np.random.uniform(5, 150, size=num_users) # 5 to 150 hours/month
support_tickets = np.random.randint(0, 10, size=num_users) # 0 to 10 tickets

# 3. Create Class Imbalance for Churn (Real-world scenario)
churn_probability = (support_tickets * 0.08) + (monthly_bill / 3000 * 0.2) - (usage_hours / 150 * 0.3)
# Squeeze probabilities between 0 and 1
churn_probability = np.clip(churn_probability, 0.02, 0.98)

# Assign binary choices based on probability
churn = np.random.binomial(1, churn_probability)

# 4. Construct DataFrame
df_churn = pd.DataFrame({
    'User_ID': user_ids,
    'Account_Age': account_age,
    'Monthly_Bill': np.round(monthly_bill, 2),
    'Usage_Hours': np.round(usage_hours, 1),
    'Support_Tickets': support_tickets,
    'Churn': churn
})

# 5. Inject synthetic missing data to clean later
missing_idx = np.random.choice(df_churn.index, size=60, replace=False)
df_churn.loc[missing_idx, 'Usage_Hours'] = np.nan

print("✅ Messy Churn Dataset Successfully Created!")
print(df_churn.head(5))
print(f"\nClass Distribution of Target (Churn):\n{df_churn['Churn'].value_counts(normalize=True)}")


from sklearn.model_selection import train_test_split

#handle the missing values using the median of the Usage_Hours
median_usage = df_churn["Usage_Hours"].median()
df_churn["Usage_Hours"] = df_churn["Usage_Hours"].fillna(median_usage)

print(f"remaining missing value in Usage_Hours {df_churn["Usage_Hours"].isnull().sum()}")
print(f"DATA CLEANING COMPLETE")


X = df_churn.drop(columns=['User_ID','Churn'])
y = df_churn['Churn']

#80/20 Train-Test Split
X_train , X_test , y_train, y_test = train_test_split(X, y, test_size = 0.2 , random_state=42)
print(f"Training set rows:{X_train.shape[0]} Testing set rows:{X_test.shape[0]}")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

#initializing the Classification model
churn_model = LogisticRegression(class_weight='balanced',random_state=42)

#train the model on the training data split
churn_model.fit(X_train, y_train)

#predict the choices
predictions = churn_model.predict(X_test)

#Evaluation Metrics
print(f"\nModel training completed")
print(f"Overall test Accuracy:{accuracy_score(y_test, predictions):.4f}")

print("\n Confusion Matrix Output")
cm = confusion_matrix(y_test, predictions)
print(cm)

print(f"\n Comprehensive Classification Performance Report")
print(classification_report(y_test, predictions))


test_probabilities = churn_model.predict_proba(X_test)[:, 1]

action_df = X_test.copy()
action_df['Actual_Churn'] = y_test
action_df['Churn_Probability'] = np.round(test_probabilities,2)

high_risk_calls = action_df[action_df['Churn_Probability']>0.70].sort_values(by='Churn_Probability', ascending=False)

print("\n HIGH PRIORITY CUSTOMER RETENTION LIST")
print(f"\n Found {len(high_risk_calls)} customers at critical risk (>70% probability)")
print("\nTop 5 Urgent Accounts to save: ")
print(high_risk_calls[['Account_Age','Monthly_Bill','Support_Tickets','Churn_Probability']].head(5))
