import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df=pd.read_csv("cardekho_data.csv")

copy=df.copy()
copy.info()
print(f"duplicated values: {copy.duplicated().sum()}")
copy=copy.drop_duplicates()
print(f"duplicated values after dropping duplicates: {copy.duplicated().sum()}")
#data cleaning
copy=copy.drop('Car_Name',axis=1) #car name is not useful for prediction hence removed
copy['car_age']=2025-copy['Year']
print(f"null data if any:\n{copy.isnull().sum()}")

#fill empty values
copy['Kms_Driven']=copy['Kms_Driven'].fillna(copy['Kms_Driven'].median())
copy['Present_Price']=copy['Present_Price'].fillna(copy['Present_Price'].median())
copy['Fuel_Type']=copy['Fuel_Type'].fillna(copy['Fuel_Type'].mode()[0])
copy['Seller_Type']=copy['Seller_Type'].fillna(copy['Seller_Type'].mode()[0])
copy['Transmission']=copy['Transmission'].fillna(copy['Transmission'].mode()[0])
copy['Owner']=copy['Owner'].fillna(copy['Owner'].mode()[0])

#one-hot encoding 
copy = pd.get_dummies(copy, columns=['Fuel_Type','Seller_Type','Transmission'], drop_first=True)
copy['car_age'] = copy['car_age'].replace(0, 1)
copy['kmperyear']=copy['Kms_Driven']/copy['car_age']
copy=copy.drop('Year', axis=1) #useless after creating car_age column
copy.info()
sns.boxplot(x=copy['Selling_Price'])
plt.show()

for col in ['Kms_Driven','Present_Price']:
    Q1 = copy[col].quantile(0.25)
    Q3 = copy[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    copy = copy[(copy[col] >= lower) & (copy[col] <= upper)]

print(f"duplicated values if any after removing outliers: {copy.duplicated().sum()}")
sns.boxplot(x=copy['Kms_Driven'])
plt.show()
sns.boxplot(x=copy['Present_Price'])
plt.show()
#Train model now
y=copy.pop('Selling_Price')
X=copy
# Define K-Fold (5 splits)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Initialize model
model = LinearRegression()

# Store accuracy scores
accuracy_scores = []
rmse_scores = []
mae_scores = []
i=1
# Perform K-Fold CV
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index] 
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]  
    # Train model
    model.fit(X_train, y_train)
    # Predict and evaluate
    y_pred = model.predict(X_test)
    acc = r2_score(y_test, y_pred)
    accuracy_scores.append(acc)
    print(f"Fold {i} R2 Score: {acc}")
    mae = mean_absolute_error(y_test, y_pred)
    mae_scores.append(mae)
    print(f"Fold {i} MAE: {mae}")
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    rmse_scores.append(rmse)
    print(f"Fold {i} RMSE Score: {rmse}")
    i=i+1

print("K-Fold CV Average Accuracy:", np.mean(accuracy_scores))
print("K-Fold CV Average RMSE:", np.mean(rmse_scores))
print("K-Fold CV Average MAE:", np.mean(mae_scores))

print(f"Enter values for prediction:")
input_present_price = float(input("Present_Price: "))
input_kmsdriven = int(input("Kms_Driven: "))
input_owner = int(input("Owner (0/1/2/3): "))
input_year = int(input("Model Year: "))
input_fueltype = input("Fuel_Type (Petrol/Diesel/CNG): ")
input_sellertype = input("Seller_Type (Individual/Dealer): ")
input_transmission = input("Transmission (Manual/Automatic): ")

car_age = 2025 - input_year
if car_age == 0:
    car_age = 1

Xtest=pd.DataFrame([{
    'Present_Price': input_present_price,
    'Kms_Driven': input_kmsdriven,
    'Owner': input_owner,
    'car_age': car_age,
    'Fuel_Type_Diesel': 0,
    'Fuel_Type_Petrol': 0,
    'Seller_Type_Individual': 0,
    'Transmission_Manual': 0,
    'kmperyear': input_kmsdriven/car_age
}])
if input_fueltype == 'Diesel':
    Xtest['Fuel_Type_Diesel'] = 1
elif input_fueltype == 'Petrol':
    Xtest['Fuel_Type_Petrol'] = 1
    
Xtest = Xtest.reindex(columns=X.columns, fill_value=0)
print(f"Selling Price: {model.predict(Xtest)}")