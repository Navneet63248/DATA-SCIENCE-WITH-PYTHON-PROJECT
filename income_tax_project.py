#data cleaning
#importing libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#loading the dataset
df = pd.read_csv("project_income_tax.csv")
print(df)

#checking the dataset
print(df.info())
print(df.head())

#Checking missing values
print(df.isnull().sum())

#Dropping column of NOTES because too many null values
df.drop(columns=['Notes'], inplace=True)

#replace missing numeric values with median
num_cols = df.select_dtypes(include=['float64', 'int64']).columns

for col in num_cols:
    df[col].fillna(df[col].median())

    
#Remove duplicates from the dataset
df.drop_duplicates(inplace=True)


#Rename columns 
df.columns = df.columns.str.replace(' ', '_')

#Convert categorical columns
cat_cols = df.select_dtypes(include=['object', 'string']).columns

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])  

#final check of dataset
print(df.info())
print(df.head())

#------------------------------------------------------------------------------------------------------------------------------------------------------------------#

#EDA
#Which tax year has highest tax liability
print("\nTax by Year:")
print(df.groupby('Tax_Year')['Tax_Liability'].sum().sort_values(ascending=False))

#Which residency status pays more tax
print("\nWhich residency pays more tax:")
print(df.groupby('NYS_Residency_Status')['Tax_Liability'].mean())

#Which income range contributes most
print("\nIncome range contribution vs tax:")
print(df.groupby('NY_Adjusted_Gross_Income_Range_(Fed.Col)')['Tax_Liability'].sum())

#Correlation between income & tax
print("Correlation between income and tax:")
print(df[['Taxable_Income','Tax_Liability']].corr())

#State-wise tax distribution
print("top state:")
print(df.groupby('State')['Tax_Liability'].sum().sort_values(ascending=False))

5

#-----------------------------------------------------------------------------------------------------------------------------------------------------------#
#VISUALIZATIONS
#Line
df.groupby('Tax_Year')['Tax_Liability'].sum().plot(kind='line',color='blue')
plt.title("Tax Liability by Year")
plt.xlabel("Tax Year")
plt.ylabel("Total Tax Liability")
plt.gca().set_facecolor('lightgray') 
plt.show()

#Bar
df.groupby('NYS_Residency_Status')['Tax_Liability'].mean().plot(kind='bar',color='hotpink')
plt.xlabel("Tax Year")
plt.ylabel("Total Tax Liability")
plt.title("Tax by Residency Status")
plt.gca().set_facecolor('lightgray')
plt.show()

#Scatter plot
plt.scatter(df['Taxable_Income'], df['Tax_Liability'],color='red', edgecolor='black')
plt.xlabel("Income")
plt.ylabel("Tax")
plt.title("Income vs Tax")
plt.gca().set_facecolor('lightgray')
plt.show()

#bar top states5
df.groupby('State')['Tax_Liability'].sum().nlargest(10).plot(kind='bar',color='orange')
plt.xlabel("State")
plt.ylabel("Total Tax Liability")
plt.title("Top 10 States by Tax")
plt.gca().set_facecolor('lightgray')
plt.show()

#histogram
plt.hist(df['Tax_Liability'], bins=50, color='brown')
plt.title("Tax Liability Distribution")
plt.xlabel("Tax Liability")
plt.ylabel("Frequency")
plt.gca().set_facecolor('lightgray')
plt.show()

#heatmap
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.xlabel("Tax Liability")
plt.ylabel("Frequency")
plt.title("Correlation Heatmap")
plt.show()

#-------------------------------------------------------------------------------------------------------------------------------#
#IQR outlier
col = 'Tax_Liability'

# ----------- STEP 2: Clean Data -----------
df[col] = df[col].astype(str).str.replace(',', '', regex=True)
df[col] = df[col].str.replace('₹', '', regex=True)
df[col] = df[col].str.strip()

#Converting to numeric
df[col] = pd.to_numeric(df[col], errors='coerce')

#detect datatype
print("Data Type:", df[col].dtype)

#Checking missing values
print("Missing values:", df[col].isnull().sum())

#Deleting missing values
df = df.dropna(subset=[col])

#IQR
Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

#checking outliers
outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
print("Outliers count:", len(outliers))

#Box Plot
plt.figure(figsize=(8,5))

sns.boxplot(
    x=df[col],
    color='lightgreen',
    flierprops=dict(marker='o', markerfacecolor='red', markersize=6)
)

# IQR boundary lines
plt.axvline(lower_bound, color='red', linestyle='--', label='Lower Bound')
plt.axvline(upper_bound, color='blue', linestyle='--', label='Upper Bound')

plt.title("Box Plot with IQR Bounds")
plt.ylabel("Tax Liability")

plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)

plt.show()

#----------------------------------------------------------------------------------------------------------------------------------------#
#PREDICTIONS
#Predict Tax Liability (Regression)
#MACHINE LEARNING MODALS
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


# Select features safely
features = ['Taxable_Income','Tax_Credits','Deductions_Used']
features = [col for col in features if col in df.columns]


# Remove rows with NaN
df_ml = df[features + ['Tax_Liability']].dropna()
X = df_ml[features]
y = df_ml['Tax_Liability']

#Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

#Training model
model = LinearRegression()
model.fit(X_train, y_train)


#Prediction
y_pred = model.predict(X_test)

#printinng r square value and MSE
print("\nModel 1: Tax Liability Prediction")
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))





#---------------------------------------------------------------------------------------------------------------------------------------------------------------------#
#regression plot among actual values and predicted values of tax liability

plt.figure(figsize=(8,5))

# Scatter plot
sns.scatterplot(x=y_test, y=y_pred)

# Regression line
sns.regplot(x=y_test, y=y_pred, scatter=False, line_kws={"color": "darkgreen"},scatter_kws={"edgecolor": "black"})

plt.title("Linear Regression: Tax Liability")
plt.xlabel("Actual Values (y_test)")
plt.ylabel("Predicted Values (y_pred)")
plt.grid(True)

plt.show()

