import importlib_resources
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import Normalizer

# Load the Iris csv data using the Pandas library
filename_Bejaja = "Project 1/algerian_forest_fires_dataset/Algerian_forest_fires_dataset_Bejaia.csv"
filename_SidiBel = "Project 1/algerian_forest_fires_dataset/Algerian_forest_fires_dataset_Bejaia.csv"

# Load the two csv files using pandas
df = pd.read_csv(filename_Bejaja, header=1)

# Convert all columns except 'Classes' to numeric, forcing errors to NaN
for col in df.columns:
    if col != 'Classes':
        df[col] = pd.to_numeric(df[col], errors='coerce')


# Create a new DataFrame excluding the 'Classes' column (just numeric values)
numeric_df = df.select_dtypes(include=[np.number]).dropna()

# Pandas returns a dataframe, (df) which could be used for handling the data.
# We will however convert the dataframe to numpy arrays for this course as
# is also described in the table in the exercise
raw_data = df.values

# Standardize the data
scaler = StandardScaler()
standardized_data = scaler.fit_transform(numeric_df)

# Calculate the covariance matrix
covariance_matrix_rawdata = np.cov(numeric_df, rowvar=False)
covariance_matrix_standardized = np.cov(standardized_data, rowvar=False)


# Create a heatmap to visualize the covariance matrix
plt.figure(figsize=(10, 8))
sns.heatmap(covariance_matrix_standardized, annot=True, fmt=".2f", cmap="coolwarm", xticklabels=numeric_df.columns, yticklabels=numeric_df.columns)
plt.title("Covariance Matrix Heatmap for Standardized data")
plt.show()

# Calculate correlation coefficients
correlation_coefficients_rawdata = np.corrcoef(numeric_df, rowvar=False)
correlation_coefficients_standardized = np.corrcoef(standardized_data, rowvar=False)

# print(correlation_coefficients_rawdata - correlation_coefficients_standardized)
# print(covariance_matrix_standardized-correlation_coefficients_rawdata)

# Create a heatmap to visualize the correlation coefficients matrix
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_coefficients_rawdata, annot=True, fmt=".2f", cmap="PRGn", xticklabels=numeric_df.columns, yticklabels=numeric_df.columns)
plt.title("Correlation Coefficients Matrix Heatmap for Standardized data")
plt.show()

# Create a DataFrame for the standardized data
standardized_df = pd.DataFrame(standardized_data, columns=numeric_df.columns)

# Function to plot histograms before and after standardization
def plot_histograms(column_name):
    plt.figure(figsize=(14, 6))

    # Plot histogram before standardization
    plt.subplot(1, 2, 1)
    sns.histplot(numeric_df[column_name], kde=True, bins=30)
    plt.title(f'Histogram of {column_name} before Standardization')

    # Plot histogram after standardization
    plt.subplot(1, 2, 2)
    sns.histplot(standardized_df[column_name], kde=True, bins=30)
    plt.title(f'Histogram of {column_name} after Standardization')

    plt.show()

print(df.columns)
# Example usage of the function
# Plot histogram before standardization
def plot_histogram(column_name):
    plt.figure(figsize=(10, 8))
    sns.histplot(numeric_df[column_name], kde=True, bins=30)
    plt.title(f'Histogram of {column_name}')
    plt.show()

#plot_histograms('Rain ')
bins = 30

def plot_all_histograms(df, bins, color, titlestring):
    columns = df.columns
    plt.figure(figsize=(20, 10))  # Adjust the figure size as needed

    for i in range(3, 13):
        plt.subplot(2, 5, i-2)
        sns.histplot(df[columns[i]], kde=True, bins=bins, color=color)
        plt.title(f'{columns[i]}')

    plt.suptitle(titlestring, fontsize=16)  # Add overall title
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout to make room for the title
    plt.show()

df_log = pd.DataFrame()
for col in numeric_df.columns:
        df_log[col] = np.log(numeric_df[col])

plot_all_histograms(numeric_df, 15, 'darkgreen', 'Histograms for original raw data')
plot_all_histograms(df_log, 15, 'darkmagenta', 'Histograms for log transformed data')

def plot_log_histograms(df):
    for col in df.columns:
        df_log = pd.DataFrame()
        df_log[col] = np.log(numeric_df[col])

        plt.figure(figsize=(14, 6))
        
        # Plot histogram before standardization
        plt.subplot(1, 2, 1)
        sns.histplot(df[col], kde=True, bins=30)
        plt.title(f'Histogram of {col} before original data')

        # Plot histogram after standardization
        plt.subplot(1, 2, 2)
        sns.histplot(df_log[col], kde=True, bins=30)
        plt.title(f'Histogram of {col} after log transform')

        plt.show()


