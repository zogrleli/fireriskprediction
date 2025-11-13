import importlib_resources
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import Normalizer
from scipy.linalg import svd

# ---------------------------------------------
# ------------LAG DEG EN NOTEBOOK--------------
# ---------------------------------------------

# Load the csv data using the Pandas library
filename_Bejaja = "Project 1/algerian_forest_fires_dataset/Algerian_forest_fires_dataset_Bejaia.csv"
filename_SidiBel = "Project 1/algerian_forest_fires_dataset/Algerian_forest_fires_dataset_Bejaia.csv"

# Load the iris.csv file using pandas
# Note you do not need to undersatnd the details of the panda package
df1 = pd.read_csv(filename_Bejaja, header=1)
df2 = pd.read_csv(filename_SidiBel, header=1)

df1['Source'] = 0  # 0 for df1
df2['Source'] = 1  # 1 for df2

df = pd.concat([df1, df2], ignore_index=True)

print(df.head())
print(df.tail())

# Convert all columns except 'Classes' to numeric, forcing errors to NaN
#for col in df.columns:
#    if col != 'Classes':
#        df[col] = pd.to_numeric(df[col], errors='coerce')


# Create a new DataFrame excluding the 'Classes' column (just numeric values) 
# numeric_df = df.select_dtypes(include=[np.number]).dropna()
attribute_df = df.drop(columns=['day', 'month', 'year', 'Classes'])
attributeNames = attribute_df.columns
#print(attribute_df.head())

# Extract attribute names (1st row, column 4 to 12)
# attributeNames = df.row_values(0, 3, 13)
#print(df.columns)
# Extract class names to python list,
# then encode with integers (dict)
classLabels = df['Classes']
#print(classLabels.values)
classNames = sorted(set(classLabels.values))
print("Classnames")
print(classNames)
classDict = dict(zip(classNames, range(2)))

# Extract vector y, convert to NumPy array
y = np.asarray([classDict[value] for value in classLabels])

# Standardize the data
scaler = StandardScaler()
standardized_data = scaler.fit_transform(attribute_df)

X = standardized_data
#print(X.shape)
#print(standardized_data.head())
#exit()
# raise Exception()
N = X.shape[0]
M = X.shape[1]
C = 2

# Subtract mean value from data
# Note: Here we use Y to in teh book we often use X with a hat-symbol on top.
Y = X - np.ones((N, 1)) * X.mean(axis=0)

# PCA by computing SVD of Y
# Note: Here we call the Sigma matrix in the SVD S for notational convinience
U, S, Vh = svd(Y, full_matrices=False)

# scipy.linalg.svd returns "Vh", which is the Hermitian (transpose)
# of the vector V. So, for us to obtain the correct V, we transpose:
V = Vh.T

# Compute variance explained by principal components 
# Note: This is an important equation, see Eq. 3.18 on page 40 in the book.
rho = (S * S) / (S * S).sum()

threshold = 0.9

# Plot variance explained
plt.figure()
plt.plot(range(1, len(rho) + 1), rho, "x-")
plt.plot(range(1, len(rho) + 1), np.cumsum(rho), "o-")
plt.plot([1, len(rho)], [threshold, threshold], "k--")
plt.title("Variance explained by principal components")
plt.xlabel("Principal component")
plt.ylabel("Variance explained")
plt.legend(["Individual", "Cumulative", "Threshold"])
plt.grid()
plt.show()

# Project the centered data onto principal component space
# Note: Make absolutely sure you understand what the @ symbol 
# does by inspecing the numpy documentation!
Z = Y @ V

# Indices of the principal components to be plotted
i = 0
j = 1

# Plot PCA of the data
f = plt.figure()
plt.title("Algerian forest fires data: PCA")
# Z = array(Z)
for c in range(C):
    # select indices belonging to class c:
    class_mask = y == c
    plt.plot(Z[class_mask, i], Z[class_mask, j], "o", alpha=0.5)
plt.legend(classNames)
plt.xlabel("PC{0}".format(i + 1))
plt.ylabel("PC{0}".format(j + 1))

# Output result to screen
plt.show()