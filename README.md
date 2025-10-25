## Ex.No: 6 HOLT WINTERS METHOD
## AIM:
To implement the Holt Winters Method Model using Python.

## ALGORITHM:
1. You import the necessary libraries
2. You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as datetime, set it as index, and perform some initial data exploration
3. Resample it to a monthly frequency beginning of the month
4. You plot the time series data, and determine whether it has additive/multiplicative trend/seasonality
5. Split test,train data,create a model using Holt-Winters method, train with train data and Evaluate the model predictions against test data
6. Create teh final model and predict future data and plot it

##  PROGRAM: 
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose


file_path = 'cardekho.csv'
df = pd.read_csv(file_path)

print("Dataset Columns:", df.columns)
print(df.head())

df['sale_date'] = pd.to_datetime(df['year'], format='%Y')
df.set_index('sale_date', inplace=True)

default_column_name = 'selling_price' if 'selling_price' in df.columns else df.select_dtypes(include=['int64', 'float64']).columns[0]
series = df[default_column_name].astype(float)
print(f"Using column '{default_column_name}' for forecasting.")

scaler = MinMaxScaler()
scaled_values = scaler.fit_transform(series.values.reshape(-1,1)).flatten()
scaled_data = pd.Series(scaled_values, index=series.index)

plt.figure(figsize=(10,5))
plt.plot(scaled_data)
plt.title("Scaled Data Plot")
plt.show()


decomposition = seasonal_decompose(series, model='additive', period=1)  # yearly data
decomposition.plot()
plt.show()

scaled_data_adj = scaled_data + 1  
train_size = int(len(scaled_data_adj) * 0.8)
train_data = scaled_data_adj[:train_size]
test_data = scaled_data_adj[train_size:]

model_hw = ExponentialSmoothing(train_data, trend='add', seasonal=None, seasonal_periods=1).fit()
test_predictions = model_hw.forecast(steps=len(test_data))

ax = train_data.plot(figsize=(10,6))
test_predictions.plot(ax=ax)
test_data.plot(ax=ax)
ax.legend(["train_data", "test_predictions_add", "test_data"])
ax.set_title('Visual evaluation')
plt.show()

final_model = ExponentialSmoothing(scaled_data_adj, trend='add', seasonal=None, seasonal_periods=1).fit()
future_steps = 5  
final_predictions = final_model.forecast(steps=future_steps)

ax = scaled_data_adj.plot(figsize=(10,6), title="Final Holt-Winters Forecast")
final_predictions.plot(ax=ax)
ax.legend(["Original Data", "Final Forecast"])
plt.show()

print("Final Forecast Values:")
print(final_predictions)
```
## OUTPUT:
<img width="968" height="552" alt="image" src="https://github.com/user-attachments/assets/55ff8768-f0c8-43d5-9c83-a5ec15608e4c" />
<img width="1172" height="576" alt="image" src="https://github.com/user-attachments/assets/65f6256e-fb3c-4376-8f77-a3db05e65fee" />
<img width="970" height="610" alt="image" src="https://github.com/user-attachments/assets/d7070737-e34e-419c-ae42-849ce2b4053d" />
<img width="1225" height="630" alt="image" src="https://github.com/user-attachments/assets/63737e02-7009-4d61-b3e3-971a70b2df33" />
<img width="1320" height="727" alt="image" src="https://github.com/user-attachments/assets/eb3ae6d1-559d-4a7b-9e4f-40c31d8296f1" />
<img width="527" height="72" alt="image" src="https://github.com/user-attachments/assets/aeb89fe7-8e36-4465-90e2-8be4139107ce" />

## RESULT:
Thus the program run successfully based on the Holt Winters Method model.
