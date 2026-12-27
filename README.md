## Energy Consumption Predictor

I am just starting to learn machine learning, and I am building small projects like this to keep track of my progress.
This one predicts how much energy a building uses with **multiple linear regression**, and shows the results in a Streamlit app.

# Files

- `energy_data.csv` : the data
- `Regression_model.py` : trains and tests the model
- `UI.py` : the web app

# The data

Inputs:
- Building Type
- Square Footage
- Number of Occupants
- Appliances Used
- Average Temperature
- Day of Week (weekday or weekend)

Output:
- Energy Consumption

# Steps in the model

1. Load the CSV file
2. Split the data: 80% for training, 20% for testing
3. Scale the number columns
4. One-hot encode the text columns (turn words into 0s and 1s)
5. Train a linear regression model
6. Check it with MSE and R²
7. added the overfitting check curve by showing validation and train error 

## How to run

Install the libraries:

```bash
pip install numpy pandas scikit-learn matplotlib streamlit
```
Then, inside the project folder:
```bash
streamlit run UI.py
```

# Results

- MSE: about 0.00019
- R²: about 1.0000

The score is almost perfect. I think this is because the data was probably made using a formula, so I don't expect real world data to do this well.

# Errors I fixed

- I was predicting on `Y_test` instead of `X_test`
- R² was comparing `Y_test` with `Y_train` instead of the predictions
- The text columns were missing from the model

# What I learned

- `X` is the input and `Y` is the output
- The model is tested on data it did not see during training
- multivariable linear regression prediction
- added the effect of catagorical data
- the visualization of the data was also added in the app
- the concept of overfitting and how to check and avoid it

# Next steps

- [ ] Try another model and compare the results
