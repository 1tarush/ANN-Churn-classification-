import pandas as pd 
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
# For ANN model 
import tensorflow as tf
# Sequential is used to create a neural network by adding layers one after another in order.
from tensorflow.keras.models import Sequential,load_model
from tensorflow.keras.layers import Dense,Input
from tensorflow.keras.callbacks import EarlyStopping,TensorBoard
import datetime


data = pd.read_csv("Churn_Modelling.csv")
# print(data.head(3).to_string())

# Preprocess the data 
data = data.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
# print(data.to_string())

# encode categorial variable 
le = LabelEncoder()
le.fit(data['Gender']) 
data['Gender'] = le.transform(data['Gender']) 
with open("label_encoder_gender.pkl", "wb") as file:
    pickle.dump(le, file)
# print(data.to_string())
onehot_encoder_geo = OneHotEncoder()

geo_encoder = onehot_encoder_geo.fit_transform(data[['Geography']])

geo_encoder_df = pd.DataFrame(
    geo_encoder.toarray(),
    columns=onehot_encoder_geo.get_feature_names_out(['Geography']),
    index=data.index
)

# Add encoded columns to original dataset
data = pd.concat([data, geo_encoder_df], axis=1)
data = data.drop(['Geography'],axis =1)

# Print complete dataset
print(data.to_string(index=False))
# Save encoder
with open('onehot_encoder_geo.pkl', 'wb') as file:
    pickle.dump(onehot_encoder_geo, file)

# Load encoder
with open('onehot_encoder_geo.pkl', 'rb') as file:
    loaded_encoder = pickle.load(file)

# Seperate x = input features and y = target colomn = 'Exited'
x = data.drop(['Exited'],axis = 1)
y = data['Exited']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()

X_train = scaler.fit_transform(x_train)

X_test = scaler.transform(x_test)

with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)


# ANN MODEL 

model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile the model 
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
# Tensor board 
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = TensorBoard(
    log_dir=log_dir,
    histogram_freq=1
)
# EarlyStopping
from tensorflow.keras.callbacks import EarlyStopping

early_stopping_callback = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)
# Started traning 
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[
        tensorboard_callback,
        early_stopping_callback
    ]
)
model.save("ann_model.keras")

log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

tensorboard_callback = TensorBoard(
    log_dir=log_dir,
    histogram_freq=1
)
model = load_model("ann_model.keras")
with open("onehot_encoder_geo.pkl", "rb") as file:
    onehot_encoder_geo = pickle.load(file)
with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)
print("ANN Model:", model)
print("OneHotEncoder:", onehot_encoder_geo)
print("Scaler:", scaler)

new_customer = pd.DataFrame({
    'CreditScore': [650],
    'Geography': ['France'],
    'Gender': [1],
    'Age': [35],
    'Tenure': [5],
    'Balance': [50000],
    'NumOfProducts': [2],
    'HasCrCard': [1],
    'IsActiveMember': [1],
    'EstimatedSalary': [60000]
})
geo_encoded = onehot_encoder_geo.transform(
    new_customer[['Geography']]
).toarray()

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)
new_customer = pd.concat(
    [new_customer.drop('Geography', axis=1), geo_encoded_df],
    axis=1
)
new_customer = new_customer[[
    'CreditScore',
    'Gender',
    'Age',
    'Tenure',
    'Balance',
    'NumOfProducts',
    'HasCrCard',
    'IsActiveMember',
    'EstimatedSalary',
    'Geography_France',
    'Geography_Germany',
    'Geography_Spain'
]]
new_customer_scaled = scaler.transform(new_customer)

prediction = model.predict(new_customer_scaled)

print("Churn Probability:", prediction[0][0])

if prediction[0][0] > 0.5:
    print("Customer is likely to leave the bank.")
else:
    print("Customer is likely to stay with the bank.")