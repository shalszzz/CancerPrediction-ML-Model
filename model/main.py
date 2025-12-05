import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle




def get_clean_data():

    # LOAD DATA
    data = pd.read_csv('data.csv')

    # CLEAN DATA
    data = data.drop(["Unnamed: 32","id"],axis=1)
    data["diagnosis"] = data["diagnosis"].map({'M':1,'B':0})
    data["diagnosis"]=data["diagnosis"].astype("category",copy=False)

    return data
    
def create_model(data):
    # TARGET VALUE
    y=data["diagnosis"]

    # PREDICTORS
    X=data.drop("diagnosis",axis=1)

    # NORMALISING DATA
    scaler=StandardScaler()
    x_scaled=scaler.fit_transform(X)

    # SPLITTING DATA
    X_train, X_test, y_train, y_test = train_test_split(x_scaled, y, test_size=0.30, random_state=42)

    #creating the lr model
    lr=LogisticRegression()

    #training model
    lr.fit(X_train, y_train)

    y_pred=lr.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))

    return lr, scaler


def main():
    data = get_clean_data()
    model, scaler = create_model(data)

    with open('model.pkl', 'wb') as model_file:
        pickle.dump(model, model_file)
    with open('scaler.pkl', 'wb') as scaler_file:
        pickle.dump(scaler, scaler_file)



if __name__ == "__main__":
    main()