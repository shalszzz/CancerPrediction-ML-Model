import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go
import numpy as np

def get_clean_data():

    # LOAD DATA
    data = pd.read_csv('data.csv')

    # CLEAN DATA
    data = data.drop(["Unnamed: 32","id"],axis=1)
    data["diagnosis"] = data["diagnosis"].map({'M':1,'B':0})
    data["diagnosis"]=data["diagnosis"].astype("category",copy=False)

    return data

def add_sidebar():
    st.sidebar.header("Nuclei Measurements")
    data = get_clean_data()

    slider_labels=[
    
    ("Radius (mean)", "radius_mean"),
    ("Texture (mean)", "texture_mean"),
    ("Perimeter (mean)", "perimeter_mean"),
    ("Area (mean)", "area_mean"),
    ("Smoothness (mean)", "smoothness_mean"),
    ("Compactness (mean)", "compactness_mean"),
    ("Concavity (mean)", "concavity_mean"),
    ("Concave points (mean)", "concave points_mean"),
    ("Symmetry (mean)", "symmetry_mean"),
    ("Fractal dimension (mean)", "fractal_dimension_mean"),

    ("Radius (se)", "radius_se"),
    ("Texture (se)", "texture_se"),
    ("Perimeter (se)", "perimeter_se"),
    ("Area (se)", "area_se"),
    ("Smoothness (se)", "smoothness_se"),
    ("Compactness (se)", "compactness_se"),
    ("Concavity (se)", "concavity_se"),
    ("Concave points (se)", "concave points_se"),
    ("Symmetry (se)", "symmetry_se"),
    ("Fractal dimension (se)", "fractal_dimension_se"),

    ("Radius (worst)", "radius_worst"),
    ("Texture (worst)", "texture_worst"),
    ("Perimeter (worst)", "perimeter_worst"),
    ("Area (worst)", "area_worst"),
    ("Smoothness (worst)", "smoothness_worst"),
    ("Compactness (worst)", "compactness_worst"),
    ("Concavity (worst)", "concavity_worst"),
    ("Concave points (worst)", "concave points_worst"),
    ("Symmetry (worst)", "symmetry_worst"),
    ("Fractal dimension (worst)", "fractal_dimension_worst")
]
    
    input_dict={}

    
    for label, column in slider_labels:
        min_value = float(data[column].min())
        max_value = float(data[column].max())
        mean_value = float(data[column].mean())
        input_dict[column] = st.sidebar.slider(label, min_value=min_value, max_value=max_value, value=mean_value, key=column)

    return input_dict

def get_scaled_values(input_dict):
  data = get_clean_data()
  
  X = data.drop(['diagnosis'], axis=1)
  
  scaled_dict = {}
  
  for key, value in input_dict.items():
    max_val = X[key].max()
    min_val = X[key].min()
    scaled_value = (value - min_val) / (max_val - min_val)
    scaled_dict[key] = scaled_value
  
  return scaled_dict
def get_radar_chart(input_data):
    # Scale the values
    input_data = get_scaled_values(input_data)

    categories = ['Radius', 'Texture', 'Perimeter', 'Area', 
                'Smoothness', 'Compactness', 
                'Concavity', 'Concave Points',
                'Symmetry', 'Fractal Dimension']

    # Create the radar chart
    fig = go.Figure()

    # Add the traces
    fig.add_trace(
        go.Scatterpolar(
            r=[input_data['radius_mean'], input_data['texture_mean'], input_data['perimeter_mean'],
                input_data['area_mean'], input_data['smoothness_mean'], input_data['compactness_mean'],
                input_data['concavity_mean'], input_data['concave points_mean'], input_data['symmetry_mean'],
                input_data['fractal_dimension_mean']],
            theta=categories,
            fill='toself',
            name='Mean'
        )
    )

    fig.add_trace(
        go.Scatterpolar(
            r=[input_data['radius_se'], input_data['texture_se'], input_data['perimeter_se'], input_data['area_se'],
                input_data['smoothness_se'], input_data['compactness_se'], input_data['concavity_se'],
                input_data['concave points_se'], input_data['symmetry_se'], input_data['fractal_dimension_se']],
            theta=categories,
            fill='toself',
            name='Standard Error'
        )
    )

    fig.add_trace(
        go.Scatterpolar(
            r=[input_data['radius_worst'], input_data['texture_worst'], input_data['perimeter_worst'],
                input_data['area_worst'], input_data['smoothness_worst'], input_data['compactness_worst'],
                input_data['concavity_worst'], input_data['concave points_worst'], input_data['symmetry_worst'],
                input_data['fractal_dimension_worst']],
            theta=categories,
            fill='toself',
            name='Worst'
        )
    )

    # Update the layout
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        autosize=True
    )

    return fig


def add_predictions(input_data):
    model=pickle.load(open('model/model.pkl', 'rb'))
    scalar=pickle.load(open('model/scaler.pkl', 'rb'))

    input_array=np.array([list(input_data.values())]).reshape(1, -1)
    input_array_scaled=scalar.transform(input_array)
    prediction=model.predict(input_array_scaled)

    if prediction == 0:
        st.success("🟢 Benign (No Cancer Detected)")
    else:
        st.error("🔴 Malignant (Cancer Detected)")

    st.write("🔴 Probability of being malignant:", model.predict_proba(input_array_scaled)[0][1])
    st.write("🟢 Probability of being benign:", model.predict_proba(input_array_scaled)[0][0])


def main():
    st.set_page_config(page_title="Cancer Prediction", 
                       page_icon=":female:",
                       initial_sidebar_state="expanded",
                       layout="wide")

    with st.container():
        st.title("Cancer Prediction App")
        st.write("Kindly connect the model to your cytology lab to help diagnose breast cancer from tissue sample measurements. This app uses a machine learning model to predict if the tissue sample is malignant or benign based on the measurements provided. You may also enter the measurements using the slidebar below.")

    col1,col2=st.columns([4,1])

    input_data = add_sidebar()

    with col1:
        radar_chart=get_radar_chart(input_data)
        st.plotly_chart(radar_chart)

    with col2:
        
        st.subheader("Prediction")
        st.write("Tissue is: ")
        add_predictions(input_data)

        

    


if __name__ == "__main__":
    main()
