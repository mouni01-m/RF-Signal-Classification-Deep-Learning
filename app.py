import streamlit as st
import numpy as np
import pickle
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
import plotly.express as px

# Page Config
st.set_page_config(
    page_title="RF Signal Classification",
    page_icon="📡",
    layout="wide"
)
col1,col2,col3 = st.columns(3)

with col1:
    st.metric("Classes",11)

with col2:
    st.metric("Samples","220K+")

with col3:
    st.metric("Model","CNN")
    
# Load Model
@st.cache_resource
def load_rf_model():
    return load_model("models/rf_classifier.h5")

model = load_rf_model()

# Load Dataset
@st.cache_data
def load_dataset():
    with open("dataset/RML2016.10a_dict.pkl", "rb") as f:
        data = pickle.load(f, encoding="latin1")
    return data

data = load_dataset()

mods = sorted(list(set(k[0] for k in data.keys())))
snrs = sorted(list(set(k[1] for k in data.keys())))

# Header
st.title("📡 RF Signal Classification using Deep Learning")
st.markdown("Automatic Modulation Classification using CNN")

st.divider()

# Sidebar
st.sidebar.header("Signal Selection")

selected_mod = st.sidebar.selectbox(
    "Choose Modulation",
    mods
)

selected_snr = st.sidebar.selectbox(
    "Choose SNR",
    snrs
)

sample_index = st.sidebar.slider(
    "Sample Number",
    0,
    999,
    0
)

# Load Signal
signal = data[(selected_mod, selected_snr)][sample_index]

I = signal[0]
Q = signal[1]

# Prediction
input_signal = signal.reshape(1, 2, 128)
input_signal = np.transpose(input_signal, (0, 2, 1))

prediction = model.predict(input_signal, verbose=0)[0]

pred_class = np.argmax(prediction)

pred_label = mods[pred_class]

confidence = prediction[pred_class] * 100

# Layout
col1, col2 = st.columns(2)

# Waveform
with col1:

    st.subheader("📈 Signal Waveform")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            y=I,
            mode='lines',
            name='I Component'
        )
    )

    fig.add_trace(
        go.Scatter(
            y=Q,
            mode='lines',
            name='Q Component'
        )
    )

    st.plotly_chart(fig, use_container_width=True)

# Constellation
with col2:

    st.subheader("🌌 Constellation Diagram")

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=I,
            y=Q,
            mode='markers'
        )
    )

    fig2.update_layout(
        xaxis_title="In-Phase (I)",
        yaxis_title="Quadrature (Q)"
    )

    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# Results
col3, col4 = st.columns(2)

with col3:

    st.metric(
        "Actual Modulation",
        selected_mod
    )

with col4:

    st.metric(
        "Predicted Modulation",
        pred_label
    )

st.progress(float(confidence / 100))

st.success(
    f"Prediction Confidence : {confidence:.2f}%"
)

st.divider()

st.subheader("🎯 Top 5 Predictions")

sorted_idx = np.argsort(prediction)[::-1][:5]

for idx in sorted_idx:

    st.write(
        f"{mods[idx]} : {prediction[idx]*100:.2f}%"
    )
    
    
st.subheader("📊 Spectrum Analyzer")

fft_signal = np.abs(np.fft.fft(I))

fig_fft = px.line(
    y=fft_signal[:64],
    labels={"y":"Magnitude","x":"Frequency Bin"}
)

st.plotly_chart(fig_fft, use_container_width=True)