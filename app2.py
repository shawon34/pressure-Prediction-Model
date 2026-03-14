# app.py (Fixed Contrast - Readable Text)
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# --------------------------
# Page Configuration (Professional UI)
# --------------------------
st.set_page_config(
    page_title="Fracturing Pressure Predictor",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------
# Custom CSS (FIXED CONTRAST - High Readability)
# --------------------------
st.markdown("""
    <style>
    /* Base body styles - high contrast */
    body {
        color: #1a1a1a; /* Dark gray (not pure black) for readability */
        background-color: #ffffff;
    }

    /* Headers - bold, dark color */
    .main-header {
        font-size: 28px;
        font-weight: 700;
        color: #121212; /* Near-black for maximum contrast */
        margin-bottom: 20px;
        line-height: 1.2;
    }
    .sub-header {
        font-size: 20px;
        font-weight: 600;
        color: #1a1a1a; /* Dark gray */
        margin-top: 20px;
        margin-bottom: 10px;
        line-height: 1.2;
    }

    /* Metric cards - high contrast */
    .metric-card {
        background-color: #f0f2f6; /* Light gray background */
        padding: 20px;
        border-radius: 8px;
        border-left: 4px solid #2563eb; /* Dark blue accent */
        margin-bottom: 15px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .metric-card strong {
        color: #121212; /* Near-black text */
        font-size: 16px;
    }
    .metric-card div {
        color: #1a1a1a;
        font-size: 24px;
        font-weight: 700;
        margin-top: 5px;
    }

    /* Alert boxes - high contrast */
    .alert-safe {
        background-color: #ecfdf5; /* Light green background */
        padding: 20px;
        border-radius: 8px;
        border-left: 4px solid #059669; /* Dark green accent */
        color: #065f46; /* Dark green text (high contrast) */
        font-size: 16px;
        line-height: 1.5;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .alert-danger {
        background-color: #fef2f2; /* Light red background */
        padding: 20px;
        border-radius: 8px;
        border-left: 4px solid #dc2626; /* Dark red accent */
        color: #991b1b; /* Dark red text (high contrast) */
        font-size: 16px;
        line-height: 1.5;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }

    /* Streamlit native element fixes */
    .stSelectbox label, .stSlider label {
        font-weight: 600;
        color: #121212; /* Dark text for labels */
        font-size: 14px;
    }
    .stButton>button {
        background-color: #2563eb;
        color: white;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.5rem 1rem;
    }
    .stDownloadButton>button {
        background-color: #0f766e;
        color: white;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.5rem 1rem;
    }

    /* Dataframe styles */
    .stDataFrame {
        --text-color: #121212;
        --background-color: #ffffff;
    }

    /* Sidebar styles */
    [data-testid="stSidebar"] {
        background-color: #f8fafc;
    }
    [data-testid="stSidebar"] .main-header {
        color: #121212;
        font-size: 24px;
    }

    /* Plot text readability */
    .plot-text {
        color: #121212 !important;
        font-weight: 500 !important;
    }
    </style>
""", unsafe_allow_html=True)


# --------------------------
# Load Custom Transformer Layer (Required for Model Loading)
# --------------------------
class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, d_model, max_seq_len=500, trainable=True, dtype=tf.float32, **kwargs):
        super().__init__(trainable=trainable, dtype=dtype, **kwargs)
        self.d_model = d_model
        self.max_seq_len = max_seq_len

    def build(self, input_shape):
        pos = np.arange(self.max_seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.d_model, 2) * (-np.log(10000.0) / self.d_model))
        pe = np.zeros((self.max_seq_len, self.d_model))
        pe[:, 0::2] = np.sin(pos * div_term)
        pe[:, 1::2] = np.cos(pos * div_term)
        self.pe = self.add_weight(
            name="positional_encoding",
            shape=(self.max_seq_len, self.d_model),
            initializer=tf.constant_initializer(pe),
            trainable=False
        )

    def call(self, x):
        seq_len = tf.shape(x)[1]
        return x + self.pe[:seq_len, :]

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "max_seq_len": self.max_seq_len
        })
        return config


# --------------------------
# Load Pre-Trained Model & Preprocessing Artifacts
# --------------------------
@st.cache_resource(show_spinner="Loading model and data...")
def load_artifacts():
    """Load model, scalers, encoder, and data (cached for performance)"""
    # File paths (update if your files are in a different folder)
    model_path = "best_fracturing_transformer.h5"
    data_path = "D:\\ML\\fructuring\\data with geo.csv"
    history_path = "training_history.pkl"

    # Check if all required files exist
    required_files = [model_path, data_path]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        st.error(f"❌ Missing required files: {', '.join(missing_files)}")
        st.stop()

    # Load model
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={'PositionalEncoding': PositionalEncoding}
    )

    # Load and preprocess data
    df = pd.read_csv(data_path, parse_dates=['time'])
    df.columns = df.columns.str.strip()  # Clean column names

    # Define feature categories (match training code)
    feature_categories = {
        'Target (What to Predict)': ['pressure'],
        'Temporal Features (Time-Series)': ['pump', 'water_sum', 'sand_ratio', 'sand_sum', 'viscosity'],
        'Spatial Features (Geological)': ['poisson', 'y', 'p_p', 'shmax', 'shmin', 'sv', 'p_d'],
        'Operational Features': ['JH', 'segment', 'perforate_num', 'perforate_dia', 'c_len', 'c_n', 'v_d']
    }

    # Fix missing values (same as training)
    critical_cols = sum(feature_categories.values(), [])
    existing_critical_cols = [col for col in critical_cols if col in df.columns]
    for col in existing_critical_cols:
        if df[col].isnull().sum() > 0:
            if col in feature_categories['Temporal Features (Time-Series)'] + feature_categories[
                'Spatial Features (Geological)']:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)

    # Feature engineering (same as training)
    X_cols = sum([v for k, v in feature_categories.items() if k != 'Target (What to Predict)'], [])
    y_col = feature_categories['Target (What to Predict)'][0]
    X = df[X_cols].copy()
    y = df[y_col].copy()

    # Force numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        X[col].fillna(X[col].median(), inplace=True)

    # Initialize and fit scalers/encoder (same as training)
    numeric_cols = X.columns
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X[numeric_cols] = scaler_X.fit_transform(X[numeric_cols])
    y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

    # Encode categorical features
    cat_cols = ['JH', 'segment']
    encoder = OneHotEncoder(sparse_output=False, drop='first')
    encoder.fit(X[cat_cols])

    # Merge encoded features
    cat_encoded = encoder.transform(X[cat_cols])
    cat_df = pd.DataFrame(
        cat_encoded,
        columns=[f'{col}_{val}' for col in cat_cols for val in encoder.categories_[list(cat_cols).index(col)][1:]]
    )
    X_processed = pd.concat([X.drop(cat_cols, axis=1), cat_df], axis=1).reset_index(drop=True).astype(np.float32)

    # Load training history (if available)
    history = None
    if os.path.exists(history_path):
        with open(history_path, 'rb') as f:
            history = pickle.load(f)

    return {
        'model': model,
        'df': df,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'encoder': encoder,
        'X_processed': X_processed,
        'feature_categories': feature_categories,
        'history': history,
        'seq_len': 10  # Same as training
    }


# Load all artifacts
artifacts = load_artifacts()
model = artifacts['model']
df = artifacts['df']
scaler_X = artifacts['scaler_X']
scaler_y = artifacts['scaler_y']
encoder = artifacts['encoder']
X_processed = artifacts['X_processed']
feature_categories = artifacts['feature_categories']
history = artifacts['history']
seq_len = artifacts['seq_len']

# --------------------------
# Sidebar: User Inputs (FIXED TEXT CONTRAST)
# --------------------------
st.sidebar.markdown("<div class='main-header'>🛢️ Well Selection</div>", unsafe_allow_html=True)

# Get unique wells and segments
unique_jh = sorted(df['JH'].unique())
selected_jh = st.sidebar.selectbox("Select Well/JH", unique_jh)

# Filter segments for selected well
well_data = df[df['JH'] == selected_jh]
unique_segments = sorted(well_data['segment'].unique())
selected_segment = st.sidebar.selectbox("Select Segment", unique_segments)

# Safety threshold (configurable by user)
safety_threshold = st.sidebar.slider(
    "Pressure Safety Threshold (MPa)",
    min_value=float(well_data['pressure'].min()),
    max_value=float(well_data['pressure'].max()),
    value=float(well_data['pressure'].quantile(0.9)),
    step=0.1,
    help="Set the maximum safe pressure for this well/segment"
)

# --------------------------
# Main Dashboard
# --------------------------
st.markdown("<div class='main-header'>Fracturing Pressure Prediction Dashboard</div>", unsafe_allow_html=True)

# Filter data for selected well/segment
filtered_data = df[(df['JH'] == selected_jh) & (df['segment'] == selected_segment)].copy()
filtered_data = filtered_data.sort_values('time').reset_index(drop=True)

# Check if data exists
if len(filtered_data) == 0:
    st.warning(f"No data found for Well {selected_jh}, Segment {selected_segment}")
    st.stop()


# --------------------------
# Step 1: Prepare Data for Prediction
# --------------------------
def prepare_prediction_input(data, scaler_X, encoder, X_processed, seq_len):
    """Prepare input sequence for prediction"""
    # Get feature columns
    X_cols = sum([v for k, v in feature_categories.items() if k != 'Target (What to Predict)'], [])
    X = data[X_cols].copy()

    # Force numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        X[col].fillna(X[col].median(), inplace=True)

    # Scale numeric features
    numeric_cols = X.columns
    X[numeric_cols] = scaler_X.transform(X[numeric_cols])

    # Encode categorical features
    cat_cols = ['JH', 'segment']
    cat_encoded = encoder.transform(X[cat_cols])
    cat_df = pd.DataFrame(
        cat_encoded,
        columns=[f'{col}_{val}' for col in cat_cols for val in encoder.categories_[list(cat_cols).index(col)][1:]]
    )

    # Merge and format
    X_processed_new = pd.concat([X.drop(cat_cols, axis=1), cat_df], axis=1).astype(np.float32)

    # Get last seq_len rows for prediction
    if len(X_processed_new) >= seq_len:
        input_seq = X_processed_new.iloc[-seq_len:].values.reshape(1, seq_len, -1)
        return input_seq
    else:
        return None


# Prepare input sequence
input_seq = prepare_prediction_input(filtered_data, scaler_X, encoder, X_processed, seq_len)

# --------------------------
# Step 2: Make Prediction (FIXED METRIC CARD TEXT)
# --------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("<div class='sub-header'>Current Status</div>", unsafe_allow_html=True)

    # Latest actual pressure
    latest_pressure = filtered_data['pressure'].iloc[-1]
    st.markdown(f"""
        <div class='metric-card'>
            <strong>Latest Actual Pressure</strong>
            <div>{latest_pressure:.2f} MPa</div>
        </div>
    """, unsafe_allow_html=True)

    # Latest pump rate
    latest_pump = filtered_data['pump'].iloc[-1]
    st.markdown(f"""
        <div class='metric-card'>
            <strong>Latest Pump Rate</strong>
            <div>{latest_pump:.2f} bbl/min</div>
        </div>
    """, unsafe_allow_html=True)

    # Latest sand ratio
    latest_sand = filtered_data['sand_ratio'].iloc[-1]
    st.markdown(f"""
        <div class='metric-card'>
            <strong>Latest Sand Ratio</strong>
            <div>{latest_sand:.2f} %</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("<div class='sub-header'>Prediction</div>", unsafe_allow_html=True)

    if input_seq is not None:
        # Make prediction
        pred_scaled = model.predict(input_seq, verbose=0)[0][0]
        pred_pressure = scaler_y.inverse_transform([[pred_scaled]])[0][0]

        # Display prediction (FIXED large text)
        st.markdown(f"""
            <div class='metric-card'>
                <strong>1-Minute Ahead Prediction</strong>
                <div>{pred_pressure:.2f} MPa</div>
            </div>
        """, unsafe_allow_html=True)

        # Prediction error (compare with last actual)
        if len(filtered_data) > seq_len:
            error = abs(latest_pressure - pred_pressure)
            st.markdown(f"""
                <div class='metric-card'>
                    <strong>Prediction Error (vs Latest)</strong>
                    <div>{error:.2f} MPa</div>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.warning(f"Not enough data (need {seq_len} data points, have {len(filtered_data)})")
        pred_pressure = None

with col3:
    st.markdown("<div class='sub-header'>Safety Alert</div>", unsafe_allow_html=True)

    if pred_pressure is not None:
        # Check safety threshold (FIXED high contrast alert text)
        if pred_pressure > safety_threshold:
            st.markdown(f"""
                <div class='alert-danger'>
                    <strong>🚨 OVERPRESSURE ALERT!</strong><br>
                    Predicted pressure ({pred_pressure:.2f} MPa) exceeds safety threshold ({safety_threshold:.2f} MPa)<br>
                    <strong>RECOMMENDATION:</strong> Reduce pump rate immediately.
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class='alert-safe'>
                    <strong>✅ SAFE OPERATIONS</strong><br>
                    Predicted pressure ({pred_pressure:.2f} MPa) is below safety threshold ({safety_threshold:.2f} MPa)<br>
                    <strong>STATUS:</strong> Operations can continue normally.
                </div>
            """, unsafe_allow_html=True)
    else:
        st.info("⚠️ Cannot generate safety alert (insufficient data)")

# --------------------------
# Step 3: Visualizations (FIXED PLOT TEXT READABILITY)
# --------------------------
st.markdown("<div class='sub-header'>Historical Trends</div>", unsafe_allow_html=True)

# Set plot style for high contrast
plt.style.use('default')
plt.rcParams['text.color'] = '#121212'
plt.rcParams['axes.labelcolor'] = '#121212'
plt.rcParams['xtick.color'] = '#121212'
plt.rcParams['ytick.color'] = '#121212'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = '#cccccc'

# Create tabs for different plots
tab1, tab2, tab3 = st.tabs(["Pressure Trend", "Pump Rate vs Pressure", "Model Performance"])

with tab1:
    # Plot pressure trend with prediction (FIXED text)
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot historical pressure (dark color for visibility)
    ax.plot(filtered_data['time'], filtered_data['pressure'], label='Actual Pressure', color='#1e40af', linewidth=2)

    # Add prediction point (bright color with high contrast)
    if pred_pressure is not None:
        # Create next time point
        last_time = filtered_data['time'].iloc[-1]
        next_time = last_time + pd.Timedelta(minutes=1)
        ax.scatter(next_time, pred_pressure, color='#dc2626', s=150, label='Predicted Pressure', zorder=5,
                   edgecolors='black')

    # Safety threshold line (bold red)
    ax.axhline(y=safety_threshold, color='#dc2626', linestyle='--', linewidth=2, label='Safety Threshold')

    # Set labels with high contrast
    ax.set_xlabel('Time', fontsize=14, color='#121212', fontweight=500)
    ax.set_ylabel('Pressure (MPa)', fontsize=14, color='#121212', fontweight=500)
    ax.set_title(f'Pressure Trend - Well {selected_jh}, Segment {selected_segment}', fontsize=16, color='#121212',
                 fontweight=600)
    ax.legend(fontsize=12, facecolor='white', edgecolor='#cccccc', framealpha=1.0)
    ax.grid(alpha=0.3, color='#cccccc')

    # Format x-axis for time
    plt.xticks(rotation=45, color='#121212')
    plt.yticks(color='#121212')
    plt.tight_layout()

    st.pyplot(fig)

with tab2:
    # Plot pump rate vs pressure (FIXED contrast)
    fig, ax = plt.subplots(figsize=(12, 6))

    # Scatter plot with high contrast colors
    scatter = ax.scatter(
        filtered_data['pump'],
        filtered_data['pressure'],
        c=filtered_data['time'],
        cmap='plasma',  # High contrast colormap
        alpha=0.8,
        s=80,
        edgecolors='black',  # Add black edges for visibility
        linewidth=0.5
    )

    # Safety threshold line
    ax.axhline(y=safety_threshold, color='#dc2626', linestyle='--', linewidth=2, label='Safety Threshold')

    # High contrast labels
    ax.set_xlabel('Pump Rate (bbl/min)', fontsize=14, color='#121212', fontweight=500)
    ax.set_ylabel('Pressure (MPa)', fontsize=14, color='#121212', fontweight=500)
    ax.set_title(f'Pump Rate vs Pressure - Well {selected_jh}, Segment {selected_segment}', fontsize=16,
                 color='#121212', fontweight=600)
    ax.legend(fontsize=12, facecolor='white', edgecolor='#cccccc', framealpha=1.0)
    ax.grid(alpha=0.3, color='#cccccc')

    # Add color bar with high contrast
    cbar = plt.colorbar(scatter)
    cbar.set_label('Time', fontsize=12, color='#121212', fontweight=500)
    cbar.ax.yaxis.set_tick_params(color='#121212')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#121212')

    # Fix tick colors
    plt.xticks(color='#121212')
    plt.yticks(color='#121212')
    plt.tight_layout()
    st.pyplot(fig)

with tab3:
    # Model performance metrics (FIXED text)
    if history is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        # Plot loss (high contrast colors)
        ax1.plot(history['loss'], label='Training Loss', color='#1e40af', linewidth=2)
        ax1.plot(history['val_loss'], label='Validation Loss', color='#dc2626', linewidth=2)
        best_epoch = history['val_loss'].index(min(history['val_loss']))
        ax1.axvline(x=best_epoch, color='#059669', linestyle='--', linewidth=2, label=f'Best Epoch ({best_epoch + 1})')
        ax1.set_xlabel('Epoch', fontsize=12, color='#121212', fontweight=500)
        ax1.set_ylabel('MSE Loss', fontsize=12, color='#121212', fontweight=500)
        ax1.set_title('Model Training Loss', fontsize=14, color='#121212', fontweight=600)
        ax1.legend(fontsize=11, facecolor='white', edgecolor='#cccccc', framealpha=1.0)
        ax1.grid(alpha=0.3, color='#cccccc')
        ax1.tick_params(colors='#121212')

        # Plot MAE (high contrast colors)
        ax2.plot(history['mean_absolute_error'], label='Training MAE', color='#1e40af', linewidth=2)
        ax2.plot(history['val_mean_absolute_error'], label='Validation MAE', color='#dc2626', linewidth=2)
        ax2.axvline(x=best_epoch, color='#059669', linestyle='--', linewidth=2, label=f'Best Epoch ({best_epoch + 1})')
        ax2.set_xlabel('Epoch', fontsize=12, color='#121212', fontweight=500)
        ax2.set_ylabel('MAE (MPa)', fontsize=12, color='#121212', fontweight=500)
        ax2.set_title('Model Training MAE', fontsize=14, color='#121212', fontweight=600)
        ax2.legend(fontsize=11, facecolor='white', edgecolor='#cccccc', framealpha=1.0)
        ax2.grid(alpha=0.3, color='#cccccc')
        ax2.tick_params(colors='#121212')

        plt.tight_layout()
        st.pyplot(fig)

        # Display model metrics (FIXED high contrast)
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.write(f"**Best Validation MAE:** {min(history['val_mean_absolute_error']):.2f} MPa")
        st.write(f"**Best Validation Loss:** {min(history['val_loss']):.4f}")
        st.write(
            f"**Training R² Score:** {1 - (history['loss'][-1] / np.var(scaler_y.inverse_transform(artifacts['df']['pressure'].values.reshape(-1, 1)))):.4f}")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Training history not available. Run the model training notebook first.")

# --------------------------
# Step 4: Data Table (FIXED READABILITY)
# --------------------------
st.markdown("<div class='sub-header'>Latest Data Points</div>", unsafe_allow_html=True)
# Show last 10 rows of filtered data with high contrast
display_cols = ['time', 'pressure', 'pump', 'water_sum', 'sand_ratio', 'sand_sum']
st.dataframe(
    filtered_data[display_cols].tail(10),
    use_container_width=True,
    column_config={
        "time": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm"),
        "pressure": st.column_config.NumberColumn("Pressure (MPa)", format="%.2f"),
        "pump": st.column_config.NumberColumn("Pump Rate (bbl/min)", format="%.2f"),
        "water_sum": st.column_config.NumberColumn("Water Sum (bbl)", format="%.2f"),
        "sand_ratio": st.column_config.NumberColumn("Sand Ratio (%)", format="%.2f"),
        "sand_sum": st.column_config.NumberColumn("Sand Sum (lb)", format="%.2f")
    }
)

# --------------------------
# Step 5: Download Options (FIXED BUTTONS)
# --------------------------
st.markdown("<div class='sub-header'>Download Options</div>", unsafe_allow_html=True)
col_download1, col_download2 = st.columns(2)

with col_download1:
    # Download filtered data
    csv_data = filtered_data.to_csv(index=False)
    st.download_button(
        label="📥 Download Well/Segment Data (CSV)",
        data=csv_data,
        file_name=f"well_{selected_jh}_segment_{selected_segment}_data.csv",
        mime="text/csv",
        type="primary"
    )

with col_download2:
    # Download prediction report
    if pred_pressure is not None:
        report = f"""
        Fracturing Pressure Prediction Report
        ====================================
        Well/JH: {selected_jh}
        Segment: {selected_segment}
        Report Time: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

        Latest Actual Pressure: {latest_pressure:.2f} MPa
        1-Minute Ahead Prediction: {pred_pressure:.2f} MPa
        Prediction Error: {abs(latest_pressure - pred_pressure):.2f} MPa
        Safety Threshold: {safety_threshold:.2f} MPa
        Safety Status: {'OVERPRESSURE' if pred_pressure > safety_threshold else 'SAFE'}

        Key Operational Parameters (Latest):
        - Pump Rate: {latest_pump:.2f} bbl/min
        - Sand Ratio: {latest_sand:.2f} %
        - Water Sum: {filtered_data['water_sum'].iloc[-1]:.2f} bbl
        - Sand Sum: {filtered_data['sand_sum'].iloc[-1]:.2f} lb

        Geological Parameters (Average):
        - Poisson's Ratio: {filtered_data['poisson'].mean():.4f}
        - SHmax: {filtered_data['shmax'].mean():.2f} MPa
        - SHmin: {filtered_data['shmin'].mean():.2f} MPa
        - Sv: {filtered_data['sv'].mean():.2f} MPa
        """
        st.download_button(
            label="📄 Download Prediction Report (TXT)",
            data=report,
            file_name=f"prediction_report_well_{selected_jh}_segment_{selected_segment}.txt",
            mime="text/plain",
            type="secondary"
        )

# --------------------------
# Footer (FIXED TEXT)
# --------------------------
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #404040; font-size: 14px;'>
        <strong>Fracturing Pressure Prediction System</strong> | Built with Streamlit & TensorFlow<br>
        Data last updated: {latest_update} | All values are in metric units
    </div>
""".format(latest_update=df['time'].max().strftime('%Y-%m-%d %H:%M:%S')), unsafe_allow_html=True)