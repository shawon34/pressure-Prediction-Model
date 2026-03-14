# --------------------------
# main.py (Complete Fixed Code)
# --------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


# --------------------------
# 1. Define Custom PositionalEncoding Class (Embedded in main.py)
# --------------------------
class PositionalEncoding(layers.Layer):
    def __init__(self, d_model, max_seq_len=500):
        super(PositionalEncoding, self).__init__()
        pos = np.arange(max_seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = np.zeros((max_seq_len, d_model))
        pe[:, 0::2] = np.sin(pos * div_term)
        pe[:, 1::2] = np.cos(pos * div_term)
        self.pe = tf.convert_to_tensor(pe[np.newaxis, ...], dtype=tf.float32)

    def call(self, x):
        seq_len = tf.shape(x)[1]
        return x + self.pe[:, :seq_len, :]


# --------------------------
# 2. Transformer Encoder Block (Embedded in main.py)
# --------------------------
def transformer_encoder_block(d_model, num_heads, dff, dropout_rate=0.1):
    inputs = layers.Input(shape=(None, d_model))
    # Multi-Head Attention
    attn_output = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model, dropout_rate=dropout_rate
    )(inputs, inputs)
    attn_output = layers.Add()([inputs, attn_output])  # Residual Connection
    attn_output = layers.LayerNormalization(epsilon=1e-6)(attn_output)
    # Feed-Forward Network
    ffn_output = layers.Dense(dff, activation='relu')(attn_output)
    ffn_output = layers.Dense(d_model)(ffn_output)
    ffn_output = layers.Dropout(dropout_rate)(ffn_output)
    ffn_output = layers.Add()([attn_output, ffn_output])  # Residual Connection
    outputs = layers.LayerNormalization(epsilon=1e-6)(ffn_output)
    return models.Model(inputs=inputs, outputs=outputs)


# --------------------------
# 3. Load & Preprocess Data (Same as Before)
# --------------------------
# Load CSV (update path if needed)
df = pd.read_csv('data with geo.csv', parse_dates=['time'])

# Clean column names (remove leading/trailing spaces)
df.columns = df.columns.str.strip()

# Define feature categories (no time column)
feature_categories = {
    'Target (What to Predict)': ['pressure'],
    'Temporal Features (Time-Series)': ['pump', 'water_sum', 'sand_ratio', 'sand_sum', 'viscosity'],
    'Spatial Features (Geological)': ['poisson', 'y', 'p_p', 'shmax', 'shmin', 'sv', 'p_d'],
    'Operational Features': ['JH', 'segment', 'perforate_num', 'perforate_dia', 'c_len', 'c_n', 'v_d']
}

# Fix missing values
critical_cols = sum(feature_categories.values(), [])
existing_critical_cols = [col for col in critical_cols if col in df.columns]
missing_summary = df[existing_critical_cols].isnull().sum()
missing_summary = missing_summary[missing_summary > 0]

if len(missing_summary) > 0:
    print(f"\n=== Fixing Missing Values ===")
    for col, cnt in missing_summary.items():
        if col in feature_categories['Temporal Features (Time-Series)'] + feature_categories[
            'Spatial Features (Geological)']:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
        print(f"  ✅ {col}: Imputed {cnt} missing values")
else:
    print("\n✅ No missing values in critical features")

# Feature Engineering
X_cols = sum([v for k, v in feature_categories.items() if k != 'Target (What to Predict)'], [])
y_col = feature_categories['Target (What to Predict)'][0]
X = df[X_cols].copy()
y = df[y_col].copy()

# Force numeric
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce')
    X[col].fillna(X[col].median(), inplace=True)

# Normalize
numeric_cols = X.columns
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X[numeric_cols] = scaler_X.fit_transform(X[numeric_cols])
y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

# Encode categorical features
cat_cols = ['JH', 'segment']
encoder = OneHotEncoder(sparse_output=False, drop='first')
cat_encoded = encoder.fit_transform(X[cat_cols])
cat_df = pd.DataFrame(
    cat_encoded,
    columns=[f'{col}_{val}' for col in cat_cols for val in encoder.categories_[list(cat_cols).index(col)][1:]]
)
X_processed = pd.concat([X.drop(cat_cols, axis=1), cat_df], axis=1).reset_index(drop=True).astype(np.float32)

# Create sequences
seq_len = 10


def create_sequences(X, y, seq_len=10):
    X_seqs, y_seqs = [], []
    for (jh, seg), group in df.groupby(['JH', 'segment']):
        group_idx = group.index
        if len(group_idx) < seq_len + 1:
            continue
        X_group = X_processed.loc[group_idx].values
        y_group = y_scaled[group_idx]
        for i in range(len(X_group) - seq_len):
            X_seqs.append(X_group[i:i + seq_len])
            y_seqs.append(y_group[i + seq_len])
    return np.array(X_seqs, dtype=np.float32), np.array(y_seqs, dtype=np.float32)


X_seq, y_seq = create_sequences(X_processed, y_scaled, seq_len=seq_len)
split_idx = int(len(X_seq) * 0.8)
X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

# --------------------------
# 4. Load Trained Model & Evaluate
# --------------------------
# Load the best model
def load_model(param, custom_objects):
    pass


best_model = load_model(
    'best_fracturing_transformer.h5',
    custom_objects={'PositionalEncoding': PositionalEncoding}
)

# Predict and evaluate
y_pred_scaled = best_model.predict(X_test, verbose=0).flatten()
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_test_original = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

# Calculate metrics
mae = mean_absolute_error(y_test_original, y_pred)
rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
r2 = r2_score(y_test_original, y_pred)

# Print results
print("\n=== 📊 Model Performance (Test Set) ===")
print(f"Mean Absolute Error (MAE): {mae:.2f} MPa")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} MPa")
print(f"R² Score: {r2:.4f} (explains {r2 * 100:.1f}% of pressure variance)")

# --------------------------
# 5. Plot Results (Optional)
# --------------------------
# Predicted vs Actual plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test_original[:500], y_pred[:500], alpha=0.6, color='blue', s=10)
plt.plot([y_test_original.min(), y_test_original.max()],
         [y_test_original.min(), y_test_original.max()],
         'r--', label='Perfect Prediction')
plt.xlabel('Actual Pressure (MPa)')
plt.ylabel('Predicted Pressure (MPa)')
plt.title('Predicted vs Actual Fracturing Pressure')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
