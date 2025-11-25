# === d:/python/cyber_breach_detection.py ===
import os
import glob
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib
import matplotlib.pyplot as plt

# -----------------------
# User config
# -----------------------
CSV_FOLDER = r"C:\Users\Hp\Downloads\archive"  # Your CSV folder
MODEL_DIR = r"D:\python\models"
SAMPLE_FRAC = 0.05
RANDOM_STATE = 42
BATCH_SIZE = 512
EPOCHS_BINARY = 10
EPOCHS_MULTI = 12

os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------
# TensorFlow check
# -----------------------
USE_TF = True
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    print("✅ TensorFlow found: Keras will be used for NN models.")
except:
    USE_TF = False
    from sklearn.ensemble import RandomForestClassifier
    print("⚠ TensorFlow not found. Using RandomForest instead.")

# -----------------------
# Helpers
# -----------------------
def discover_csv_files(folder_path):
    files = glob.glob(os.path.join(folder_path, "**", "*.csv"), recursive=True)
    files = sorted(files)
    return files

def load_and_combine_csv(folder_path, sample_frac=SAMPLE_FRAC):
    files = discover_csv_files(folder_path)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder_path} or subfolders!")
    print(f"✅ Found {len(files)} CSV files:")
    for f in files:
        print("  " + f)
    df_list = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df_list.append(df)
        except Exception as e:
            print(f"⚠ Skipping {f} due to read error: {e}")
    if not df_list:
        raise RuntimeError("No CSV files could be read successfully.")
    combined = pd.concat(df_list, ignore_index=True)
    print(f"Original combined dataset rows: {len(combined)}")
    if 0 < sample_frac < 1:
        combined = combined.sample(frac=sample_frac, random_state=RANDOM_STATE)
        print(f"Sampled {len(combined)} rows ({sample_frac*100}%) for memory efficiency")
    return combined

def clean_and_prepare_df(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    if 'Label' not in df.columns:
        raise KeyError("Dataset must contain a 'Label' column.")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    feature_cols = [c for c in df.columns if c != 'Label']
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df.dropna(inplace=True)
    return df

def stratified_split_safe(X, y, test_size=0.2):
    if len(np.unique(y)) > 1:
        return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
    else:
        return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)

# -----------------------
# Load CSVs
# -----------------------
print("\n📥 Loading CSV files from archive...")
try:
    df = load_and_combine_csv(CSV_FOLDER)
except Exception as e:
    print(f"\n❌ Failed to load CSVs: {e}")
    sys.exit(1)

print("\nColumns detected:")
print(df.columns.tolist())

# -----------------------
# Binary classification
# -----------------------
print("\n" + "="*60)
print("Binary classification (BENIGN vs ATTACK)")
try:
    bin_df = clean_and_prepare_df(df)
    bin_df['Label'] = bin_df['Label'].astype(str).str.strip().str.upper()
    bin_df['Label'] = np.where(bin_df['Label'] == 'BENIGN', 'BENIGN', 'ATTACK')
    print("Binary dataset shape:", bin_df.shape)

    X = bin_df.drop('Label', axis=1)
    y = bin_df['Label']

    le_bin = LabelEncoder()
    y_enc = le_bin.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = stratified_split_safe(X_scaled, y_enc)

    if USE_TF:
        early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        model = Sequential([
            Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        history = model.fit(X_train, y_train, epochs=EPOCHS_BINARY, batch_size=BATCH_SIZE,
                  validation_split=0.2, callbacks=[early_stop], verbose=1)
        y_pred = (model.predict(X_test) > 0.5).astype(int).ravel()
        model.save(os.path.join(MODEL_DIR, "binary_breach_model.h5"))

        # Plot training history
        plt.figure()
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Binary Model Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.show()

        plt.figure()
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Binary Model Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.show()

    else:
        clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        joblib.dump(clf, os.path.join(MODEL_DIR, "binary_breach_model_rf.joblib"))

    joblib.dump(scaler, os.path.join(MODEL_DIR, "binary_scaler.pkl"))
    joblib.dump(le_bin, os.path.join(MODEL_DIR, "binary_label_encoder.pkl"))

    # Confusion Matrix
    cm_bin = confusion_matrix(y_test, y_pred)
    disp_bin = ConfusionMatrixDisplay(cm_bin, display_labels=le_bin.classes_)
    disp_bin.plot(cmap=plt.cm.Blues)
    plt.title("Binary Classification Confusion Matrix")
    plt.show()

    print("\nBinary Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=le_bin.classes_))

except Exception as e:
    print(f"\n❌ Binary classification failed: {e}")

# -----------------------
# Multi-class classification
# -----------------------
print("\n" + "="*60)
print("Multi-class classification (original labels)")
try:
    multi_df = clean_and_prepare_df(df)
    multi_df['Label'] = multi_df['Label'].astype(str).str.strip()

    X = multi_df.drop('Label', axis=1)
    y = multi_df['Label']

    le_multi = LabelEncoder()
    y_enc_m = le_multi.fit_transform(y)

    scaler_m = StandardScaler()
    X_scaled_m = scaler_m.fit_transform(X)

    X_train_m, X_test_m, y_train_m, y_test_m = stratified_split_safe(X_scaled_m, y_enc_m)

    num_classes = len(np.unique(y_enc_m))
    if USE_TF:
        early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        model_m = Sequential([
            Dense(128, activation='relu', input_shape=(X_train_m.shape[1],)),
            Dropout(0.4),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(num_classes, activation='softmax')
        ])
        model_m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        history_m = model_m.fit(X_train_m, y_train_m, epochs=EPOCHS_MULTI, batch_size=BATCH_SIZE,
                                validation_split=0.2, callbacks=[early_stop], verbose=1)
        y_pred_m = np.argmax(model_m.predict(X_test_m), axis=1)
        model_m.save(os.path.join(MODEL_DIR, "multi_breach_model.h5"))

        # Plot training history
        plt.figure()
        plt.plot(history_m.history['accuracy'], label='Train Accuracy')
        plt.plot(history_m.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Multi-Class Model Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.show()

        plt.figure()
        plt.plot(history_m.history['loss'], label='Train Loss')
        plt.plot(history_m.history['val_loss'], label='Validation Loss')
        plt.title('Multi-Class Model Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.show()

    else:
        clf_m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)
        clf_m.fit(X_train_m, y_train_m)
        y_pred_m = clf_m.predict(X_test_m)
        joblib.dump(clf_m, os.path.join(MODEL_DIR, "multi_breach_model_rf.joblib"))

    joblib.dump(scaler_m, os.path.join(MODEL_DIR, "multi_scaler.pkl"))
    joblib.dump(le_multi, os.path.join(MODEL_DIR, "multi_label_encoder.pkl"))

    # Confusion Matrix
    cm_multi = confusion_matrix(y_test_m, y_pred_m)
    disp_multi = ConfusionMatrixDisplay(cm_multi, display_labels=le_multi.classes_)
    plt.figure(figsize=(12,8))
    disp_multi.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title("Multi-Class Classification Confusion Matrix")
    plt.show()

    print("\nMulti-Class Classification Report:\n")
    print(classification_report(y_test_m, y_pred_m, target_names=le_multi.classes_, zero_division=0))

except Exception as e:
    print(f"\n❌ Multi-class classification failed: {e}")

print("\n✅ All done. Models, scalers, encoders, confusion matrices, and training graphs saved/displayed in:", MODEL_DIR)
