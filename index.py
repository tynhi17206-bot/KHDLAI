import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")
# Thư viện tải dataset từ Kaggle
import kagglehub
from kagglehub import KaggleDatasetAdapter
# Cấu hình đường dẫn đầu ra
OUTPUT_DIR = r"D:\KHDLAI"
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
def load_data_from_kaggle():
    print("==================================================")
    print(" Đang tải dữ liệu từ Kaggle bằng kagglehub... ")
    print("==================================================")
    try:
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "zara2099/financial-statement-anomaly-dataset",
            "Financial Statement Anomaly Dataset.csv",
        )
        print(" Tải dữ liệu thành công!")
        print(f"Kích thước tập dữ liệu thô: {df.shape[0]} dòng, {df.shape[1]} cột")
        return df
    except Exception as e:
        print(f"❌ Lỗi khi tải dữ liệu từ Kaggle: {e}")
        sys.exit(1)
def clean_and_prepare_dataset(df):
    print("\n--- 1. Tiến hành làm sạch dữ liệu ---")
    # Chuẩn hóa tên cột
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    
    # Loại bỏ bản ghi trùng lặp
    initial_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicate_rows = initial_rows - len(df)
    if duplicate_rows > 0:
        print(f"  - Đã loại bỏ {duplicate_rows} dòng trùng lặp.")
    
    # Điền giá trị thiếu (nếu có) bằng median cho các cột số
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if numeric_cols:
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
    # Mã hóa nhãn cột mục tiêu financial_status
    if "financial_status" in df.columns:
        df["financial_status"] = df["financial_status"].astype("category")
        df["financial_status_code"] = df["financial_status"].cat.codes
        print("  - Đã mã hóa nhãn 'financial_status' thành 'financial_status_code'.")
    else:
        raise ValueError("Không tìm thấy cột nhãn 'financial_status' trong tập dữ liệu.")
        
    print(f"Kích thước dữ liệu sau khi làm sạch: {df.shape[0]} dòng, {df.shape[1]} cột")
    return df
def perform_eda(df):
    print("\n--- 2. Khảo sát dữ liệu (EDA) ---")
    class_counts = df['financial_status'].value_counts()
    print("Phân phối nhãn cột financial_status:")
    for cls, count in class_counts.items():
        pct = (count / len(df)) * 100
        print(f"  - {cls}: {count} mẫu ({pct:.2f}%)")
        
    # Vẽ biểu đồ phân phối lớp
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="whitegrid")
    colors = ['#4CAF50', '#FF9800', '#F44336'] # Green, Orange, Red
    ax = sns.barplot(x=class_counts.index, y=class_counts.values, palette=colors)
    plt.title("Phân phối Trạng thái Tài chính (Financial Status)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Trạng thái", fontsize=12)
    plt.ylabel("Số lượng mẫu", fontsize=12)
    
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}\n({p.get_height()/len(df)*100:.1f}%)", 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='center', xytext=(0, 10), 
                    textcoords='offset points', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    print(" Đã hiển thị biểu đồ phân phối.")
def split_and_scale_data(df):
    print("\n--- 3. Chia tập Train/Test và Chuẩn hóa đặc trưng ---")
    X = df.drop(columns=['financial_status', 'financial_status_code'])
    y = df['financial_status_code']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    numeric_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    scaler = StandardScaler()
    
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    print(f"Số lượng mẫu huấn luyện (Train): {X_train.shape[0]}")
    print(f"Số lượng mẫu kiểm thử (Test):   {X_test.shape[0]}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, numeric_cols
def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    print("\n--- 4. Huấn luyện các mô hình phát hiện gian lận ---")
    results = {}
    
    # 1. Random Forest Baseline
    print("\n[Mô hình 1] Random Forest Baseline (Không cân bằng)")
    rf_base = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_base.fit(X_train, y_train)
    y_pred_base = rf_base.predict(X_test)
    y_prob_base = rf_base.predict_proba(X_test)
    print("Kết quả đánh giá Baseline:")
    print(classification_report(y_test, y_pred_base, zero_division=0))
    results['RF_Baseline'] = {'y_pred': y_pred_base, 'y_prob': y_prob_base}
    
    # 2. Random Forest Balanced
    print("\n[Mô hình 2] Random Forest Balanced (class_weight='balanced')")
    rf_bal = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_bal.fit(X_train, y_train)
    y_pred_bal = rf_bal.predict(X_test)
    y_prob_bal = rf_bal.predict_proba(X_test)
    print("Kết quả đánh giá Balanced:")
    print(classification_report(y_test, y_pred_bal, zero_division=0))
    results['RF_Balanced'] = {'y_pred': y_pred_bal, 'y_prob': y_prob_bal, 'model': rf_bal}
    
    # 3. XGBoost Classifier
    print("\n[Mô hình 3] XGBoost Classifier (Áp dụng trọng số mẫu)")
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    weights_dict = dict(zip(classes, weights))
    sample_weights = y_train.map(weights_dict)
    
    xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='mlogloss', use_label_encoder=False)
    xgb.fit(X_train, y_train, sample_weight=sample_weights)
    y_pred_xgb = xgb.predict(X_test)
    y_prob_xgb = xgb.predict_proba(X_test)
    print("Kết quả đánh giá XGBoost:")
    print(classification_report(y_test, y_pred_xgb, zero_division=0))
    results['XGBoost'] = {'y_pred': y_pred_xgb, 'y_prob': y_prob_xgb}
    
    # 4. Isolation Forest
    print("\n[Mô hình 4] Isolation Forest (Học không giám sát)")
    iso = IsolationForest(n_estimators=150, contamination=0.3, random_state=42)
    iso.fit(X_train)
    scores = iso.score_samples(X_test)
    anomaly_scores = -scores
    
    y_test_binary = (y_test != 2).astype(int)
    fpr_if, tpr_if, _ = roc_curve(y_test_binary, anomaly_scores)
    auc_if = auc(fpr_if, tpr_if)
    print(f"Isolation Forest ROC AUC (Bất thường vs Bình thường): {auc_if:.4f}")
    results['Isolation_Forest'] = {'scores': anomaly_scores, 'fpr': fpr_if, 'tpr': tpr_if, 'auc': auc_if}
    
    return results, rf_bal
def save_visualizations(results, y_test, rf_model, feature_names):
    print("\n--- 5. Vẽ và Lưu các biểu đồ kết quả đánh giá ---")
    class_labels = ['Anomaly (0)', 'High Risk (1)', 'Normal (2)']
    
    # 1. Confusion Matrix
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    models = ['RF_Baseline', 'RF_Balanced', 'XGBoost']
    titles = ['RF Baseline', 'RF Balanced', 'XGBoost']
    
    for i, model_name in enumerate(models):
        cm = confusion_matrix(y_test, results[model_name]['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=class_labels, yticklabels=class_labels, cbar=False)
        axes[i].set_title(titles[i], fontweight='bold')
        axes[i].set_xlabel('Dự đoán')
        axes[i].set_ylabel('Thực tế')
    plt.tight_layout()
    plt.show()
    print("  - Đã hiển thị Ma trận nhầm lẫn.")
    
    # 2. Feature Importance
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    feat_imp_df = pd.DataFrame({'Feature': [feature_names[i] for i in indices], 'Importance': importances[indices]})
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
    plt.title("Đặc trưng quan trọng nhất phát hiện bất thường tài chính (Random Forest)", fontsize=13, fontweight='bold')
    plt.xlabel("Mức độ quan trọng")
    plt.ylabel("Đặc trưng báo cáo tài chính")
    plt.tight_layout()
    plt.show()
    print("  - Đã hiển thị Tầm quan trọng đặc trưng.")
    
    # 3. ROC Curves
    plt.figure(figsize=(10, 8))
    y_test_binary = (y_test != 2).astype(int)
    
    for model_name, color, style in [('RF_Baseline', '#7f8c8d', '--'), ('RF_Balanced', '#2ecc71', '-'), ('XGBoost', '#e67e22', '-')]:
        prob_anom = 1.0 - results[model_name]['y_prob'][:, 2]
        fpr, tpr, _ = roc_curve(y_test_binary, prob_anom)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.4f})", color=color, linestyle=style, linewidth=2)
        
    # Isolation Forest
    plt.plot(results['Isolation_Forest']['fpr'], results['Isolation_Forest']['tpr'],
             label=f"Isolation Forest (AUC = {results['Isolation_Forest']['auc']:.4f})", color='#9b59b6', linestyle='-.', linewidth=2)
             
    plt.plot([0, 1], [0, 1], 'k--', label="Random Guess (AUC = 0.50)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tỷ lệ Dương tính giả (FPR)')
    plt.ylabel('Tỷ lệ Dương tính thật (TPR)')
    plt.title('Đường cong ROC so sánh các mô hình', fontsize=13, fontweight='bold')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
    print("  - Đã hiển thị Đường cong ROC.")
def main():
    df = load_data_from_kaggle()
    df = clean_and_prepare_dataset(df)
    perform_eda(df)
    X_train, X_test, y_train, y_test, feature_names = split_and_scale_data(df)
    results, rf_model = train_and_evaluate(X_train, X_test, y_train, y_test, feature_names)
    save_visualizations(results, y_test, rf_model, feature_names)
    print("\n==================================================")
    print(" CHẠY MÔ HÌNH VÀ PHÂN TÍCH THÀNH CÔNG! ")
    print("==================================================")
if __name__ == "__main__":
    main()
