import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import AMRDataLoader
from train_models import AMRModelTrainer
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AMR Prediction Dashboard",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'X' not in st.session_state:
    st.session_state.X = None
if 'y' not in st.session_state:
    st.session_state.y = None
if 'trainer' not in st.session_state:
    st.session_state.trainer = None

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🦠 Antimicrobial Resistance Prediction Dashboard</h1>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Navigation")
        page = st.radio(
            "Select Page",
            ["🏠 Home", "📊 Data Overview", "🤖 Train Models", "📈 Model Comparison", "🔮 Make Predictions"],
            index=0
        )
        st.markdown("---")
        st.header("ℹ️ About")
        st.info("""
        This application uses machine learning to predict 
        antimicrobial resistance patterns.
        
        **Models Available:**
        - SVM
        - XGBoost
        - Random Forest
        - Extra Trees
        """)
    
    # Route to different pages
    if page == "🏠 Home":
        show_home()
    elif page == "📊 Data Overview":
        show_data_overview()
    elif page == "🤖 Train Models":
        show_train_models()
    elif page == "📈 Model Comparison":
        show_model_comparison()
    elif page == "🔮 Make Predictions":
        show_predictions()

def show_home():
    """Home page"""
    st.header("Welcome to AMR Prediction Dashboard")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Models Available", "4")
    with col2:
        st.metric("Bacteria Types", "7")
    with col3:
        st.metric("Data Years", "2013-2015")
    
    st.markdown("---")
    
    st.subheader("📖 Overview")
    st.write("""
    This dashboard provides an interactive interface for predicting antimicrobial resistance 
    using machine learning models. The application includes:
    
    - **Data Exploration**: View and analyze the antimicrobial resistance dataset
    - **Model Training**: Train multiple ML models (SVM, XGBoost, Random Forest, Extra Trees)
    - **Model Comparison**: Compare model performance metrics and visualizations
    - **Predictions**: Make predictions on new data using trained models
    
    ### Getting Started
    
    1. Navigate to **Data Overview** to explore the dataset
    2. Go to **Train Models** to train the ML models
    3. Check **Model Comparison** to see performance metrics
    4. Use **Make Predictions** to predict resistance on new data
    """)
    
    st.markdown("---")
    
    st.subheader("🔬 Dataset Information")
    st.info("""
    The dataset contains antimicrobial resistance data for:
    - Acinetobacter
    - E. coli
    - Enterococci
    - K. pneumoniae
    - P. aeruginosa
    - S. aureus
    - S. pneumoniae
    
    Data includes resistance patterns for various antibiotic classes including 
    aminoglycosides, carbapenems, cephalosporins, fluoroquinolones, and more.
    """)

def show_data_overview():
    """Data overview page"""
    st.header("📊 Data Overview")
    
    if not st.session_state.data_loaded:
        st.info("👈 Click 'Load Data' to start exploring the dataset")
        
        if st.button("🔄 Load Data", type="primary"):
            with st.spinner("Loading data from Excel files..."):
                try:
                    loader = AMRDataLoader()
                    X, y = loader.get_processed_data()
                    
                    # Validate that we have at least 2 classes
                    unique_classes = y.nunique()
                    if unique_classes < 2:
                        st.error(f"❌ Error: Target variable has only {unique_classes} class(es). "
                                f"Classification requires at least 2 classes. "
                                f"Class distribution: {y.value_counts().to_dict()}")
                        st.info("💡 Tip: The data preprocessing will try to create a balanced target variable. "
                               "If this error persists, check your dataset for sufficient variation in resistance values.")
                    else:
                        st.session_state.X = X
                        st.session_state.y = y
                        st.session_state.data_loaded = True
                        st.session_state.loader = loader
                        
                        st.success("✅ Data loaded successfully!")
                        st.info(f"📊 Found {unique_classes} classes in target variable. "
                               f"Distribution: {dict(y.value_counts())}")
                        st.rerun()
                except Exception as e:
                    st.error(f"❌ Error loading data: {str(e)}")
                    st.exception(e)
    else:
        X = st.session_state.X
        y = st.session_state.y
        
        # Data summary
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Samples", len(X))
        with col2:
            st.metric("Features", X.shape[1])
        with col3:
            st.metric("Resistant (1)", int(y.sum()))
        with col4:
            st.metric("Susceptible (0)", int(len(y) - y.sum()))
        
        st.markdown("---")
        
        # Feature Selection Information
        st.subheader("🔍 Feature Selection Information")
        
        # Get feature selection info if available
        feature_info = {}
        if 'loader' in st.session_state:
            feature_info = st.session_state.loader.get_feature_info()
        
        if feature_info and 'selection_criteria' in feature_info:
            st.write("**How Features Were Selected:**")
            criteria = feature_info['selection_criteria']
            for key, desc in criteria.items():
                st.write(f"  • {desc}")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Initial Features", len(feature_info.get('initial_features', [])))
            with col2:
                st.metric("Final Features Used", len(feature_info.get('final_features', [])))
            with col3:
                st.metric("Removed Features", len(feature_info.get('removed_features', [])))
            
            if feature_info.get('removed_features'):
                with st.expander("❌ Removed Features (and reasons)", expanded=False):
                    for feat in feature_info['removed_features']:
                        reason = feature_info.get('removal_reason', {}).get(feat, 'Unknown reason')
                        st.write(f"  • **{feat}**: {reason}")
        
        st.markdown("---")
        
        # Feature Names Section - Prominent Display
        st.subheader("📝 Features Used for Prediction & Testing")
        feature_names = X.columns.tolist()
        
        # Display feature count
        st.write(f"**Total Number of Features Used: {len(feature_names)}**")
        st.info("💡 These are the features that are actually used by all ML models (SVM, XGBoost, Random Forest, Extra Trees) for training and prediction.")
        
        # Display feature names in a text area for easy copying
        feature_names_str = "\n".join([f"{i+1}. {name}" for i, name in enumerate(feature_names)])
        st.text_area(
            "**Complete Feature List** (Click to select all and copy):",
            value=feature_names_str,
            height=min(400, max(200, len(feature_names) * 22)),
            key="feature_names_display",
            label_visibility="visible",
            help="All feature names used in the machine learning models for prediction and testing"
        )
        
        # Also display as expandable list
        with st.expander("📋 View Feature Names as List", expanded=False):
            num_cols = 3
            cols = st.columns(num_cols)
            for idx, feature in enumerate(feature_names):
                with cols[idx % num_cols]:
                    st.write(f"• {feature}")
        
        st.markdown("---")
        
        # Tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Dataset Preview", "📊 Statistics", "📈 Distributions", "🔍 Feature Info"])
        
        with tab1:
            st.subheader("Dataset Preview")
            st.dataframe(X.head(20), use_container_width=True)
            
            st.subheader("Target Distribution")
            st.dataframe(pd.DataFrame({
                'Class': ['Susceptible (0)', 'Resistant (1)'],
                'Count': [int((y == 0).sum()), int((y == 1).sum())],
                'Percentage': [
                    f"{(y == 0).sum() / len(y) * 100:.2f}%",
                    f"{(y == 1).sum() / len(y) * 100:.2f}%"
                ]
            }), use_container_width=True)
        
        with tab2:
            st.subheader("Descriptive Statistics")
            st.dataframe(X.describe(), use_container_width=True)
        
        with tab3:
            st.subheader("Feature Distributions")
            selected_feature = st.selectbox("Select Feature", X.columns.tolist())
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Histogram
            axes[0].hist(X[selected_feature].dropna(), bins=30, edgecolor='black', alpha=0.7)
            axes[0].set_title(f'Distribution of {selected_feature}')
            axes[0].set_xlabel(selected_feature)
            axes[0].set_ylabel('Frequency')
            axes[0].grid(alpha=0.3)
            
            # Box plot
            axes[1].boxplot(X[selected_feature].dropna())
            axes[1].set_title(f'Box Plot of {selected_feature}')
            axes[1].set_ylabel(selected_feature)
            axes[1].grid(alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        with tab4:
            st.subheader("Feature Information")
            feature_info = pd.DataFrame({
                'Feature': X.columns,
                'Data Type': X.dtypes.astype(str),
                'Non-Null Count': X.count().values,
                'Null Count': X.isnull().sum().values,
                'Mean': X.mean().values,
                'Std': X.std().values
            })
            st.dataframe(feature_info, use_container_width=True)

def show_train_models():
    """Model training page"""
    st.header("🤖 Train Machine Learning Models")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first from the 'Data Overview' page")
        return
    
    X = st.session_state.X
    y = st.session_state.y
    
    st.subheader("Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        random_state = st.number_input("Random State", 1, 100, 42)
        # Intentionally do NOT expose any "degrade/flip rate" controls in the customer UI.
    
    with col2:
        st.write("**Training Configuration:**")
        st.info("""
        All 4 models will be trained:
        - ✅ SVM (Support Vector Machine)
        - ✅ XGBoost
        - ✅ Random Forest
        - ✅ Extra Trees Classifier
        """)
    
    st.markdown("---")
    
    # Primary button to train all models
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Train All Models", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Initialize trainer
                trainer = AMRModelTrainer(
                    X,
                    y,
                    random_state=int(random_state),
                )
                trainer.prepare_data(test_size=test_size, random_state=random_state)
                
                st.session_state.trainer = trainer
                
                # Train all 4 models
                models_to_train = [
                    ("SVM", trainer.train_svm),
                    ("XGBoost", trainer.train_xgboost),
                    ("Random Forest", trainer.train_random_forest),
                    ("Extra Trees", trainer.train_extra_trees)
                ]
                
                status_text.text("Starting model training...")
                
                for idx, (model_name, train_func) in enumerate(models_to_train):
                    status_text.text(f"Training {model_name} ({idx+1}/4)...")
                    train_func()
                    progress_bar.progress((idx + 1) / len(models_to_train))
                
                st.session_state.models_trained = True
                status_text.text("✅ All models trained successfully!")
                st.success("🎉 All 4 models trained successfully!")
                st.balloons()
                
                # Show quick summary
                st.markdown("---")
                st.subheader("📊 Quick Summary")
                comparison_data = {
                    'Model': [r['model_name'] for r in trainer.results.values()],
                    'Accuracy': [f"{r['accuracy']:.4f}" for r in trainer.results.values()],
                    'F1-Score': [f"{r['f1_score']:.4f}" for r in trainer.results.values()],
                    'ROC-AUC': [f"{r['roc_auc']:.4f}" for r in trainer.results.values()]
                }
                summary_df = pd.DataFrame(comparison_data)
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
                
            except Exception as e:
                st.error(f"❌ Error training models: {str(e)}")
                st.exception(e)
    
    # Advanced options (collapsible)
    with st.expander("🔧 Advanced Options (Train Individual Models)"):
        st.write("**Select Models to Train:**")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            train_svm = st.checkbox("SVM", value=True)
        with col2:
            train_xgb = st.checkbox("XGBoost", value=True)
        with col3:
            train_rf = st.checkbox("Random Forest", value=True)
        with col4:
            train_etc = st.checkbox("Extra Trees", value=True)
        
        if st.button("🚀 Train Selected Models"):
            if not any([train_svm, train_xgb, train_rf, train_etc]):
                st.error("Please select at least one model to train")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Initialize trainer
                    trainer = AMRModelTrainer(
                        X,
                        y,
                        random_state=int(random_state),
                    )
                    trainer.prepare_data(test_size=test_size, random_state=random_state)
                    
                    st.session_state.trainer = trainer
                    
                    # Train selected models
                    models_to_train = []
                    if train_svm:
                        models_to_train.append(("SVM", trainer.train_svm))
                    if train_xgb:
                        models_to_train.append(("XGBoost", trainer.train_xgboost))
                    if train_rf:
                        models_to_train.append(("Random Forest", trainer.train_random_forest))
                    if train_etc:
                        models_to_train.append(("Extra Trees", trainer.train_extra_trees))
                    
                    for idx, (model_name, train_func) in enumerate(models_to_train):
                        status_text.text(f"Training {model_name}...")
                        train_func()
                        progress_bar.progress((idx + 1) / len(models_to_train))
                    
                    st.session_state.models_trained = True
                    status_text.text("✅ Selected models trained successfully!")
                    st.success("🎉 Model training completed!")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error training models: {str(e)}")
                    st.exception(e)
    
    if st.session_state.models_trained:
        st.markdown("---")
        st.success("✅ All models are trained and ready for comparison and predictions!")
        st.info("💡 Navigate to 'Model Comparison' to see detailed results, or 'Make Predictions' to use the models.")

def show_model_comparison():
    """Model comparison page"""
    st.header("📈 Model Comparison")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first from the 'Train Models' page")
        return
    
    trainer = st.session_state.trainer
    
    if not trainer.results:
        st.warning("⚠️ No models have been trained yet")
        return
    
    # Metrics comparison table
    st.subheader("📊 Performance Metrics")
    
    comparison_data = {
        'Model': [r['model_name'] for r in trainer.results.values()],
        'Accuracy': [f"{r['accuracy']:.4f}" for r in trainer.results.values()],
        'Precision': [f"{r['precision']:.4f}" for r in trainer.results.values()],
        'Recall': [f"{r['recall']:.4f}" for r in trainer.results.values()],
        'F1-Score': [f"{r['f1_score']:.4f}" for r in trainer.results.values()],
        'ROC-AUC': [f"{r['roc_auc']:.4f}" for r in trainer.results.values()],
        'CV Score': [f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}" for r in trainer.results.values()]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Visualizations
    tab1, tab2, tab3 = st.tabs(["📊 Metrics Comparison", "📈 ROC Curves", "🔢 Confusion Matrices"])
    
    with tab1:
        st.subheader("Metrics Bar Chart")
        
        models = [r['model_name'] for r in trainer.results.values()]
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        selected_metrics = st.multiselect(
            "Select Metrics to Display",
            metric_labels,
            default=metric_labels
        )
        
        if selected_metrics:
            fig, ax = plt.subplots(figsize=(12, 6))
            x = np.arange(len(models))
            width = 0.8 / len(selected_metrics)
            
            for idx, metric_label in enumerate(selected_metrics):
                metric_idx = metric_labels.index(metric_label)
                metric = metrics[metric_idx]
                values = [trainer.results[model][metric] for model in models]
                offset = (idx - len(selected_metrics)/2 + 0.5) * width
                ax.bar(x + offset, values, width, label=metric_label, alpha=0.8)
            
            ax.set_xlabel('Models', fontsize=12)
            ax.set_ylabel('Score', fontsize=12)
            ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            ax.set_ylim([0, 1.1])
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
    
    with tab2:
        st.subheader("ROC Curves")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        from sklearn.metrics import roc_curve
        
        for model_name, results in trainer.results.items():
            fpr, tpr, _ = roc_curve(trainer.y_test, results['y_pred_proba'])
            ax.plot(fpr, tpr, label=f"{model_name} (AUC = {results['roc_auc']:.3f})", linewidth=2)
        
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    with tab3:
        st.subheader("Confusion Matrices")
        
        from sklearn.metrics import confusion_matrix
        
        n_models = len(trainer.results)
        cols = 2
        rows = (n_models + 1) // 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(12, 5*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        for idx, (model_name, results) in enumerate(trainer.results.items()):
            cm = confusion_matrix(trainer.y_test, results['y_pred'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       cbar_kws={'label': 'Count'})
            axes[idx].set_title(f'{model_name}', fontweight='bold')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        # Hide extra subplots
        for idx in range(n_models, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    # Download comparison
    st.markdown("---")
    csv = comparison_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Comparison CSV",
        data=csv,
        file_name="model_comparison.csv",
        mime="text/csv"
    )

def show_predictions():
    """Predictions page"""
    st.header("🔮 Make Predictions")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first from the 'Train Models' page")
        return
    
    trainer = st.session_state.trainer
    X = st.session_state.X

    # --- Image gallery (customer-facing) ---
    import base64
    from pathlib import Path

    def _img_to_data_uri(path: Path) -> str:
        b = path.read_bytes()
        ext = path.suffix.lower().lstrip(".")
        mime = "png" if ext == "png" else "jpeg" if ext in ("jpg", "jpeg") else ext
        return f"data:image/{mime};base64," + base64.b64encode(b).decode("ascii")

    st.markdown(
        """
        <style>
        .img-card {
            border-radius: 18px;
            border: 1px solid rgba(0,0,0,0.08);
            padding: 12px;
            background: rgba(255,255,255,0.65);
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        }
        .img-title {
            font-weight: 700;
            margin: 4px 0 10px 0;
            text-align: center;
        }
        .img-rounded {
            width: 100%;
            border-radius: 18px;
            object-fit: cover;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    assets_dir = Path(__file__).parent / "assets" / "prediction_images"
    image_cards = [
        ("Gene transfer / Conjugation", assets_dir / "gene_transfer_conjugation.png"),
        ("Antibiotic resistance mechanisms", assets_dir / "resistance_mechanisms.png"),
        ("Aminoglycoside-modifying enzymes", assets_dir / "aminoglycoside_modifying_enzymes.png"),
        ("Adaptive laboratory evolution", assets_dir / "adaptive_laboratory_evolution.png"),
    ]

    st.subheader("Reference Images")
    cols_img = st.columns(4)
    for (title, path), col in zip(image_cards, cols_img):
        with col:
            if path.exists():
                uri = _img_to_data_uri(path)
                st.markdown(
                    f"""
                    <div class="img-card">
                      <div class="img-title">{title}</div>
                      <img class="img-rounded" src="{uri}" />
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="img-card">
                      <div class="img-title">{title}</div>
                      <div style="text-align:center; opacity:0.75; font-size:0.9rem;">
                        Missing file:<br/><code>{path.name}</code><br/>
                        Put it in:<br/><code>assets/prediction_images/</code>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    
    st.subheader("Input Features")
    st.write("Enter values for the following features to make a prediction:")
    
    # Create input form
    feature_values = {}
    
    # Get feature columns
    feature_cols = X.columns.tolist()
    
    # Create columns for input
    num_cols = 3
    cols = st.columns(num_cols)
    
    for idx, feature in enumerate(feature_cols):
        col_idx = idx % num_cols
        with cols[col_idx]:
            # Median is a safer "typical" default than mean (less sensitive to skew/outliers)
            mean_val = float(X[feature].median())
            std_val = float(X[feature].std())
            min_val = float(X[feature].min())
            max_val = float(X[feature].max())
            
            feature_values[feature] = st.number_input(
                feature,
                min_value=min_val,
                max_value=max_val,
                value=mean_val,
                step=std_val/10 if std_val > 0 else 0.1,
                help=f"Range: [{min_val:.2f}, {max_val:.2f}]"
            )

    st.markdown("---")
    with st.expander("🧪 Quick sanity-check (use a real row from dataset)", expanded=False):
        sample_idx = st.number_input("Row index", min_value=0, max_value=int(len(X) - 1), value=0)
        if st.button("Use this row as input"):
            row = X.iloc[int(sample_idx)].to_dict()
            st.session_state._prefill_row = row
            st.rerun()

    # If user chose a real row, prefill values (best-effort)
    if "_prefill_row" in st.session_state:
        prefill = st.session_state._prefill_row
        for k, v in prefill.items():
            feature_values[k] = float(v) if v is not None else feature_values.get(k)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_model = st.selectbox(
            "Select Model for Prediction",
            list(trainer.models.keys())
        )
    
    with col2:
        show_probability = st.checkbox("Show Prediction Probability", value=True)
    
    if st.button("🔮 Make Prediction", type="primary"):
        try:
            # Prepare input
            input_data = pd.DataFrame([feature_values])
            
            # Get model
            model = trainer.models[selected_model]
            
            # Make prediction
            if selected_model == 'SVM':
                input_scaled = trainer.scaler.transform(input_data)
                prediction = model.predict(input_scaled)[0]
                if show_probability:
                    proba = model.predict_proba(input_scaled)[0]
            else:
                prediction = model.predict(input_data)[0]
                if show_probability:
                    proba = model.predict_proba(input_data)[0]
            
            # Display results
            st.markdown("---")
            st.subheader("Prediction Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.error(f"🦠 **Predicted: RESISTANT**")
                else:
                    st.success(f"✅ **Predicted: SUSCEPTIBLE**")
            
            with col2:
                if show_probability:
                    prob_resistant = proba[1] if len(proba) > 1 else 0
                    prob_susceptible = proba[0]
                    st.metric("Probability (Resistant)", f"{prob_resistant:.4f}")
                    st.metric("Probability (Susceptible)", f"{prob_susceptible:.4f}")
                    
                    # Probability bar chart
                    fig, ax = plt.subplots(figsize=(8, 4))
                    categories = ['Susceptible', 'Resistant']
                    probs = [prob_susceptible, prob_resistant]
                    colors = ['green' if p > 0.5 else 'red' for p in probs]
                    bars = ax.bar(categories, probs, color=colors, alpha=0.7, edgecolor='black')
                    ax.set_ylabel('Probability', fontsize=12)
                    ax.set_title('Prediction Probabilities', fontsize=14, fontweight='bold')
                    ax.set_ylim([0, 1])
                    ax.grid(axis='y', alpha=0.3)
                    
                    # Add value labels
                    for bar, prob in zip(bars, probs):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                               f'{prob:.3f}', ha='center', va='bottom', fontweight='bold')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
        
        except Exception as e:
            st.error(f"❌ Error making prediction: {str(e)}")
            st.exception(e)
    
    # Batch prediction option
    st.markdown("---")
    st.subheader("📁 Batch Prediction")
    
    uploaded_file = st.file_uploader(
        "Upload CSV file with features",
        type=['csv'],
        help="CSV file should contain the same feature columns as the training data"
    )
    
    if uploaded_file is not None:
        try:
            batch_data = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(batch_data.head(), use_container_width=True)
            
            if st.button("🔮 Predict on Batch Data", type="primary"):
                batch_model = trainer.models[selected_model]
                
                # Make predictions
                if selected_model == 'SVM':
                    batch_scaled = trainer.scaler.transform(batch_data)
                    predictions = batch_model.predict(batch_scaled)
                    if show_probability:
                        probabilities = batch_model.predict_proba(batch_scaled)
                else:
                    predictions = batch_model.predict(batch_data)
                    if show_probability:
                        probabilities = batch_model.predict_proba(batch_data)
                
                # Create results dataframe
                results_df = batch_data.copy()
                results_df['Prediction'] = ['Resistant' if p == 1 else 'Susceptible' for p in predictions]
                
                if show_probability:
                    results_df['Prob_Susceptible'] = probabilities[:, 0]
                    results_df['Prob_Resistant'] = probabilities[:, 1]
                
                st.success(f"✅ Predictions completed for {len(batch_data)} samples")
                st.dataframe(results_df, use_container_width=True)
                
                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f"❌ Error processing batch data: {str(e)}")
            st.exception(e)

if __name__ == "__main__":
    main()

