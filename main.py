
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from scipy.optimize import minimize

# --- Configuración de la Página de Streamlit ---
st.set_page_config(
    page_title="Gestión y Optimización de Columna de Destilación",
    page_icon="🧪",
    layout="wide"
)

# --- Carga de Recursos (Modelo y Datos) ---
@st.cache_resource
def load_assets():
    """Carga el modelo entrenado y los datos históricos de proceso."""
    try:
        model = joblib.load('modelo_adaboost_final.joblib')
        df = pd.read_csv('transformed_data.csv')
        return model, df
    except Exception as e:
        st.error(f"Error al cargar los archivos: {e}")
        return None, None

model, df = load_assets()

if model is not None and df is not None:
    X_ref = df.drop('mpy', axis=1)

    # --- Barra Lateral: Parámetros Operacionales de Entrada ---
    st.sidebar.header("⚙️ Parámetros Operacionales")
    st.sidebar.markdown("Ajusta las condiciones de la velocidad de corrosión:")

    # Rangos derivados del dataset histórico
    agua_min, agua_max = float(df['agua_BAPD'].min()), float(df['agua_BAPD'].max())
    p_min, p_max = float(df['presion_cabeza_psi'].min()), float(df['presion_cabeza_psi'].max())
    cl_min, cl_max = float(df['cloruros_ppm_diff'].min()), float(df['cloruros_ppm_diff'].max())
    crd_min, crd_max = float(df['crudo_BPPD_diff'].min()), float(df['crudo_BPPD_diff'].max())
    fe_min, fe_max = float(df['hierro_ppm'].min()), float(df['hierro_ppm'].max())



    agua_mean = float(df['agua_BAPD'].median())
    p_mean = float(df['presion_cabeza_psi'].mean())
    cl_mean = float(df['cloruros_ppm_diff'].mean())
    crd_mean = float(df['crudo_BPPD_diff'].mean())
    fe_mean = float(df['hierro_ppm'].mean())

    agua = st.sidebar.slider("Producción diaria de agua (agua_BAPD)", min_value=agua_min, max_value=agua_max, value=agua_mean, step=0.1)
    presion = st.sidebar.slider("Presión de cabeza (presion_cabeza_psi)", min_value=p_min, max_value=p_max, value=p_mean, step=1.0)
    cloruros = st.sidebar.slider("Acumulación de cloruros (cloruros_ppm_diff)", min_value=cl_min, max_value=cl_max, value=cl_mean, step=0.5)
    crudo= st.sidebar.slider("Producción diaria de crudo (crudo_BPPD_diff)", min_value=crd_min, max_value=crd_max, value=crd_mean, step=0.25)
    hierro= st.sidebar.slider("Hierro disuelto (hierro_ppm)", min_value=fe_min, max_value=fe_max, value=fe_mean, step=0.75)

    # DataFrame con las entradas actuales
    df_current = pd.DataFrame({
        'agua_BAPD': [agua],
        'presion_cabeza_psi': [presion],
        'cloruros_ppm_diff': [cloruros],
        'crudo_BPPD_diff': [crudo],
        'hierro_ppm': [hierro],
    })

    # Predicción actual
    current_pred = model.predict(df_current)[0]

    # --- Header Principal ---
    st.title("🧪 Sistema Inteligente de Corrosión: Predicción, Interpretabilidad y Prescripción")
    st.markdown("Esta plataforma web integra Machine Learning avanzado (AdaBoostRegressor), Interpretabilidad Explicable (SHAP) y Optimización de Setpoints.")

    # --- Pestañas de la Aplicación ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔮 Predicción en Tiempo Real",
        "🧠 Interpretabilidad SHAP",
        "🗺️ Sensibilidad Operacional",
        "🎯 Setpoint Operacional Óptimo"
    ])

    # === TAB 1: PREDICCIÓN ===
    with tab1:
        st.subheader("📈 Resultado de Predicción del Rendimiento")
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Barriles de agua Seleccionados", f"{agua:.0f} BAPD")
        col2.metric("Presión de cabeza seleccionada", f"{presion:.1f} psi")
        col3.metric("Acumulación de cloruros seleccionada", f"{cloruros:.2f} ppm")
        col4.metric("Producción diaria de crudo seleccionada", f"{crudo:.0f} BPPD")
        col5.metric("Hierro disuelto seleccionado", f"{hierro:.2f} ppm")

        st.markdown("---")
        st.success(f"### **Velocidad de Corrosión Predicha (mpy): `{current_pred:.2f}milipulgadas/año`**")
        st.info("La Velocidad de Corrosión predicho refleja el rapidez de degradación de las tuberías por la pérdida de espesor bajo el setpoint actual.")

    # === TAB 2: SHAP INTERPRETABILIDAD ===
    with tab2:
        st.subheader("🧠 Interpretabilidad Local con SHAP")
        st.markdown("Explicación detallada de cómo cada variable operacional está empujando la predicción actual hacia arriba o hacia abajo respecto al valor promedio de la planta.")

        explainer = shap.Explainer(model.predict, X_ref)
        shap_values_single = explainer(df_current)

        fig, ax = plt.subplots(figsize=(8, 3.5))
        shap.plots.waterfall(shap_values_single[0], show=False)
        st.pyplot(fig)

    # === TAB 3: SENSIBILIDAD OPERACIONAL ===
    with tab3:
        st.subheader("🗺️ Mapa de Sensibilidad Operacional (Agua vs presión)")
        st.markdown("Explora cómo cambia el mpy predicho al variar la Producción de barriles de agua y la Presión en la cabeza del pozo mantiendo la producción de crudo, acumulación de cloruros y concentración de hierro en sus valores actuales.")

        agua_range = np.linspace(agua_min, agua_max, 40)
        presion_range = np.linspace(p_min, p_max, 40)
        agua_grid, presion_grid = np.meshgrid(agua_range, presion_range)

        grid_df = pd.DataFrame({
            'cloruros_ppm_diff': cloruros,
            'crudo_BPPD_diff': crudo,
            'hierro_ppm': hierro,
            'agua_BAPD': agua_grid.ravel(),
            'presion_cabeza_psi': presion_grid.ravel()

        })
        grid_df = grid_df[X_ref.columns]

        mpy_grid = model.predict(grid_df).reshape(agua_grid.shape)

        fig, ax = plt.subplots(figsize=(8, 5))
        contour = ax.contourf(agua_grid, presion_grid, mpy_grid, levels=20, cmap='viridis')
        plt.colorbar(contour, ax=ax, label='Tasa de corrosión predicha (mpy)')
        ax.scatter([agua], [presion], color='red', s=120, marker='X', label='Punto Actual Seleccionado')
        ax.set_title('Superficie de Sensibilidad Operacional', fontweight='bold')
        ax.set_xlabel('Producción de agua (BAPD)')
        ax.set_ylabel('Presión en la cabeza del pozo (psi)')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        st.pyplot(fig)

    # === TAB 4: SETPOINT OPERACIONAL ÓPTIMO ===
    with tab4:
        st.subheader("🎯 Optimización Prescriptiva de Setpoint")
        st.markdown("Búsqueda matemática del punto óptimo de operación que **minimiza la velocidad de corrosión (mpy)** dentro de límites seguros de planta (percentiles 5% a 95%).")

        bounds = [
            (df['agua_BAPD'].quantile(0.05), df['agua_BAPD'].quantile(0.95)),
            (df['presion_cabeza_psi'].quantile(0.05), df['presion_cabeza_psi'].quantile(0.95)),
            (df['cloruros_ppm_diff'].quantile(0.05), df['cloruros_ppm_diff'].quantile(0.95)),
            (df['crudo_BPPD_diff'].quantile(0.05), df['crudo_BPPD_diff'].quantile(0.95)),
            (df['hierro_ppm'].quantile(0.05), df['hierro_ppm'].quantile(0.95))
        ]

        def obj_func(x):
            in_df = pd.DataFrame([x], columns= [ 'agua_BAPD', 'presion_cabeza_psi','cloruros_ppm_diff', 'crudo_BPPD_diff', 'hierro_ppm'  ])
            in_df=in_df[X_ref.columns]
            return model.predict(in_df)[0]

        x0 = [agua, presion, cloruros, crudo, hierro]
        res = minimize(obj_func, x0, method='L-BFGS-B', bounds=bounds)

        opt_agua, opt_p, opt_cl, opt_crd, opt_fe = res.x
        opt_mpy = res.fun

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### 📍 Operación Actual")
            st.write(f"- Producción de agua: `{agua:.0f}` BAPD")
            st.write(f"- Presión de cabeza: `{presion:.1f}` psi")
            st.write(f"- Cloruros: `{cloruros:.2f}` ppm")
            st.write(f"- Producción de crudo: `{crudo:.0f}` BPPD")
            st.write(f"- Hierro disuelto: `{hierro:.2f}` ppm")
            st.write(f"- **Velocidad de Corrosión Actual:** `{current_pred:.2f}` mpy")
           
        with col_b:
            st.markdown("#### 🎯 Setpoint Óptimo Prescripto")
            st.write(f"- Agua Óptima: `{opt_agua:.0f}` BAPD")
            st.write(f"- Presión Óptima: `{opt_p:.1f}` psi")
            st.write(f"- Cloruros Óptimos: `{opt_cl:.2f}` ppm")
            st.write(f"- Crudo Óptimo: `{opt_crd:.0f}` BPPD")
            st.write(f"- Hierro Óptimo: `{opt_fe:.2f}` ppm")
            st.write(f"- **Mínima Corrosión Posible:** `{opt_mpy:.2f}` mpy")

        reduction = current_pred -opt_mpy 
        st.success(f"💡 **Reducción Potencial de Corrosión:** `{reduction:.2f} mpy` de disminución alcanzable ajustando al Setpoint Óptimo.")
else:
    st.error("No se pudo iniciar la aplicación. Verifica la existencia de 'modelo_adaboost_final.joblib' y 'transformed_data.csv'.")
