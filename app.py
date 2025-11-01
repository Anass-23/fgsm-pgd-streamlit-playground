import streamlit as st
from tmp.home import show_home
from playground import show_playground

# Page config
st.set_page_config(
    page_title="Adversarial Playground", 
    layout="wide",
    page_icon="🔬",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("Navigation")
st.sidebar.markdown("---")

# Sidebar
page = st.sidebar.selectbox(
    "Choose a page:",
    ["🏠 Home", "🎮 Playground"],
    index=0
)

st.sidebar.markdown("---")

st.sidebar.subheader("About")
st.sidebar.markdown("""
This application demonstrates adversarial attacks on neural networks using **FGSM** and **PGD** methods.

**Features:**
- 📚 Learn the theory behind attacks
- 🧪 Experiment with real attacks
- 📊 Visualize perturbations
- 🔍 Analyze model behavior
""")

st.sidebar.markdown("---")

st.sidebar.markdown("""
Built with ❤️ by:
- **Anass**
- **Eric** 
- **Pol**

*2025 - Adversarial ML Project*
""")

if page == "🏠 Home":
    show_home()
elif page == "🎮 Playground":
    show_playground()