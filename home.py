import streamlit as st

def show_home():
    st.title("🏠 Adversarial Attacks: FGSM and PGD")
    st.markdown("---")
    
    # Introduction
    st.header("Introduction")
    st.markdown("""
    Welcome to the **Adversarial Playground**! This application demonstrates two fundamental adversarial attack methods: 
    **Fast Gradient Sign Method (FGSM)** and **Projected Gradient Descent (PGD)**. These attacks exploit the 
    vulnerability of neural networks to carefully crafted perturbations that are imperceptible to humans but can 
    cause the model to misclassify images.
    """)
    
    # FGSM Section
    st.header("Fast Gradient Sign Method (FGSM)")
    
    st.subheader("Overview")
    st.markdown("""
    FGSM is a **single-step** adversarial attack that generates adversarial examples by taking one step in the 
    direction of the gradient with respect to the input image. It was introduced by Goodfellow et al. in 2014 
    and is one of the simplest yet effective adversarial attacks.
    """)
    
    st.subheader("Mathematical Formulation")
    st.markdown("""
    Given an input image $x$ and its true label $y$, FGSM computes the adversarial example $x_{adv}$ as:
    """)
    
    st.latex(r"""
    x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x J(\theta, x, y))
    """)
    
    st.markdown("""
    Where:
    - $x$ is the original input image
    - $\epsilon$ is the perturbation magnitude (attack strength)
    - $J(\theta, x, y)$ is the loss function (e.g., cross-entropy loss)
    - $\\nabla_x J(\theta, x, y)$ is the gradient of the loss with respect to the input
    - $\text{sign}(\cdot)$ extracts the sign of each gradient component
    """)
    
    st.subheader("Algorithm Steps")
    st.markdown("""
    1. **Forward Pass**: Compute the model's prediction on the original image
    2. **Compute Loss**: Calculate the loss using the true label
    3. **Backward Pass**: Compute gradients $\\nabla_x J(\theta, x, y)$
    4. **Sign Operation**: Extract the sign of each gradient component
    5. **Perturbation**: Add $\epsilon \cdot \text{sign}(\\nabla_x J)$ to the original image
    6. **Clipping**: Ensure the adversarial example stays within valid pixel ranges [0, 1]
    """)
    
    st.subheader("Characteristics")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Advantages:**
        - Very fast (single gradient computation)
        - Simple to implement
        - Good baseline attack
        - Minimal computational cost
        """)
    with col2:
        st.markdown("""
        **Limitations:**
        - Single-step may not find optimal perturbation
        - Less effective against robust models
        - Limited attack strength
        - May not transfer well across models
        """)
    
    st.markdown("---")
    
    # PGD Section
    st.header("Projected Gradient Descent (PGD)")
    
    st.subheader("Overview")
    st.markdown("""
    PGD is an **iterative** adversarial attack that can be viewed as a multi-step variant of FGSM. 
    It was formalized by Madry et al. in 2017 and is considered one of the strongest first-order adversarial attacks. 
    PGD finds adversarial examples by solving a constrained optimization problem.
    """)
    
    st.subheader("Mathematical Formulation")
    st.markdown("""
    PGD solves the following optimization problem:
    """)
    
    st.latex(r"""
    \max_{||\delta||_\infty \leq \epsilon} J(\theta, x + \delta, y)
    """)
    
    st.markdown("""
    The iterative update rule is:
    """)
    
    st.latex(r"""
    x_{t+1} = \Pi_{x + S}(x_t + \alpha \cdot \text{sign}(\nabla_{x_t} J(\theta, x_t, y)))
    """)
    
    st.markdown("""
    Where:
    - $x_t$ is the adversarial example at iteration $t$
    - $\\alpha$ is the step size (typically $\\alpha = \\epsilon / \\text{steps}$)
    - $S = \\{\\delta : ||\\delta||_\\infty \\leq \\epsilon\\}$ is the perturbation constraint set
    - $\\Pi_{x + S}(\cdot)$ is the projection operator onto the feasible set
    - The attack starts with $x_0 = x + \\text{random noise}$
    """)
    
    st.subheader("Algorithm Steps")
    st.markdown("""
    1. **Initialize**: Start with $x_0 = x + \\mathcal{U}(-\\epsilon, \\epsilon)$ (random initialization)
    2. **For each iteration** $t = 0, 1, ..., T-1$:
       - Compute gradients: $g_t = \\nabla_{x_t} J(\\theta, x_t, y)$
       - Update: $x_{t+1}^{temp} = x_t + \\alpha \cdot \\text{sign}(g_t)$
       - Project: $x_{t+1} = \\Pi_{x + S}(x_{t+1}^{temp})$
       - Clip: Ensure $x_{t+1} \\in [0, 1]^d$
    3. **Return**: $x_{adv} = x_T$
    """)
    
    st.subheader("Characteristics")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Advantages:**
        - More powerful than FGSM
        - Finds stronger adversarial examples
        - Better optimization of the attack objective
        - Often used as evaluation standard
        - Random restart helps escape local minima
        """)
    with col2:
        st.markdown("""
        **Limitations:**
        - Computationally more expensive
        - Requires multiple forward/backward passes
        - Hyperparameter tuning (steps, step size)
        - May overfit to specific model
        """)
    
    st.markdown("---")
    
    # Comparison Section
    st.header("FGSM vs PGD Comparison")
    
    comparison_data = {
        "Aspect": ["Attack Type", "Computational Cost", "Attack Strength", "Implementation", "Use Case"],
        "FGSM": ["Single-step", "Low (1 gradient)", "Moderate", "Simple", "Quick evaluation"],
        "PGD": ["Multi-step", "High (many gradients)", "Strong", "Complex", "Robust evaluation"]
    }
    
    st.table(comparison_data)
    
    st.markdown("---")

    # Applications of Adversarial Attacks
    st.header("Applications of Adversarial Attacks")
    st.markdown("""
    1. **Evasion Attacks on Security Models**

    Attackers use adversarial examples to bypass malware detectors or intrusion detection systems.
    For example, by slightly modifying malware binaries or network traffic features, we can fool 
    a classifier trained to detect malicious behavior.

    2. **Autonomous Systems**

    Given the small and efficient models applied in edge devices, it is possible to use adversarial stickers on 
    road signs can trick self-driving car vision models into misreading 'STOP' as 'SPEED LIMIT 60'.
   

    3. **Facial Recognition Spoofing**
                
    Slight perturbations or patterns can fool facial recognition used in access control or surveillance.

    4. **Phishing and Text-based Attacks**

    Manipulating text classifiers by adversarial word substitutions can bypass email filters or fake news detectors.

    5. **Adversarial Attacks in Model Stealing**

    Attackers use adversarial queries to probe and extract model behavior, aiding model inversion or membership inference attacks, used in revealing sensitive training data.
    """)

    st.markdown("---")


    # Defense Strategies
    st.header("Defense Strategies")
    st.markdown("""
    Understanding these attacks is crucial for developing robust models. Common defense strategies include:
    
    - **Adversarial Training**: Training models on adversarial examples
    - **Defensive Distillation**: Smooth model gradients, less sensitive to pertubations
    - **Input Preprocessing**: JPEG compression, bit-depth reduction
    - **Gradient Masking**: Making gradients uninformative (often ineffective)
    - **Certified Defenses**: Mathematical guarantees of robustness
    - **Ensemble Methods**: Using multiple models with different architectures
    """)
    
    st.markdown("---")
    
    # Next Steps
    st.header("Ready to Experiment?")
    st.markdown("""
    Now that you understand the theory behind FGSM and PGD attacks, head over to the **Playground** 
    to see these attacks in action! You can:
    
    - Upload your own images or use sample images
    - Try different attack parameters (epsilon, PGD steps)
    - Compare attack effectiveness across different models
    - Visualize the perturbations and their effects
    - Analyze saliency maps and pixel-level changes
    """)
    
    st.info("💡 **Tip**: Start with small epsilon values (0.01-0.1) and gradually increase to see the trade-off between attack success and perturbation visibility.")