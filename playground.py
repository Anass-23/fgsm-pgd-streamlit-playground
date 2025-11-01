import io
from PIL import Image
import streamlit as st

from model_utils import load_model, load_imagenet_labels, pil_to_tensor, tensor_to_pil, IMAGENET_MEAN, IMAGENET_STD
from attacks import fgsm_attack, pgd_attack, compute_saliency_map
from utils import load_sample_image, diff_image
from visualize import show_pixel_histograms

def show_playground():
    st.title("🎮 Adversarial Playground — FGSM + PGD")
    st.markdown("Upload an image, try FGSM or PGD attacks, and inspect saliency maps and pixel-level effects!")

    DEVICE = "cuda" if st.session_state.get("device_cuda_available", False) else "cpu"

    col_controls, col_show = st.columns([1, 2])

    with col_controls:
        st.subheader("⚙️ Attack Configuration")
        
        model_choice = st.selectbox("Choose model", options=["resnet18", "mobilenet_v2", "alexnet"], index=0)
        model = load_model(model_choice)
        labels = load_imagenet_labels()

        uploaded_file = st.file_uploader("Upload an image (jpg/png). If none uploaded, a sample will be used.", type=["jpg", "jpeg", "png"])

        st.markdown("---")
        attack_type = st.radio("Attack Type", ["FGSM (single-step)", "PGD (iterative)"])
        
        epsilon = st.slider("Epsilon (perturbation strength)", 0.0, 0.5, 0.06, 0.01, 
                           help="Controls the magnitude of the adversarial perturbation. Higher values = stronger attacks but more visible perturbations.")
        
        if attack_type.startswith("PGD"):
            pgd_steps = st.slider("PGD steps", 1, 40, 10, 
                                 help="Number of iterative steps for PGD. More steps = stronger attack but higher computational cost.")
        else:
            pgd_steps = 1
            
        st.markdown("---")
        st.subheader("🔍 Visualization Options")
        show_diff_scale = st.slider("Difference visualization scale", 1.0, 40.0, 10.0,
                                   help="Amplifies the perturbation visualization for better visibility.")
        show_topk = st.slider("Top-k predictions to show", 1, 10, 5)
        show_saliency = st.checkbox("Show saliency map (gradient-based)", 
                                   help="Displays which parts of the image the model focuses on.")
        show_hist = st.checkbox("Show pixel-level comparison (histograms)",
                               help="Shows statistical differences in pixel distributions.")

    # Load image
    if uploaded_file is None:
        st.info("No image uploaded — using a sample image.")
        img = load_sample_image()
    else:
        img = Image.open(uploaded_file).convert("RGB")

    # Preprocess
    x_orig = pil_to_tensor(img)

    # Original predictions
    with st.spinner("Computing model predictions..."):
        import torch
        with torch.no_grad():
            logits_orig = model(x_orig)

    from model_utils import topk_predictions
    preds_orig = topk_predictions(logits_orig, labels, k=show_topk)

    # Run attack
    with st.spinner(f"Running {attack_type.split()[0]} attack..."):
        if attack_type.startswith("FGSM"):
            x_adv = fgsm_attack(model, x_orig, epsilon)
        else:
            x_adv = pgd_attack(model, x_orig, epsilon, steps=pgd_steps)

    # Adversarial predictions
    import torch
    with torch.no_grad():
        logits_adv = model(x_adv)
    preds_adv = topk_predictions(logits_adv, labels, k=show_topk)

    # Visualizations
    img_orig_disp = tensor_to_pil(x_orig)
    img_adv_disp = tensor_to_pil(x_adv)
    img_diff_disp = diff_image(img_orig_disp, img_adv_disp, scale=show_diff_scale)

    with col_show:
        st.subheader("📊 Results")
        
        # Attack success indicator
        orig_pred_class = preds_orig[0][2] if preds_orig else None
        adv_pred_class = preds_adv[0][2] if preds_adv else None
        
        if orig_pred_class != adv_pred_class:
            st.success("🎯 **Attack Successful!** The model's prediction changed.")
        else:
            st.warning("🛡️ **Attack Failed.** The model's prediction remained the same.")
        
        # Confidence change
        if preds_orig and preds_adv:
            orig_conf = preds_orig[0][1]
            adv_conf = preds_adv[0][1]
            conf_change = orig_conf - adv_conf
            
            if conf_change > 0:
                st.metric("Confidence Change", f"-{conf_change:.3f}", delta=f"-{conf_change:.3f}")
            else:
                st.metric("Confidence Change", f"+{abs(conf_change):.3f}", delta=f"+{abs(conf_change):.3f}")
        
        st.markdown("---")
        
        # Image comparison
        col_o, col_a, col_d = st.columns(3)
        with col_o:
            st.markdown("**Original**")
            st.image(img_orig_disp, use_container_width=True)
            st.markdown("**Top predictions:**")
            for i, (lab, prob, idx) in enumerate(preds_orig):
                st.write(f"**{lab}** — **{prob:.3f}**")

        with col_a:
            st.markdown("**Adversarial**")
            st.image(img_adv_disp, use_container_width=True)
            st.markdown("**Top predictions:**")
            for i, (lab, prob, idx) in enumerate(preds_adv):
                # Highlight if this is a new top prediction
                if i == 0 and idx != orig_pred_class:
                    st.write(f"🚨 **{lab}** — **{prob:.3f}** (NEW!)")
                else:
                    st.write(f"**{lab}** — **{prob:.3f}**")
                    
        with col_d:
            st.markdown("**🔍 Perturbation**")
            st.image(img_diff_disp, use_container_width=True)
            st.caption("Difference image = perturbation x scale + mid-gray")

    # Additional visualizations
    if show_saliency:
        st.subheader("🧠 Saliency Map Analysis")
        with st.spinner("Computing saliency map..."):
            sal = compute_saliency_map(model, x_orig)
        
        col_sal1, col_sal2 = st.columns(2)
        with col_sal1:
            st.markdown("**Original Image**")
            st.image(img_orig_disp, use_container_width=True)
        with col_sal2:
            st.markdown("**Saliency Map**")
            st.image(sal, use_container_width=True)
        
        st.info("💡 **Saliency Map**: Brighter regions indicate areas where the model is more sensitive to changes. This shows which parts of the image are most important for the model's decision.")

    if show_hist:
        st.subheader("📈 Pixel-Level Analysis")
        st.markdown("Compare the statistical distribution of pixel values between original and adversarial images:")
        show_pixel_histograms(img_orig_disp, img_adv_disp)

    # Attack parameters summary
    with st.expander("📋 Attack Summary"):
        st.markdown(f"""
        **Attack Configuration:**
        - **Method**: {attack_type}
        - **Model**: {model_choice}
        - **Epsilon**: {epsilon}
        - **PGD Steps**: {pgd_steps if attack_type.startswith("PGD") else "N/A (FGSM)"}
        - **Device**: {DEVICE}
        
        **Results:**
        - **Original Prediction**: {preds_orig[0][0] if preds_orig else "N/A"} ({preds_orig[0][1]:.3f} confidence)
        - **Adversarial Prediction**: {preds_adv[0][0] if preds_adv else "N/A"} ({preds_adv[0][1]:.3f} confidence)
        - **Attack Success**: {"✅ Yes" if orig_pred_class != adv_pred_class else "❌ No"}
        """)

    st.markdown("---")
    st.markdown("""
    ### 💡 Tips for Experimentation:
    - **Start small**: Begin with epsilon = 0.01-0.05 to see subtle effects
    - **Compare methods**: Try both FGSM and PGD on the same image
    - **Model differences**: Different models may show varying robustness
    - **Visualize perturbations**: Use the difference image to see what the attack is doing
    - **Check saliency**: Understanding model attention can explain attack success
    """)