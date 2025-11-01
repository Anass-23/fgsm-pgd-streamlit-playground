import matplotlib.pyplot as plt
import streamlit as st
import numpy as np


def show_pixel_histograms(img_orig, img_adv):
    o_arr = np.asarray(img_orig).astype(float).ravel()
    a_arr = np.asarray(img_adv).astype(float).ravel()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(o_arr, bins=50, alpha=0.6, label="original", density=True)
    ax.hist(a_arr, bins=50, alpha=0.6, label="adversarial", density=True)
    ax.legend()
    ax.set_title("Pixel value distributions (0-255)")
    st.pyplot(fig)