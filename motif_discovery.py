import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from config import SEQ_LENGTH
from model import build_model, train_model
from data_utils import generate_realistic_synthetic, one_hot_encode, fetch_jaspar_motif, jaspar_pwm_ATCG
from analysis import visualize_filters, conv_filters_to_pwms, show_pwm_logo, slide_and_score

if __name__ == "__main__":
    sequences, y = generate_realistic_synthetic(num_samples=2000, motif_prevalence=0.4)
    X = one_hot_encode(sequences, SEQ_LENGTH)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = build_model(SEQ_LENGTH)
    hist = train_model(model, Xtr, ytr, Xte, yte)

    visualize_filters(model)

    pwms = conv_filters_to_pwms(model)
    if pwms:
        show_pwm_logo(pwms[0], "Filter 1 (logo)")
        jas_pwm = jaspar_pwm_ATCG(fetch_jaspar_motif())
        best = slide_and_score(pwms[0], jas_pwm)
        print(f"Best JASPAR similarity: {best[0]:.3f} at offset {best[1]} ({best[2]})")

    # Training curves
    plt.figure()
    plt.plot(hist.history['accuracy'], label='Train Acc')
    plt.plot(hist.history.get('val_accuracy', []), label='Val Acc')
    plt.legend(); plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.tight_layout(); plt.show()

    model.save('motif_detection_model.h5')
    print("Model saved as 'motif_detection_model.h5'")
