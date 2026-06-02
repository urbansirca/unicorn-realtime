



# Standard EEG bands (Hz)
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

ELECTRODES = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]


# Channel indices in Unicorn hardware order: Fz=0 C3=1 Cz=2 C4=3 Pz=4 PO7=5 Oz=6 PO8=7
FRONTAL = [0]  # Fz
PARIETAL = [4]  # Pz
OCCIPITAL = [5, 6, 7]  # PO7, Oz, PO8

