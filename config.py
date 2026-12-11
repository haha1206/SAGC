"""
Dataset-specific configuration for SAGC.

Add or edit dataset entries in DATASET_CONFIG.
Only parameters that differ from DEFAULT_CONFIG need to be specified.
"""

# ============================================================
# 1. Common default parameters
# ============================================================

DEFAULT_CONFIG = {
    # Anchor graph
    "anchor_ratio": 5,          # m = anchor_ratio * c
    "anchor_neighbors": 5,      # number of nearest anchors
    "epsilon": 1e-3,
    "normalization": False,
}


# ============================================================
# 2. Dataset-specific parameters
# ============================================================

DATASET_CONFIG = {
    "MPEG7": {
        "data_path": "data/Mpeg7_uni.mat",
        "epsilon": 1e-4,
    },

    "JAFFE": {
        "data_path": "data/JAFFE.mat",
        "anchor_neighbors": 4,
        "normalization": True,
    },
    "Isolet": {
            "data_path": "data/Isolet.mat",
            "epsilon": 1e-4,
        },
    "Palm": {
            "data_path": "data/PalmData25_uni.mat",
            "epsilon": 1e-4,
            },
    "DIGIT": {
            "data_path": "data/dig1-10_uni.mat",
            },
    "MSRA25": {
            "data_path": "data/MSRA25_uni.mat",
            },
    "USPS": {
            "data_path": "data/USPSdata_20_uni.mat",
            "normalization": True,
            },
    "caltech101": {
            "data_path": "data/caltech101_silhouettes_16_uni.mat",
            },

}


# ============================================================
# 3. Configuration loader
# ============================================================

def get_config(dataset, overrides=None):
    """
    Return the merged configuration for the selected dataset.

    Priority:
        DEFAULT_CONFIG
        < DATASET_CONFIG[dataset]
        < command-line overrides
    """
    if dataset not in DATASET_CONFIG:
        available = ", ".join(DATASET_CONFIG.keys())
        raise ValueError(
            f"Unknown dataset '{dataset}'. "
            f"Available datasets: {available}"
        )

    config = DEFAULT_CONFIG.copy()
    config.update(DATASET_CONFIG[dataset])

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                config[key] = value

    required = ["data_path"]
    for key in required:
        if key not in config:
            raise ValueError(
                f"Missing required configuration '{key}' for {dataset}."
            )

    return config
