"""
Utility functions for the XAI Cybersecurity Threat Detection project.
Provides common helpers for logging, file I/O, and visualization formatting.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime

# ─────────────────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
DASHBOARD_DIR = os.path.join(PROJECT_ROOT, "dashboard")

# NSL-KDD Feature Names (41 features)
NSL_KDD_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty_level'
]

# Attack category mapping for NSL-KDD
ATTACK_CATEGORY_MAP = {
    # Normal
    'normal': 'Normal',
    # DoS attacks
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS',
    'processtable': 'DoS', 'udpstorm': 'DoS',
    # Probe attacks
    'satan': 'Probe', 'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe',
    'mscan': 'Probe', 'saint': 'Probe',
    # R2L attacks
    'guess_passwd': 'R2L', 'ftp_write': 'R2L', 'imap': 'R2L', 'phf': 'R2L',
    'multihop': 'R2L', 'warezmaster': 'R2L', 'warezclient': 'R2L', 'spy': 'R2L',
    'xlock': 'R2L', 'xsnoop': 'R2L', 'snmpguess': 'R2L', 'snmpgetattack': 'R2L',
    'httptunnel': 'R2L', 'sendmail': 'R2L', 'named': 'R2L', 'worm': 'R2L',
    # U2R attacks
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'rootkit': 'U2R', 'perl': 'U2R',
    'sqlattack': 'U2R', 'xterm': 'U2R', 'ps': 'U2R',
}

# Color palette for consistent visualizations
COLORS = {
    'Normal': '#2ecc71',
    'DoS': '#e74c3c',
    'Probe': '#f39c12',
    'R2L': '#9b59b6',
    'U2R': '#e67e22',
    'Attack': '#e74c3c',
    'primary': '#3498db',
    'secondary': '#2c3e50',
    'background': '#1a1a2e',
    'surface': '#16213e',
    'accent': '#0f3460',
    'text': '#e0e0e0',
}


# ─────────────────────────────────────────────────────────
# Logging Configuration
# ─────────────────────────────────────────────────────────
def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
            datefmt='%H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ─────────────────────────────────────────────────────────
# Directory Management
# ─────────────────────────────────────────────────────────
def ensure_directories():
    """Create all required project directories."""
    dirs = [
        RAW_DATA_DIR, MODELS_DIR, FIGURES_DIR, METRICS_DIR,
        os.path.join(PROJECT_ROOT, "screenshots"),
        os.path.join(DASHBOARD_DIR, "pages"),
        os.path.join(DASHBOARD_DIR, "assets"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────
# Metrics I/O
# ─────────────────────────────────────────────────────────
def save_metrics(metrics: dict, filename: str):
    """Save metrics dictionary to JSON."""
    ensure_directories()
    filepath = os.path.join(METRICS_DIR, filename)
    
    # Convert numpy types to native Python types
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    cleaned = json.loads(json.dumps(metrics, default=convert))
    with open(filepath, 'w') as f:
        json.dump(cleaned, f, indent=2)
    return filepath


def load_metrics(filename: str) -> dict:
    """Load metrics from JSON."""
    filepath = os.path.join(METRICS_DIR, filename)
    with open(filepath, 'r') as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────
# Visualization Helpers
# ─────────────────────────────────────────────────────────
def set_plot_style():
    """Apply consistent dark theme to matplotlib plots."""
    import matplotlib.pyplot as plt
    plt.style.use('dark_background')
    plt.rcParams.update({
        'figure.facecolor': COLORS['background'],
        'axes.facecolor': COLORS['surface'],
        'axes.edgecolor': '#333333',
        'axes.labelcolor': COLORS['text'],
        'text.color': COLORS['text'],
        'xtick.color': COLORS['text'],
        'ytick.color': COLORS['text'],
        'grid.color': '#333333',
        'grid.alpha': 0.3,
        'font.size': 11,
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
        'savefig.facecolor': COLORS['background'],
    })


def save_figure(fig, name: str, close: bool = True):
    """Save a matplotlib figure to the figures directory."""
    import matplotlib.pyplot as plt
    ensure_directories()
    filepath = os.path.join(FIGURES_DIR, f"{name}.png")
    fig.savefig(filepath, bbox_inches='tight', facecolor=fig.get_facecolor())
    if close:
        plt.close(fig)
    return filepath


def format_number(n: float) -> str:
    """Format numbers for display."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    else:
        return f"{n:.2f}" if isinstance(n, float) else str(n)


# Initialize directories on import
ensure_directories()
