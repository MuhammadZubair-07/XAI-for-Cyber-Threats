"""
NSL-KDD Dataset Downloader
Downloads the NSL-KDD dataset from the University of New Brunswick (UNB) repository.
Falls back to a synthetic sample if download fails.
"""

import os
import sys
import requests
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import RAW_DATA_DIR, setup_logger, ensure_directories

logger = setup_logger("DataDownloader")

# NSL-KDD download URLs
DATASET_URLS = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt",
    "KDDTrain+_20Percent.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B_20Percent.txt",
    "KDDTest-21.txt": "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest-21.txt",
}


def download_file(url: str, filepath: str) -> bool:
    """Download a file with progress bar."""
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f:
            with tqdm(total=total_size, unit='iB', unit_scale=True, desc=os.path.basename(filepath)) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    size = f.write(chunk)
                    pbar.update(size)
        
        logger.info(f"Downloaded: {filepath} ({os.path.getsize(filepath):,} bytes)")
        return True
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False


def generate_synthetic_sample():
    """Generate a small synthetic NSL-KDD-like dataset for testing if download fails."""
    import numpy as np
    import pandas as pd
    from src.utils import NSL_KDD_COLUMNS
    
    logger.warning("Generating synthetic sample data (download failed)")
    np.random.seed(42)
    n_samples = 5000
    
    records = []
    protocols = ['tcp', 'udp', 'icmp']
    services = ['http', 'smtp', 'ftp', 'ssh', 'dns', 'telnet', 'private', 'other']
    flags = ['SF', 'S0', 'REJ', 'RSTR', 'SH', 'RSTO', 'S1', 'S2', 'S3', 'OTH', 'RSTOS0']
    labels = ['normal', 'neptune', 'smurf', 'back', 'satan', 'ipsweep', 'portsweep',
              'nmap', 'warezclient', 'guess_passwd', 'buffer_overflow', 'rootkit']
    
    for i in range(n_samples):
        label = np.random.choice(labels, p=[0.47, 0.15, 0.10, 0.05, 0.05, 0.04,
                                              0.04, 0.03, 0.03, 0.02, 0.01, 0.01])
        is_attack = label != 'normal'
        
        record = {
            'duration': np.random.exponential(100) if not is_attack else np.random.exponential(5),
            'protocol_type': np.random.choice(protocols),
            'service': np.random.choice(services),
            'flag': np.random.choice(flags),
            'src_bytes': int(np.random.exponential(3000)),
            'dst_bytes': int(np.random.exponential(2000)),
            'land': int(np.random.random() < 0.01),
            'wrong_fragment': int(np.random.random() < 0.05) if is_attack else 0,
            'urgent': int(np.random.random() < 0.01),
            'hot': int(np.random.poisson(0.5)),
            'num_failed_logins': int(np.random.poisson(0.1)) if not is_attack else int(np.random.poisson(2)),
            'logged_in': int(np.random.random() < 0.7),
            'num_compromised': int(np.random.poisson(0.1)),
            'root_shell': int(np.random.random() < 0.02),
            'su_attempted': int(np.random.random() < 0.01),
            'num_root': int(np.random.poisson(0.1)),
            'num_file_creations': int(np.random.poisson(0.1)),
            'num_shells': int(np.random.poisson(0.05)),
            'num_access_files': int(np.random.poisson(0.1)),
            'num_outbound_cmds': 0,
            'is_host_login': int(np.random.random() < 0.01),
            'is_guest_login': int(np.random.random() < 0.05),
            'count': int(np.random.exponential(50)),
            'srv_count': int(np.random.exponential(30)),
            'serror_rate': np.random.beta(1, 10) if not is_attack else np.random.beta(5, 2),
            'srv_serror_rate': np.random.beta(1, 10) if not is_attack else np.random.beta(5, 2),
            'rerror_rate': np.random.beta(1, 15),
            'srv_rerror_rate': np.random.beta(1, 15),
            'same_srv_rate': np.random.beta(8, 2),
            'diff_srv_rate': np.random.beta(1, 8),
            'srv_diff_host_rate': np.random.beta(1, 8),
            'dst_host_count': int(np.random.uniform(0, 255)),
            'dst_host_srv_count': int(np.random.uniform(0, 255)),
            'dst_host_same_srv_rate': np.random.beta(5, 2),
            'dst_host_diff_srv_rate': np.random.beta(1, 8),
            'dst_host_same_src_port_rate': np.random.beta(2, 5),
            'dst_host_srv_diff_host_rate': np.random.beta(1, 10),
            'dst_host_serror_rate': np.random.beta(1, 10) if not is_attack else np.random.beta(3, 2),
            'dst_host_srv_serror_rate': np.random.beta(1, 10) if not is_attack else np.random.beta(3, 2),
            'dst_host_rerror_rate': np.random.beta(1, 15),
            'dst_host_srv_rerror_rate': np.random.beta(1, 15),
            'label': label,
            'difficulty_level': np.random.randint(1, 22),
        }
        records.append(record)
    
    df = pd.DataFrame(records)
    cols = [c for c in NSL_KDD_COLUMNS if c in df.columns]
    df = df[cols]
    
    # Save as train and test
    train_size = int(n_samples * 0.8)
    train_path = os.path.join(RAW_DATA_DIR, "KDDTrain+.txt")
    test_path = os.path.join(RAW_DATA_DIR, "KDDTest+.txt")
    
    df.iloc[:train_size].to_csv(train_path, index=False, header=False)
    df.iloc[train_size:].to_csv(test_path, index=False, header=False)
    
    logger.info(f"Synthetic train data saved: {train_size} samples")
    logger.info(f"Synthetic test data saved: {n_samples - train_size} samples")
    return True


def download_dataset():
    """Download the NSL-KDD dataset."""
    ensure_directories()
    
    logger.info("=" * 60)
    logger.info("NSL-KDD Dataset Downloader")
    logger.info("=" * 60)
    
    # Check if data already exists
    required_files = ["KDDTrain+.txt", "KDDTest+.txt"]
    existing = all(os.path.exists(os.path.join(RAW_DATA_DIR, f)) for f in required_files)
    
    if existing:
        logger.info("Dataset already downloaded. Skipping.")
        for f in required_files:
            path = os.path.join(RAW_DATA_DIR, f)
            logger.info(f"  {f}: {os.path.getsize(path):,} bytes")
        return True
    
    # Try downloading
    logger.info("Downloading NSL-KDD dataset from GitHub...")
    success_count = 0
    for filename, url in DATASET_URLS.items():
        filepath = os.path.join(RAW_DATA_DIR, filename)
        if download_file(url, filepath):
            success_count += 1
    
    # Check if critical files were downloaded
    if all(os.path.exists(os.path.join(RAW_DATA_DIR, f)) for f in required_files):
        logger.info(f"\nSuccessfully downloaded {success_count}/{len(DATASET_URLS)} files.")
        return True
    else:
        logger.warning("Download failed. Falling back to synthetic data generation.")
        return generate_synthetic_sample()


if __name__ == "__main__":
    download_dataset()
