"""
Synthetic Network Traffic Data Generator
==========================================
Generates a labeled dataset of network connection records for intrusion
detection, inspired by the well-known NSL-KDD / KDD Cup 99 feature schema.

Each record represents one network connection with:
  - Basic connection features (duration, protocol, service, bytes, flag)
  - Content features (failed logins, root access attempts, etc.)
  - Traffic features (connection counts/rates in a time window)

Attack categories simulated (multi-class + binary label):
  - normal
  - dos       (Denial of Service: high volume, short duration, many conns)
  - probe     (port/host scanning: many services, few bytes)
  - r2l       (Remote-to-Local: login/content-abuse patterns)
  - u2r       (User-to-Root: rare, root-shell / privilege escalation traces)

This is synthetic data with realistic statistical structure (distinct
distributions per class + injected noise/overlap) so that classifiers
must actually learn discriminative patterns rather than trivial rules.
"""
import numpy as np
import pandas as pd

RNG_SEED = 42

PROTOCOLS = ["tcp", "udp", "icmp"]
SERVICES = ["http", "ftp", "smtp", "ssh", "dns", "telnet", "private", "other"]
FLAGS = ["SF", "S0", "REJ", "RSTR", "SH"]

CLASS_LABELS = ["normal", "dos", "probe", "r2l", "u2r"]


def _sample_categorical(rng, choices, probs, n):
    return rng.choice(choices, size=n, p=probs)


def _generate_normal(rng, n):
    return pd.DataFrame({
        "duration": rng.exponential(50, n),
        "protocol_type": _sample_categorical(rng, PROTOCOLS, [0.7, 0.25, 0.05], n),
        "service": _sample_categorical(rng, SERVICES, [0.3, 0.05, 0.05, 0.1, 0.15, 0.02, 0.13, 0.2], n),
        "flag": _sample_categorical(rng, FLAGS, [0.85, 0.05, 0.03, 0.05, 0.02], n),
        "src_bytes": rng.lognormal(6, 1.5, n),
        "dst_bytes": rng.lognormal(6, 1.8, n),
        "wrong_fragment": rng.poisson(0.01, n),
        "urgent": rng.poisson(0.001, n),
        "hot": rng.poisson(0.05, n),
        "num_failed_logins": rng.poisson(0.02, n),
        "logged_in": rng.binomial(1, 0.6, n),
        "num_compromised": np.zeros(n),
        "root_shell": np.zeros(n),
        "su_attempted": np.zeros(n),
        "num_root": np.zeros(n),
        "num_file_creations": rng.poisson(0.1, n),
        "num_shells": np.zeros(n),
        "num_access_files": rng.poisson(0.05, n),
        "count": rng.poisson(5, n) + 1,
        "srv_count": rng.poisson(5, n) + 1,
        "serror_rate": rng.beta(1, 20, n),
        "srv_serror_rate": rng.beta(1, 20, n),
        "rerror_rate": rng.beta(1, 20, n),
        "srv_rerror_rate": rng.beta(1, 20, n),
        "same_srv_rate": rng.beta(8, 2, n),
        "diff_srv_rate": rng.beta(2, 8, n),
        "dst_host_count": rng.poisson(20, n) + 1,
        "dst_host_srv_count": rng.poisson(20, n) + 1,
        "dst_host_same_srv_rate": rng.beta(8, 2, n),
        "dst_host_diff_srv_rate": rng.beta(2, 8, n),
        "class": "normal",
    })


def _generate_dos(rng, n):
    return pd.DataFrame({
        "duration": rng.exponential(2, n),
        "protocol_type": _sample_categorical(rng, PROTOCOLS, [0.5, 0.1, 0.4], n),
        "service": _sample_categorical(rng, SERVICES, [0.4, 0.02, 0.02, 0.02, 0.05, 0.02, 0.4, 0.07], n),
        "flag": _sample_categorical(rng, FLAGS, [0.1, 0.6, 0.2, 0.05, 0.05], n),
        "src_bytes": rng.lognormal(3, 1, n),
        "dst_bytes": rng.lognormal(1, 1, n),
        "wrong_fragment": rng.poisson(0.3, n),
        "urgent": rng.poisson(0.001, n),
        "hot": rng.poisson(0.02, n),
        "num_failed_logins": rng.poisson(0.01, n),
        "logged_in": rng.binomial(1, 0.02, n),
        "num_compromised": np.zeros(n),
        "root_shell": np.zeros(n),
        "su_attempted": np.zeros(n),
        "num_root": np.zeros(n),
        "num_file_creations": np.zeros(n),
        "num_shells": np.zeros(n),
        "num_access_files": np.zeros(n),
        "count": rng.poisson(300, n) + 50,
        "srv_count": rng.poisson(300, n) + 50,
        "serror_rate": rng.beta(15, 3, n),
        "srv_serror_rate": rng.beta(15, 3, n),
        "rerror_rate": rng.beta(3, 15, n),
        "srv_rerror_rate": rng.beta(3, 15, n),
        "same_srv_rate": rng.beta(9, 1, n),
        "diff_srv_rate": rng.beta(1, 9, n),
        "dst_host_count": rng.poisson(250, n) + 1,
        "dst_host_srv_count": rng.poisson(250, n) + 1,
        "dst_host_same_srv_rate": rng.beta(9, 1, n),
        "dst_host_diff_srv_rate": rng.beta(1, 9, n),
        "class": "dos",
    })


def _generate_probe(rng, n):
    return pd.DataFrame({
        "duration": rng.exponential(1, n),
        "protocol_type": _sample_categorical(rng, PROTOCOLS, [0.6, 0.1, 0.3], n),
        "service": _sample_categorical(rng, SERVICES, [0.15, 0.1, 0.05, 0.15, 0.1, 0.1, 0.2, 0.15], n),
        "flag": _sample_categorical(rng, FLAGS, [0.15, 0.5, 0.25, 0.05, 0.05], n),
        "src_bytes": rng.lognormal(2, 1, n),
        "dst_bytes": rng.lognormal(1, 1, n),
        "wrong_fragment": rng.poisson(0.05, n),
        "urgent": rng.poisson(0.001, n),
        "hot": rng.poisson(0.03, n),
        "num_failed_logins": rng.poisson(0.05, n),
        "logged_in": rng.binomial(1, 0.05, n),
        "num_compromised": np.zeros(n),
        "root_shell": np.zeros(n),
        "su_attempted": np.zeros(n),
        "num_root": np.zeros(n),
        "num_file_creations": np.zeros(n),
        "num_shells": np.zeros(n),
        "num_access_files": np.zeros(n),
        "count": rng.poisson(15, n) + 1,
        "srv_count": rng.poisson(3, n) + 1,
        "serror_rate": rng.beta(5, 5, n),
        "srv_serror_rate": rng.beta(5, 5, n),
        "rerror_rate": rng.beta(5, 5, n),
        "srv_rerror_rate": rng.beta(5, 5, n),
        "same_srv_rate": rng.beta(2, 8, n),
        "diff_srv_rate": rng.beta(8, 2, n),
        "dst_host_count": rng.poisson(100, n) + 1,
        "dst_host_srv_count": rng.poisson(5, n) + 1,
        "dst_host_same_srv_rate": rng.beta(2, 8, n),
        "dst_host_diff_srv_rate": rng.beta(8, 2, n),
        "class": "probe",
    })


def _generate_r2l(rng, n):
    return pd.DataFrame({
        "duration": rng.exponential(80, n),
        "protocol_type": _sample_categorical(rng, PROTOCOLS, [0.9, 0.05, 0.05], n),
        "service": _sample_categorical(rng, SERVICES, [0.1, 0.25, 0.15, 0.2, 0.05, 0.2, 0.03, 0.02], n),
        "flag": _sample_categorical(rng, FLAGS, [0.7, 0.1, 0.1, 0.05, 0.05], n),
        "src_bytes": rng.lognormal(5, 1.2, n),
        "dst_bytes": rng.lognormal(4, 1.5, n),
        "wrong_fragment": rng.poisson(0.01, n),
        "urgent": rng.poisson(0.001, n),
        "hot": rng.poisson(0.3, n),
        "num_failed_logins": rng.poisson(1.5, n),
        "logged_in": rng.binomial(1, 0.4, n),
        "num_compromised": rng.poisson(0.2, n),
        "root_shell": np.zeros(n),
        "su_attempted": np.zeros(n),
        "num_root": np.zeros(n),
        "num_file_creations": rng.poisson(0.2, n),
        "num_shells": np.zeros(n),
        "num_access_files": rng.poisson(0.3, n),
        "count": rng.poisson(3, n) + 1,
        "srv_count": rng.poisson(3, n) + 1,
        "serror_rate": rng.beta(1, 20, n),
        "srv_serror_rate": rng.beta(1, 20, n),
        "rerror_rate": rng.beta(2, 15, n),
        "srv_rerror_rate": rng.beta(2, 15, n),
        "same_srv_rate": rng.beta(6, 4, n),
        "diff_srv_rate": rng.beta(4, 6, n),
        "dst_host_count": rng.poisson(10, n) + 1,
        "dst_host_srv_count": rng.poisson(10, n) + 1,
        "dst_host_same_srv_rate": rng.beta(6, 4, n),
        "dst_host_diff_srv_rate": rng.beta(4, 6, n),
        "class": "r2l",
    })


def _generate_u2r(rng, n):
    return pd.DataFrame({
        "duration": rng.exponential(150, n),
        "protocol_type": _sample_categorical(rng, PROTOCOLS, [0.95, 0.03, 0.02], n),
        "service": _sample_categorical(rng, SERVICES, [0.1, 0.05, 0.05, 0.35, 0.02, 0.35, 0.05, 0.03], n),
        "flag": _sample_categorical(rng, FLAGS, [0.8, 0.05, 0.05, 0.05, 0.05], n),
        "src_bytes": rng.lognormal(7, 1.5, n),
        "dst_bytes": rng.lognormal(6, 1.5, n),
        "wrong_fragment": rng.poisson(0.01, n),
        "urgent": rng.poisson(0.01, n),
        "hot": rng.poisson(1.5, n),
        "num_failed_logins": rng.poisson(0.1, n),
        "logged_in": rng.binomial(1, 0.9, n),
        "num_compromised": rng.poisson(1.0, n),
        "root_shell": rng.binomial(1, 0.6, n),
        "su_attempted": rng.binomial(1, 0.4, n),
        "num_root": rng.poisson(1.5, n),
        "num_file_creations": rng.poisson(0.8, n),
        "num_shells": rng.poisson(0.5, n),
        "num_access_files": rng.poisson(0.6, n),
        "count": rng.poisson(2, n) + 1,
        "srv_count": rng.poisson(2, n) + 1,
        "serror_rate": rng.beta(1, 20, n),
        "srv_serror_rate": rng.beta(1, 20, n),
        "rerror_rate": rng.beta(1, 20, n),
        "srv_rerror_rate": rng.beta(1, 20, n),
        "same_srv_rate": rng.beta(7, 3, n),
        "diff_srv_rate": rng.beta(3, 7, n),
        "dst_host_count": rng.poisson(5, n) + 1,
        "dst_host_srv_count": rng.poisson(5, n) + 1,
        "dst_host_same_srv_rate": rng.beta(7, 3, n),
        "dst_host_diff_srv_rate": rng.beta(3, 7, n),
        "class": "u2r",
    })


def generate_dataset(n_total: int = 20000, seed: int = RNG_SEED) -> pd.DataFrame:
    """
    Generate a synthetic labeled network intrusion dataset with realistic
    class imbalance (normal traffic dominates; u2r is rare, as in real life).
    """
    rng = np.random.default_rng(seed)

    # Realistic imbalance, similar in spirit to NSL-KDD proportions
    proportions = {
        "normal": 0.55,
        "dos": 0.25,
        "probe": 0.12,
        "r2l": 0.06,
        "u2r": 0.02,
    }
    counts = {k: max(int(n_total * v), 20) for k, v in proportions.items()}

    generators = {
        "normal": _generate_normal,
        "dos": _generate_dos,
        "probe": _generate_probe,
        "r2l": _generate_r2l,
        "u2r": _generate_u2r,
    }

    frames = [generators[cls](rng, n) for cls, n in counts.items()]
    df = pd.concat(frames, ignore_index=True)

    # Clip rate features to valid [0, 1] range and counts to non-negative
    rate_cols = [c for c in df.columns if "rate" in c]
    for c in rate_cols:
        df[c] = df[c].clip(0, 1)
    numeric_nonneg = ["duration", "src_bytes", "dst_bytes", "count", "srv_count",
                       "dst_host_count", "dst_host_srv_count"]
    for c in numeric_nonneg:
        df[c] = df[c].clip(lower=0)

    # Shuffle rows so classes are interleaved (not block-ordered)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Binary label: normal vs attack
    df["label"] = np.where(df["class"] == "normal", "normal", "attack")

    return df


if __name__ == "__main__":
    df = generate_dataset(20000)
    df.to_csv("network_traffic.csv", index=False)
    print(f"Generated {len(df)} records -> network_traffic.csv")
    print(df["class"].value_counts())
