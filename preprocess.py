"""
preprocess.py
==========================================================
Dataset-specific preprocessing module for the real CIC IoT datasets.

This module loads each supported raw dataset from `dataset/raw/`,
maps the native columns onto the project-wide unified schema, and
produces a cleaned, numeric, model-ready split for training and
inference.

The supported datasets are kept isolated by year so the real-world
CIC IoT pipelines remain compatible with the existing ML + hybrid
training stack without mixing datasets or overwriting artifacts.
==========================================================
"""

import glob
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

from config import Config
from feature_engineering import FeatureEngineer
from utils.logger import get_logger

logger = get_logger(__name__)

EPS = 1e-6


class DataPreprocessor:
    """
    Orchestrates loading, schema-mapping, merging, cleaning,
    encoding, scaling and splitting of the three source datasets
    into a single model-ready dataset.
    """

    def __init__(self):
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.target_encoder: LabelEncoder | None = None
        self.scaler = None
        self.cleaning_report: dict = {}

    # ==========================================================
    # STEP 1 -- Loading raw files
    # ==========================================================
    def load_raw_datasets(self) -> dict:
        """
        Scans `dataset/raw/` for files matching each supported
        real CIC IoT dataset and loads them by year.

        Returns a dict keyed by the supported dataset names, e.g.
        {"CICIoT2022": DataFrame, "CICIoT2023": DataFrame, ...}.
        Only datasets for which at least one matching file was
        found are included.
        """
        found = {}
        all_files = glob.glob(
    os.path.join(Config.RAW_DATASET_DIR, "**", "*.csv"),
    recursive=True
)
        all_files = [f for f in all_files if os.path.isfile(f) and not f.endswith(".gitkeep")]

        dataset_keywords = {
            "CICIoT2022": ["ciciot2022", "cic_iot_2022", "dos tcp flood", "benign traffic"],
            "CICIoT2023": [
                "ciciot2023",
                "ciciot23",
                "cic_iot",
                "merged",
            ],
            "CICIoT2024": ["ciciot2024", "cic_iot_2024"],
            "CICIoT2025": [
                "ciciot2025",
                "cic_iot_2025",
                "attack_samples_1sec",
                "benign_samples_1sec",
            ],
        }

        for dataset_name, keywords in dataset_keywords.items():
            matches = [
                f for f in all_files
                if any(kw in f.lower() for kw in keywords)
            ]
            if not matches:
                continue

            frames = []
            for path in matches:
                try:
                    df = pd.read_csv(path)
                    frames.append(df)
                    logger.info("Loaded %s (%d rows) from %s", dataset_name, len(df), path)
                except Exception as exc:
                    logger.error("Failed to read %s: %s", path, exc)

            if frames:
                found[dataset_name] = pd.concat(frames, ignore_index=True)

        if not found:
            raise FileNotFoundError(
                f"No dataset files found in {Config.RAW_DATASET_DIR}. "
                "Run `python data_generator.py` first, or upload dataset files."
            )

        return found

    # ==========================================================
    # STEP 2 -- Schema mapping (per dataset)
    # ==========================================================
    @staticmethod
    def _classify_service(port) -> str:
        port_map = {80: "http", 443: "https", 53: "dns", 21: "ftp", 22: "ssh", 25: "smtp", 23: "telnet"}
        try:
            return port_map.get(int(port), "other")
        except (ValueError, TypeError):
            return "other"

    def map_ciciot2023(self, df: pd.DataFrame) -> pd.DataFrame:
        """Maps native CICIoT2023 columns onto the unified schema."""
        out = pd.DataFrame()

        # Basic traffic statistics
        out["duration"] = df.get("Header_Length", 0)
        out["src_bytes"] = df.get("Tot sum", 0)
        out["dst_bytes"] = df.get("Tot size", 0)
        out["src_packets"] = df.get("Number", 0)
        out["dst_packets"] = df.get("Number", 0)

        out["src_pkt_rate"] = df.get("Rate", 0)
        out["dst_pkt_rate"] = df.get("Rate", 0)

        # TCP flags
        out["syn_count"] = df.get("syn_count", 0)
        out["ack_count"] = df.get("ack_count", 0)

        out["error_rate"] = (
            df.get("rst_flag_number", 0).fillna(0)
            + df.get("fin_flag_number", 0).fillna(0)
        )

        out["same_service_rate"] = np.nan
        out["diff_service_rate"] = np.nan
        out["num_failed_logins"] = np.nan

        out["ttl_src"] = df.get("Time_To_Live", np.nan)
        out["ttl_dst"] = df.get("Time_To_Live", np.nan)

        # Protocol
        protocol_map = {
            1: "icmp",
            6: "tcp",
            17: "udp",
        }

        out["protocol"] = (
            df.get("Protocol Type")
            .map(protocol_map)
            .fillna("other")
        )

        # Service detection
        out["service"] = "other"

        out.loc[df.get("HTTP", 0) > 0, "service"] = "http"
        out.loc[df.get("HTTPS", 0) > 0, "service"] = "https"
        out.loc[df.get("DNS", 0) > 0, "service"] = "dns"
        out.loc[df.get("SMTP", 0) > 0, "service"] = "smtp"
        out.loc[df.get("SSH", 0) > 0, "service"] = "ssh"
        out.loc[df.get("Telnet", 0) > 0, "service"] = "telnet"
        out.loc[df.get("IRC", 0) > 0, "service"] = "irc"

        # Connection state
        out["state_flag"] = np.where(
            df.get("syn_flag_number", 0) > df.get("ack_flag_number", 0),
            "S0",
            "SF",
        )

        out["logged_in"] = 0
        out["is_host_login"] = 0
        out["is_guest_login"] = 0

        # Target
        # -----------------------------
        # Normalize CICIoT2023 Labels
        # -----------------------------
        attack_map = {
            "BENIGN": "Normal",
            "BENIGNTRAFFIC": "Normal",
            "BENIGN_TRAFFIC": "Normal",
            "DOS_TCP_FLOOD": "DoS",
            "DOS_UDP_FLOOD": "DoS",
            "DOS_HTTP_FLOOD": "DoS",
            "DOS_SYN_FLOOD": "DoS",
            "DDOS_TCP_FLOOD": "DDoS",
            "DDOS_UDP_FLOOD": "DDoS",
            "DDOS_ICMP_FLOOD": "DDoS",
            "DDOS_HTTP_FLOOD": "DDoS",
            "DDOS_ACK_FRAGMENTATION": "DDoS",
            "DDOS_UDP_FRAGMENTATION": "DDoS",
            "DDOS_ICMP_FRAGMENTATION": "DDoS",
            "DDOS_PSHACK_FLOOD": "DDoS",
            "DDOS_RSTFINFLOOD": "DDoS",
            "DDOS_SYN_FLOOD": "DDoS",
            "DDOS_SYNONYMOUSIP_FLOOD": "DDoS",
            "MIRAI_GREIP_FLOOD": "Botnet",
            "MIRAI_GREETH_FLOOD": "Botnet",
            "MIRAI_UDPPLAIN": "Botnet",
            "MITM_ARPSPOOFING": "Unauthorized Access",
            "DNS_SPOOFING": "Unauthorized Access",
            "VULNERABILITYSCAN": "Port Scan",
            "RECON_PINGSWEEP": "Port Scan",
            "RECON_OSSCAN": "Port Scan",
            "RECON_PORTSCAN": "Port Scan",
            "RECON_HOSTDISCOVERY": "Port Scan",
            "DICTIONARYBRUTEFORCE": "Brute Force",
            "SQLINJECTION": "Web Attack",
            "COMMANDINJECTION": "Web Attack",
            "BROWSERHIJACKING": "Web Attack",
            "XSS": "Web Attack",
            "UPLOADING_ATTACK": "Unauthorized Access",
            "UPLOADING ATTACK": "Unauthorized Access",
        }
        label_col = "Label" if "Label" in df.columns else "label"
        labels = df[label_col].astype(str).str.strip()
        normalized = labels.str.upper().str.replace("-", "_").str.replace(" ", "_")
        out["attack_category"] = normalized.map(attack_map)

        out["source_dataset"] = "CICIoT2023"
        out["year"] = Config.DATASET_YEAR_MAP["CICIoT2023"]

        return out

    # Registry mapping each supported dataset name to the bound
    # schema-mapper method that turns its native columns into the
    # unified schema. Defined as a class attribute (dict of method
    # names, resolved via getattr on `self`) so it lives alongside
    # the mapper methods it references.
    SCHEMA_MAPPERS = {
        "CICIoT2022": "map_ciciot2022",
        "CICIoT2023": "map_ciciot2023",
        "CICIoT2024": "map_ciciot2024",
        "CICIoT2025": "map_ciciot2025",
    }

    # ==========================================================
    # STEP 3 -- Merge
    # ==========================================================
    def merge_datasets(self, raw_datasets: dict) -> pd.DataFrame:
        """
        Applies the correct schema mapper to each raw dataset and
        concatenates the results into a single unified DataFrame.
        """
        mapped_frames = []
        for name, df in raw_datasets.items():
            mapper_name = self.SCHEMA_MAPPERS.get(name)
            if mapper_name is None:
                logger.warning("No schema mapper registered for dataset '%s', skipping", name)
                continue
            mapper = getattr(self, mapper_name)
            mapped = mapper(df)
            logger.info("Mapped %s -> unified schema (%d rows)", name, len(mapped))
            mapped_frames.append(mapped)

        merged = pd.concat(mapped_frames, ignore_index=True)

        # Normalize attack_category text to the official taxonomy.
        # A plain str.title() would mangle acronyms ("DoS" -> "Dos",
        # "DDoS" -> "Ddos"), so unify via an explicit lowercased
        # lookup table built from Config.ATTACK_CLASSES instead.
        canonical_lookup = {cls.lower(): cls for cls in Config.ATTACK_CLASSES}
        normalized = merged["attack_category"].astype(str).str.strip().str.lower()
        merged["attack_category"] = normalized.map(canonical_lookup)

        unexpected = merged["attack_category"].isna()
        if unexpected.any():
            bad_values = normalized[unexpected].unique().tolist()
            logger.warning("Unrecognized attack_category labels found (dropped): %s", bad_values)
            merged = merged[~unexpected].reset_index(drop=True)

        logger.info(
            "Merged dataset: %d total rows from %d source datasets",
            len(merged), len(mapped_frames),
        )
        return merged

    # ==========================================================
    # STEP 4 -- Cleaning
    # ==========================================================
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Performs: duplicate removal, infinite-value handling,
        missing-value imputation, outlier capping, and constant
        column removal. Records a summary in `self.cleaning_report`
        for the training report generated in later phases.
        """
        df = df.copy()
        report = {}

        # ---- 1. Duplicate removal ----
        n_before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = n_before - len(df)

        # ---- 2. Replace infinities with NaN so they are imputed ----
        numeric_cols = [c for c in Config.UNIFIED_NUMERIC_COLUMNS if c in df.columns]
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

        # ---- 3. Missing-value imputation ----
        missing_before = df[numeric_cols].isna().sum().to_dict()
        for col in numeric_cols:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val if not np.isnan(median_val) else 0)
        report["numeric_missing_imputed"] = {
            k: int(v) for k, v in missing_before.items() if v > 0
        }

        categorical_cols = [c for c in Config.UNIFIED_CATEGORICAL_COLUMNS if c in df.columns]
        missing_cat_before = df[categorical_cols].isna().sum().to_dict()
        for col in categorical_cols:
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else "unknown"
            df[col] = df[col].fillna(fill_val)
        report["categorical_missing_imputed"] = {
            k: int(v) for k, v in missing_cat_before.items() if v > 0
        }

        binary_cols = [c for c in Config.UNIFIED_BINARY_COLUMNS if c in df.columns]
        for col in binary_cols:
            df[col] = df[col].fillna(0).astype(int)

        # Drop rows with a missing/unlabeled target -- cannot train on those.
        n_before_target = len(df)
        df = df.dropna(subset=["attack_category"])
        report["rows_dropped_missing_target"] = n_before_target - len(df)

        # ---- 4. Outlier capping (IQR method) ----
        outliers_capped = {}
        for col in numeric_cols:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
            n_capped = int(((df[col] < lower) | (df[col] > upper)).sum())
            if n_capped:
                df[col] = df[col].clip(lower=lower, upper=upper)
                outliers_capped[col] = n_capped
        report["outliers_capped"] = outliers_capped

        # ---- 5. Drop constant columns (zero variance -> no signal) ----
        constant_cols = [c for c in numeric_cols if df[c].nunique() <= 1]
        if constant_cols:
            df = df.drop(columns=constant_cols)
            report["constant_columns_dropped"] = constant_cols

        self.cleaning_report = report
        logger.info("Cleaning complete. Report: %s", json.dumps(report, default=str))
        return df.reset_index(drop=True)

    # ==========================================================
    # STEP 5 -- Categorical encoding
    # ==========================================================
    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Label-encodes every unified categorical column plus the
        target `attack_category`. Encoders are stored on the
        instance (and persisted via `save_artifacts`) so the exact
        same mapping is used at inference time.
        """
        df = df.copy()
        categorical_cols = [c for c in Config.UNIFIED_CATEGORICAL_COLUMNS if c in df.columns]

        for col in categorical_cols:
            if fit:
                encoder = LabelEncoder()
                df[col] = encoder.fit_transform(df[col].astype(str))
                self.label_encoders[col] = encoder
            else:
                encoder = self.label_encoders[col]
                # Map unseen categories to a designated "unknown" bucket
                # rather than raising, since production traffic may
                # contain values not seen during training.
                known = set(encoder.classes_)
                df[col] = df[col].astype(str).apply(lambda v: v if v in known else encoder.classes_[0])
                df[col] = encoder.transform(df[col])

        if "attack_category" in df.columns:
            if fit:
                self.target_encoder = LabelEncoder()
                df["attack_category"] = self.target_encoder.fit_transform(df["attack_category"])
            else:
                df["attack_category"] = self.target_encoder.transform(df["attack_category"])

        logger.info("Encoded categorical columns: %s", categorical_cols)
        return df

    # ==========================================================
    # STEP 6 -- Scaling
    # ==========================================================
    def scale_numeric(self, df: pd.DataFrame, feature_cols: list, fit: bool = True) -> pd.DataFrame:
        """Scales the given numeric feature columns in-place (returns a copy)."""
        df = df.copy()

        if fit:
            self.scaler = (
                StandardScaler() if Config.SCALER_TYPE == "standard" else MinMaxScaler()
            )
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        else:
            if self.scaler is None:
                raise RuntimeError("scale_numeric called with fit=False but no scaler is fitted/loaded.")
            # Ensure feature order matches the fitted scaler to avoid
            # scikit-learn's "feature names must match" error. If the
            # scaler records feature_names_in_, verify the sets match and
            # reorder accordingly. If they don't match, raise an error
            # rather than silently proceeding with incompatible artifacts.
            scaler_feature_names = getattr(self.scaler, "feature_names_in_", None)
            if scaler_feature_names is not None:
                scaler_set = set(scaler_feature_names.tolist() if hasattr(scaler_feature_names, 'tolist') else list(scaler_feature_names))
                provided_set = set(feature_cols)
                if scaler_set != provided_set:
                    missing = scaler_set - provided_set
                    extra = provided_set - scaler_set
                    raise RuntimeError(
                        "Preprocessing artifact mismatch: scaler was fitted on different feature names. "
                        f"Missing columns: {sorted(list(missing))}; Extra columns: {sorted(list(extra))}. "
                        "Regenerate dataset-specific artifacts so training artifacts and inference artifacts match."
                    )
                # Reorder df columns to match the scaler's fitted order
                ordered_cols = list(scaler_feature_names)
                df[ordered_cols] = self.scaler.transform(df[ordered_cols])
                return df
            # No feature name metadata on scaler; attempt to transform in provided order
            df[feature_cols] = self.scaler.transform(df[feature_cols])
            return df

        logger.info(
            "Scaled %d numeric feature columns using %s", len(feature_cols), Config.SCALER_TYPE
        )
        return df

    # ==========================================================
    # STEP 7 -- Train / validation / test split
    # ==========================================================
    def split_data(self, X: pd.DataFrame, y: pd.Series):
        """
        Stratified split into train / validation / test sets,
        preserving the (imbalanced) class distribution in every
        split, per Config.TEST_SIZE / Config.VALIDATION_SIZE.
        """
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_STATE,
            stratify=y,
        )

        val_fraction_of_remaining = Config.VALIDATION_SIZE / (1 - Config.TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full,
            test_size=val_fraction_of_remaining,
            random_state=Config.RANDOM_STATE,
            stratify=y_train_full,
        )

        logger.info(
            "Split dataset -> train=%d, val=%d, test=%d",
            len(X_train), len(X_val), len(X_test),
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ==========================================================
    # Persistence of fitted artifacts
    # ==========================================================
    def save_artifacts(self, artifact_dir: str | None = None):
        base = artifact_dir or Config.PREPROCESSING_ARTIFACTS_DIR
        os.makedirs(base, exist_ok=True)

        joblib.dump(
            self.label_encoders,
            os.path.join(base, "label_encoders.pkl"),
        )
        joblib.dump(
            self.target_encoder,
            os.path.join(base, "target_encoder.pkl"),
        )
        joblib.dump(
            self.scaler,
            os.path.join(base, "scaler.pkl"),
        )
        with open(os.path.join(base, "cleaning_report.json"), "w") as f:
            json.dump(self.cleaning_report, f, indent=2, default=str)

        logger.info("Saved preprocessing artifacts to %s", base)

    def load_artifacts(self, artifact_dir: str | None = None):
        """
        Loads saved preprocessing artifacts. Tries the provided artifact_dir first
        (dataset-specific), then falls back to the global PREPROCESSING_ARTIFACTS_DIR
        (saved_models/preprocessing) for backwards compatibility.
        """
        candidate_bases = []
        if artifact_dir:
            candidate_bases.append(artifact_dir)
        candidate_bases.append(Config.PREPROCESSING_ARTIFACTS_DIR)

        last_exc = None
        for base in candidate_bases:
            try:
                self.label_encoders = joblib.load(os.path.join(base, "label_encoders.pkl"))
                self.target_encoder = joblib.load(os.path.join(base, "target_encoder.pkl"))
                self.scaler = joblib.load(os.path.join(base, "scaler.pkl"))
                logger.info("Loaded preprocessing artifacts from %s", base)
                return
            except Exception as exc:
                last_exc = exc
                logger.debug("Preprocessing artifacts not found in %s: %s", base, exc)

        # If we reach here no candidate base had the required artifacts.
        raise FileNotFoundError(
            f"Preprocessing artifacts not found in any candidate locations: {candidate_bases}"
        ) from last_exc

    # ==========================================================
    # Full pipeline orchestration
    # ==========================================================
    def map_ciciot2022(self, df: pd.DataFrame) -> pd.DataFrame:
        """Maps the CIC-IoT 2022 raw flow CSVs onto the unified schema."""
        df = df.copy()
        out = pd.DataFrame()

        def safe_numeric(series, default=0.0):
            if series is None:
                return pd.Series([default] * len(df), index=df.index)
            return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default)

        out["duration"] = safe_numeric(df.get("Flow Duration"), 0.0)
        out["src_bytes"] = safe_numeric(df.get("Total Length of Fwd Packet"), 0.0)
        out["dst_bytes"] = safe_numeric(df.get("Total Length of Bwd Packet"), 0.0)
        out["src_packets"] = safe_numeric(df.get("Total Fwd Packet"), 0.0)
        out["dst_packets"] = safe_numeric(df.get("Total Bwd packets"), 0.0)

        duration = out["duration"].replace(0, 1e-6)
        out["src_pkt_rate"] = safe_numeric(df.get("Fwd Packets/s"), 0.0)
        out["dst_pkt_rate"] = safe_numeric(df.get("Bwd Packets/s"), 0.0)
        out["syn_count"] = safe_numeric(df.get("SYN Flag Count"), 0.0)
        out["ack_count"] = safe_numeric(df.get("ACK Flag Count"), 0.0)
        out["error_rate"] = (
            safe_numeric(df.get("RST Flag Count"), 0.0)
            + safe_numeric(df.get("FIN Flag Count"), 0.0)
        )
        out["same_service_rate"] = np.nan
        out["diff_service_rate"] = np.nan
        out["num_failed_logins"] = np.nan
        out["ttl_src"] = np.nan
        out["ttl_dst"] = np.nan

        protocol_map = {6: "tcp", 17: "udp", 1: "icmp"}
        protocol_series = df.get("Protocol")
        if protocol_series is not None:
            out["protocol"] = pd.to_numeric(protocol_series, errors="coerce").map(protocol_map).fillna("other")
        else:
            out["protocol"] = "other"

        dst_port = safe_numeric(df.get("Dst Port"), 0.0)
        out["service"] = dst_port.apply(self._classify_service)
        out["state_flag"] = np.where(
            out["syn_count"] > out["ack_count"],
            "S0",
            "SF",
        )
        out["logged_in"] = 0
        out["is_host_login"] = 0
        out["is_guest_login"] = 0

        attack_label_raw = df.get("Attack Name")
        if attack_label_raw is not None:
            attack_name = attack_label_raw.astype(str).str.strip()
            attack_category = attack_name.map({
                "Benign Traffic": "Benign",
                "DoS TCP Flood": "DoS TCP Flood",
            })
            fallback = pd.to_numeric(df.get("Label"), errors="coerce")
            attack_category = attack_category.fillna(
                fallback.map({0.0: "Benign", 1.0: "DoS TCP Flood"})
            )
        else:
            fallback = pd.to_numeric(df.get("Label"), errors="coerce")
            attack_category = fallback.map({0.0: "Benign", 1.0: "DoS TCP Flood"})

        out["attack_category"] = attack_category.astype(str)
        out["source_dataset"] = "CICIoT2022"
        out["year"] = Config.DATASET_YEAR_MAP["CICIoT2022"]
        return out

    def load_ciciot2022_raw_data(self, raw_dir: str | None = None) -> pd.DataFrame:
        """Loads the raw 2022 CIC-IoT CSV files without modifying the originals."""
        dir_path = raw_dir or os.path.join(Config.RAW_DATASET_DIR, "CIC_IoT_2022")
        if not os.path.isdir(dir_path):
            raise FileNotFoundError(f"2022 source directory not found: {dir_path}")

        csv_files = sorted(
            os.path.join(dir_path, file_name)
            for file_name in os.listdir(dir_path)
            if file_name.lower().endswith(".csv")
        )
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dir_path}")

        frames = []
        for path in csv_files:
            try:
                df = pd.read_csv(path, low_memory=False)
                frames.append(df)
                logger.info("Loaded CICIoT2022 raw CSV: %s (%d rows)", path, len(df))
            except Exception as exc:
                logger.error("Failed to read CICIoT2022 file %s: %s", path, exc)
                raise

        combined = pd.concat(frames, ignore_index=True)
        logger.info("Combined CICIoT2022 raw data: %d rows", len(combined))
        return combined

    def clean_ciciot2022_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Cleans the mapped CICIoT2022 data and returns summary stats."""
        report: dict = {}
        df = df.copy()

        n_before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = int(n_before - len(df))

        for col in [
            "duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets",
            "src_pkt_rate", "dst_pkt_rate", "syn_count", "ack_count", "error_rate",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        for col in [
            "duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets",
            "src_pkt_rate", "dst_pkt_rate", "syn_count", "ack_count", "error_rate",
            "same_service_rate", "diff_service_rate", "num_failed_logins", "ttl_src", "ttl_dst",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                non_null = df[col].dropna()
                median_val = non_null.median() if len(non_null) > 0 else 0.0
                df[col] = df[col].fillna(median_val)
                if col in {"duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets", "src_pkt_rate", "dst_pkt_rate", "syn_count", "ack_count", "error_rate", "same_service_rate", "diff_service_rate", "num_failed_logins", "ttl_src", "ttl_dst"}:
                    df[col] = df[col].clip(lower=0.0)

        for col in ["protocol", "service", "state_flag"]:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str)

        # Validate target values and normalize to exactly the required binary format.
        valid_map = {"Benign": "Benign", "DoS TCP Flood": "DoS TCP Flood", "Benign Traffic": "Benign"}
        target_series = df["attack_category"].astype(str).str.strip()
        df["attack_category"] = target_series.map(valid_map)
        invalid_target_mask = df["attack_category"].isna()
        if invalid_target_mask.any():
            fallback_label = pd.to_numeric(df.get("Label"), errors="coerce")
            df.loc[invalid_target_mask, "attack_category"] = fallback_label[invalid_target_mask].map({0.0: "Benign", 1.0: "DoS TCP Flood"})
        invalid_target_mask = df["attack_category"].isna()
        report["rows_dropped_invalid_target"] = int(invalid_target_mask.sum())
        df = df.loc[~invalid_target_mask].reset_index(drop=True)

        if "protocol" in df.columns:
            df["protocol"] = df["protocol"].astype(str).str.lower()
        if "service" in df.columns:
            df["service"] = df["service"].astype(str).str.lower()
        if "state_flag" in df.columns:
            df["state_flag"] = df["state_flag"].astype(str).str.upper()

        report["rows_after_cleaning"] = int(len(df))
        report["class_distribution"] = df["attack_category"].value_counts().to_dict()
        return df, report

    def clean_ciciot2024_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Cleans the mapped CICIoT2024 data and keeps the project taxonomy consistent."""
        report: dict = {}
        df = df.copy()

        n_before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = int(n_before - len(df))

        for col in [
            "duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets",
            "src_pkt_rate", "dst_pkt_rate", "syn_count", "ack_count", "error_rate",
            "same_service_rate", "diff_service_rate", "num_failed_logins", "ttl_src", "ttl_dst",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        for col in [
            "duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets",
            "src_pkt_rate", "dst_pkt_rate", "syn_count", "ack_count", "error_rate",
            "same_service_rate", "diff_service_rate", "num_failed_logins", "ttl_src", "ttl_dst",
        ]:
            if col in df.columns:
                non_null = df[col].dropna()
                fill = non_null.median() if len(non_null) > 0 else 0.0
                df[col] = df[col].fillna(fill)
                df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0.0)

        for col in ["protocol", "service", "state_flag"]:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str)

        valid_map = {
            "Normal": "Normal",
            "DoS": "DoS",
            "DDoS": "DDoS",
            "Port Scan": "Port Scan",
            "Unauthorized Access": "Unauthorized Access",
            "Botnet": "Botnet",
            "Brute Force": "Brute Force",
            "Web Attack": "Web Attack",
        }
        target_series = df["attack_category"].astype(str).str.strip()
        df["attack_category"] = target_series.map(valid_map).fillna("Unauthorized Access")

        invalid_target_mask = df["attack_category"].isna()
        report["rows_dropped_invalid_target"] = int(invalid_target_mask.sum())
        df = df.loc[~invalid_target_mask].reset_index(drop=True)

        if "protocol" in df.columns:
            df["protocol"] = df["protocol"].astype(str).str.lower()
        if "service" in df.columns:
            df["service"] = df["service"].astype(str).str.lower()
        if "state_flag" in df.columns:
            df["state_flag"] = df["state_flag"].astype(str).str.upper()

        report["rows_after_cleaning"] = int(len(df))
        report["class_distribution"] = df["attack_category"].value_counts().to_dict()
        return df, report

    def load_ciciot2024_raw_data(self, raw_dir: str | None = None) -> pd.DataFrame:
        """Loads all raw CICIoT2024 CSV files without modifying the originals."""
        dir_path = raw_dir or os.path.join(Config.RAW_DATASET_DIR, "2024")
        if not os.path.isdir(dir_path):
            raise FileNotFoundError(f"2024 source directory not found: {dir_path}")

        csv_files = sorted(
            os.path.join(dir_path, file_name)
            for file_name in os.listdir(dir_path)
            if file_name.lower().endswith(".csv")
        )
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dir_path}")

        frames = []
        for path in csv_files:
            try:
                chunk_frames = []
                for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False):
                    chunk_frames.append(chunk)
                if chunk_frames:
                    combined_chunk = pd.concat(chunk_frames, ignore_index=True)
                    frames.append(combined_chunk)
                    logger.info("Loaded CICIoT2024 raw CSV: %s (%d rows)", path, len(combined_chunk))
            except Exception as exc:
                logger.error("Failed to read CICIoT2024 file %s: %s", path, exc)
                raise

        combined = pd.concat(frames, ignore_index=True)
        logger.info("Combined CICIoT2024 raw data: %d rows", len(combined))
        return combined

    def map_ciciot2024(self, df: pd.DataFrame) -> pd.DataFrame:
        """Maps the CICIoT2024 raw traffic CSVs onto the unified schema."""
        df = df.copy()
        out = pd.DataFrame()

        def safe_numeric(series, default=0.0):
            if series is None:
                return pd.Series([default] * len(df), index=df.index)
            return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default)

        out["duration"] = safe_numeric(df.get("Flow Duration"), 0.0)
        out["src_bytes"] = safe_numeric(df.get("Total Length of Fwd Packet"), 0.0)
        out["dst_bytes"] = safe_numeric(df.get("Total Length of Bwd Packet"), 0.0)
        out["src_packets"] = safe_numeric(df.get("Total Fwd Packet"), 0.0)
        out["dst_packets"] = safe_numeric(df.get("Total Bwd packets"), 0.0)

        out["src_pkt_rate"] = safe_numeric(df.get("Fwd Packets/s"), 0.0)
        out["dst_pkt_rate"] = safe_numeric(df.get("Bwd Packets/s"), 0.0)
        out["syn_count"] = safe_numeric(df.get("SYN Flag Count"), 0.0)
        out["ack_count"] = safe_numeric(df.get("ACK Flag Count"), 0.0)
        out["error_rate"] = (
            safe_numeric(df.get("RST Flag Count"), 0.0)
            + safe_numeric(df.get("FIN Flag Count"), 0.0)
        )
        out["same_service_rate"] = np.nan
        out["diff_service_rate"] = np.nan
        out["num_failed_logins"] = np.nan
        out["ttl_src"] = np.nan
        out["ttl_dst"] = np.nan

        protocol_map = {6: "tcp", 17: "udp", 1: "icmp"}
        protocol_series = df.get("Protocol")
        if protocol_series is not None:
            out["protocol"] = pd.to_numeric(protocol_series, errors="coerce").map(protocol_map).fillna("other")
        else:
            out["protocol"] = "other"

        dst_port = safe_numeric(df.get("Dst Port"), 0.0)
        out["service"] = dst_port.apply(self._classify_service)
        out["state_flag"] = np.where(
            out["syn_count"] > out["ack_count"],
            "S0",
            "SF",
        )
        out["logged_in"] = 0
        out["is_host_login"] = 0
        out["is_guest_login"] = 0

        # Map the raw attack names to the project's taxonomy while retaining the human-readable Attack Name.
        attack_map = {
            "Benign Traffic": "Normal",
            "DDoS ICMP Flood": "DDoS",
            "DDoS UDP Flood": "DDoS",
            "DoS ICMP Flood": "DoS",
            "DoS TCP Flood": "DoS",
            "DoS UDP Flood": "DoS",
            "MITM ARP Spoofing": "Unauthorized Access",
            "MQTT DDoS Publish Flood": "DDoS",
            "MQTT DoS Connect Flood": "DoS",
            "MQTT DoS Publish Flood": "DoS",
            "MQTT Malformed": "DoS",
            "Recon OS Scan": "Port Scan",
            "Recon Ping Sweep": "Port Scan",
            "Recon Port Scan": "Port Scan",
            "Recon Vulnerability Scan": "Port Scan",
        }

        attack_label_raw = df.get("Attack Name")
        if attack_label_raw is not None:
            attack_name = attack_label_raw.astype(str).str.strip()
            attack_category = attack_name.map(attack_map)
            fallback = pd.to_numeric(df.get("Label"), errors="coerce")
            attack_category = attack_category.fillna(
                fallback.map({0.0: "Normal", 1.0: "Unauthorized Access"})
            )
        else:
            fallback = pd.to_numeric(df.get("Label"), errors="coerce")
            attack_category = fallback.map({0.0: "Normal", 1.0: "Unauthorized Access"})

        out["attack_category"] = attack_category.astype(str)
        out["source_dataset"] = "CICIoT2024"
        out["year"] = Config.DATASET_YEAR_MAP["CICIoT2024"]
        return out

    def load_ciciot2025_raw_data(self, raw_dir: str | None = None) -> pd.DataFrame:
        """Loads the raw CICIoT2025 attack/benign CSV files without modifying originals."""
        dir_path = raw_dir or os.path.join(Config.RAW_DATASET_DIR, "2025")
        if not os.path.isdir(dir_path):
            raise FileNotFoundError(f"2025 source directory not found: {dir_path}")

        csv_files = []
        for candidate in [os.path.join(dir_path, "attack_data"), os.path.join(dir_path, "benign_data")]:
            if os.path.isdir(candidate):
                csv_files.extend(
                    os.path.join(candidate, file_name)
                    for file_name in sorted(os.listdir(candidate))
                    if file_name.lower().endswith(".csv")
                )
        if not csv_files:
            csv_files = sorted(
                os.path.join(dir_path, file_name)
                for file_name in os.listdir(dir_path)
                if file_name.lower().endswith(".csv")
            )
        if not csv_files:
            raise FileNotFoundError(f"No CICIoT2025 CSV files found in {dir_path}")

        frames = []
        for path in csv_files:
            try:
                df = pd.read_csv(path, low_memory=False)
                frames.append(df)
                logger.info("Loaded CICIoT2025 raw CSV: %s (%d rows)", path, len(df))
            except Exception as exc:
                logger.error("Failed to read CICIoT2025 file %s: %s", path, exc)
                raise

        combined = pd.concat(frames, ignore_index=True)
        logger.info("Combined CICIoT2025 raw data: %d rows", len(combined))
        return combined

    def map_ciciot2025(self, df: pd.DataFrame) -> pd.DataFrame:
        """Maps the CICIoT2025 raw tabular traffic CSVs onto the unified schema."""
        df = df.copy()
        out = pd.DataFrame()

        def safe_numeric(series, default=0.0):
            if series is None:
                return pd.Series([default] * len(df), index=df.index)
            return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default)

        ts_start = pd.to_numeric(df.get("timestamp_start"), errors="coerce")
        ts_end = pd.to_numeric(df.get("timestamp_end"), errors="coerce")
        duration = (ts_end - ts_start).fillna(
            pd.to_numeric(df.get("network_time-delta_avg"), errors="coerce").fillna(1.0)
        )
        out["duration"] = duration

        src_pkt_count = safe_numeric(df.get("network_packets_src_count"), 0.0)
        dst_pkt_count = safe_numeric(df.get("network_packets_dst_count"), 0.0)
        avg_payload = safe_numeric(df.get("network_payload-length_avg"), 0.0)
        out["src_bytes"] = avg_payload * src_pkt_count
        out["dst_bytes"] = avg_payload * dst_pkt_count
        out["src_packets"] = src_pkt_count
        out["dst_packets"] = dst_pkt_count

        duration_safe = out["duration"].replace(0, 1e-6)
        out["src_pkt_rate"] = src_pkt_count / duration_safe
        out["dst_pkt_rate"] = dst_pkt_count / duration_safe
        out["syn_count"] = safe_numeric(df.get("network_tcp-flags-syn_count"), 0.0)
        out["ack_count"] = safe_numeric(df.get("network_tcp-flags-ack_count"), 0.0)
        out["error_rate"] = (
            safe_numeric(df.get("network_tcp-flags-rst_count"), 0.0)
            + safe_numeric(df.get("network_tcp-flags-fin_count"), 0.0)
        )
        out["same_service_rate"] = np.nan
        out["diff_service_rate"] = np.nan
        out["num_failed_logins"] = np.nan
        out["ttl_src"] = safe_numeric(df.get("network_ttl_avg"), np.nan)
        out["ttl_dst"] = safe_numeric(df.get("network_ttl_avg"), np.nan)

        protocol_series = pd.Series(["other"] * len(df), index=df.index)
        for col in ["network_protocols_all", "network_protocols_dst", "network_protocols_src"]:
            if col not in df.columns:
                continue
            raw_protocol = df[col].astype(str).str.lower()
            protocol_series = raw_protocol.apply(
                lambda value: (
                    "tcp" if "tcp" in value
                    else "udp" if "udp" in value
                    else "icmp" if "icmp" in value
                    else "other"
                )
            )
            break
        out["protocol"] = protocol_series

        port_series = df.get("network_ports_all")
        service_series = pd.Series(["other"] * len(df), index=df.index)
        if port_series is not None:
            service_series = port_series.astype(str).str.lower().apply(
                lambda value: (
                    "http" if "80" in value
                    else "mqtt" if "1883" in value
                    else "dns" if "53" in value
                    else "ssh" if "22" in value
                    else "other"
                )
            )
        out["service"] = service_series
        out["state_flag"] = np.where(out["syn_count"] > out["ack_count"], "S0", "SF")
        out["logged_in"] = 0
        out["is_host_login"] = 0
        out["is_guest_login"] = 0

        label1 = df.get("label1").fillna("").astype(str).str.strip().str.lower()
        label2 = df.get("label2").fillna("").astype(str).str.strip().str.lower()
        label3 = df.get("label3").fillna("").astype(str).str.strip().str.lower()
        label4 = df.get("label4").fillna("").astype(str).str.strip().str.lower()
        label_full = df.get("label_full").fillna("").astype(str).str.strip().str.lower()

        combined_text = (
            label_full + " " + label1 + " " + label2 + " " + label3 + " " + label4
        ).str.replace("-", "_").str.replace(" ", "_")

        def classify_attack(text: str) -> str:
            text = str(text).lower()
            if not text or "benign" in text:
                return "Normal"
            if "ddos" in text or "distributed" in text:
                return "DDoS"
            if "dos" in text or "flood" in text:
                return "DoS"
            if "mitm" in text or "spoof" in text or "arp" in text:
                return "Unauthorized Access"
            if "scan" in text or "recon" in text or "vuln" in text:
                return "Port Scan"
            if "botnet" in text or "mirai" in text:
                return "Botnet"
            if "brute" in text or "dictionary" in text:
                return "Brute Force"
            if "xss" in text or "sql" in text or "web" in text or "injection" in text or "browser" in text:
                return "Web Attack"
            return "Unauthorized Access"

        out["attack_category"] = combined_text.apply(classify_attack)
        out["source_dataset"] = "CICIoT2025"
        out["year"] = Config.DATASET_YEAR_MAP["CICIoT2025"]
        return out

    def clean_ciciot2025_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Cleans the mapped CICIoT2025 dataset while preserving the project taxonomy."""
        report: dict = {}
        df = df.copy()

        n_before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = int(n_before - len(df))

        numeric_cols = [
            "duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets",
            "src_pkt_rate", "dst_pkt_rate", "syn_count", "ack_count", "error_rate",
            "same_service_rate", "diff_service_rate", "num_failed_logins", "ttl_src", "ttl_dst",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        for col in numeric_cols:
            if col in df.columns:
                vals = df[col].dropna()
                fill = vals.median() if not vals.empty else 0.0
                df[col] = df[col].fillna(fill)
                df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0.0)

        for col in ["protocol", "service", "state_flag"]:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str)

        if "attack_category" in df.columns:
            valid_labels = set(Config.ATTACK_CLASSES)
            original_labels = df["attack_category"].astype(str).str.strip()
            df["attack_category"] = original_labels
            invalid = ~df["attack_category"].isin(valid_labels)
            if invalid.any():
                report["rows_reassigned_to_supported_taxonomy"] = int(invalid.sum())
                df.loc[invalid, "attack_category"] = "Unauthorized Access"

        n_before_target = len(df)
        df = df.dropna(subset=["attack_category"]).reset_index(drop=True)
        report["rows_dropped_missing_target"] = int(n_before_target - len(df))

        report["rows_after_cleaning"] = int(len(df))
        report["class_distribution"] = df["attack_category"].value_counts().to_dict()
        return df, report

    def run_ciciot2025_pipeline(self, output_dir: str | None = None, artifact_dir: str | None = None):
        """Processes the CICIoT2025 dataset into a dedicated train/val/test split."""
        output_dir = output_dir or Config.PROCESSED_2025_DIR
        artifact_dir = artifact_dir or Config.PROCESSED_2025_ARTIFACTS_DIR
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(artifact_dir, exist_ok=True)

        logger.info("Starting CICIoT2025 processing pipeline. Output dir: %s", output_dir)
        raw_df = self.load_ciciot2025_raw_data()
        mapped = self.map_ciciot2025(raw_df)
        cleaned, cleaning_report = self.clean_ciciot2025_data(mapped)

        train_df, temp_df = train_test_split(
            cleaned,
            test_size=0.2,
            random_state=Config.RANDOM_STATE,
            stratify=cleaned["attack_category"],
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=Config.RANDOM_STATE,
            stratify=temp_df["attack_category"],
        )

        engineer = FeatureEngineer()
        for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
            split_df = split_df.copy()
            split_df = engineer.add_derived_features(split_df)
            if split_name == "train":
                train_df = split_df
            elif split_name == "val":
                val_df = split_df
            else:
                test_df = split_df

        feature_cols = [
            c for c in train_df.columns
            if c not in (Config.TARGET_COLUMN, "source_dataset", "year")
        ]

        for col in Config.UNIFIED_CATEGORICAL_COLUMNS:
            if col not in train_df.columns:
                continue
            encoder = LabelEncoder()
            encoder.fit(train_df[col].astype(str))
            self.label_encoders[col] = encoder
            for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
                known_values = set(encoder.classes_)
                split_df[col] = split_df[col].astype(str).apply(
                    lambda value: value if value in known_values else encoder.classes_[0]
                )
                split_df[col] = encoder.transform(split_df[col].astype(str))
                if split_name == "train":
                    train_df = split_df
                elif split_name == "val":
                    val_df = split_df
                else:
                    test_df = split_df

        self.target_encoder = LabelEncoder()
        self.target_encoder.fit(train_df[Config.TARGET_COLUMN].astype(str))
        for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
            split_df[Config.TARGET_COLUMN] = self.target_encoder.transform(split_df[Config.TARGET_COLUMN].astype(str))
            if split_name == "train":
                train_df = split_df
            elif split_name == "val":
                val_df = split_df
            else:
                test_df = split_df

        numeric_features = [
            c for c in feature_cols
            if c in train_df.columns and pd.api.types.is_numeric_dtype(train_df[c])
        ]
        self.scaler = StandardScaler()
        train_df[numeric_features] = self.scaler.fit_transform(train_df[numeric_features])
        val_df[numeric_features] = self.scaler.transform(val_df[numeric_features])
        test_df[numeric_features] = self.scaler.transform(test_df[numeric_features])

        X_train = train_df[feature_cols]
        y_train = train_df[Config.TARGET_COLUMN]
        X_val = val_df[feature_cols]
        y_val = val_df[Config.TARGET_COLUMN]
        X_test = test_df[feature_cols]
        y_test = test_df[Config.TARGET_COLUMN]

        X_train_selected = engineer.select_features(X_train, y_train, fit=True)
        X_val_selected = engineer.select_features(X_val, y_val, fit=False)
        X_test_selected = engineer.select_features(X_test, y_test, fit=False)

        train_out = X_train_selected.copy(); train_out[Config.TARGET_COLUMN] = y_train.values
        val_out = X_val_selected.copy(); val_out[Config.TARGET_COLUMN] = y_val.values
        test_out = X_test_selected.copy(); test_out[Config.TARGET_COLUMN] = y_test.values

        train_out.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        val_out.to_csv(os.path.join(output_dir, "val.csv"), index=False)
        test_out.to_csv(os.path.join(output_dir, "test.csv"), index=False)

        self.cleaning_report = cleaning_report
        self.save_artifacts(artifact_dir)
        engineer.save(artifact_dir=artifact_dir)

        summary = {
            "dataset_name": "CICIoT2025",
            "source_directory": os.path.join(Config.RAW_DATASET_DIR, "2025"),
            "output_directory": output_dir,
            "artifact_directory": artifact_dir,
            "class_distribution": {
                label: int((train_out[Config.TARGET_COLUMN].eq(label_code).sum() + val_out[Config.TARGET_COLUMN].eq(label_code).sum() + test_out[Config.TARGET_COLUMN].eq(label_code).sum()))
                for label_code, label in enumerate(self.target_encoder.classes_)
            },
            "train_rows": int(len(train_out)),
            "val_rows": int(len(val_out)),
            "test_rows": int(len(test_out)),
            "selected_feature_count": int(X_train_selected.shape[1]),
            "selected_features": engineer.selected_features_,
            "cleaning_report": cleaning_report,
        }
        with open(os.path.join(output_dir, "preprocessing_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(
            "CICIoT2025 preprocessing complete: train=%d val=%d test=%d features=%d",
            len(train_out), len(val_out), len(test_out), X_train_selected.shape[1],
        )
        return {
            "train": train_out,
            "val": val_out,
            "test": test_out,
            "selected_features": engineer.selected_features_,
            "summary": summary,
        }

    def clean_ciciot2023_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Cleans the mapped CICIoT2023 data while preserving the project taxonomy."""
        report: dict = {}
        df = df.copy()

        n_before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = int(n_before - len(df))

        numeric_cols = [
            "duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets",
            "src_pkt_rate", "dst_pkt_rate", "syn_count", "ack_count", "error_rate",
            "same_service_rate", "diff_service_rate", "num_failed_logins", "ttl_src", "ttl_dst",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        for col in numeric_cols:
            if col in df.columns:
                vals = df[col].dropna()
                fill = vals.median() if not vals.empty else 0.0
                df[col] = df[col].fillna(fill)
                df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0.0)

        categorical_cols = ["protocol", "service", "state_flag"]
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str)

        if "attack_category" in df.columns:
            valid_labels = set(Config.ATTACK_CLASSES)
            original_labels = df["attack_category"].astype(str).str.strip()
            df["attack_category"] = original_labels
            invalid = ~df["attack_category"].isin(valid_labels)
            if invalid.any():
                report["rows_reassigned_to_supported_taxonomy"] = int(invalid.sum())
                df.loc[invalid, "attack_category"] = "Unauthorized Access"

        n_before_target = len(df)
        df = df.dropna(subset=["attack_category"]).reset_index(drop=True)
        report["rows_dropped_missing_target"] = int(n_before_target - len(df))

        report["rows_after_cleaning"] = int(len(df))
        report["class_distribution"] = df["attack_category"].value_counts().to_dict()
        return df, report

    def load_ciciot2023_raw_data(self, raw_dir: str | None = None) -> dict[str, pd.DataFrame]:
        """Loads the raw 2023 train/validation/test CSVs without modifying originals."""
        dir_path = raw_dir or os.path.join(Config.RAW_DATASET_DIR, "CICIOT23")
        if not os.path.isdir(dir_path):
            raise FileNotFoundError(f"2023 source directory not found: {dir_path}")

        split_paths = {
            "train": os.path.join(dir_path, "train", "train.csv"),
            "val": os.path.join(dir_path, "validation", "validation.csv"),
            "test": os.path.join(dir_path, "test", "test.csv"),
        }
        missing = [name for name, path in split_paths.items() if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(f"Missing CICIoT2023 split file(s): {missing}")

        frames = {}
        for split_name, path in split_paths.items():
            df = pd.read_csv(path, low_memory=False)
            frames[split_name] = df
            logger.info("Loaded CICIoT2023 %s split: %s (%d rows)", split_name, path, len(df))
        return frames

    def run_ciciot2023_pipeline(self, output_dir: str | None = None, artifact_dir: str | None = None):
        """Processes the CICIoT2023 dataset into a dedicated multi-class train/val/test split."""
        output_dir = output_dir or Config.PROCESSED_2023_DIR
        artifact_dir = artifact_dir or Config.PROCESSED_2023_ARTIFACTS_DIR
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(artifact_dir, exist_ok=True)

        logger.info("Starting CICIoT2023 processing pipeline. Output dir: %s", output_dir)
        raw_splits = self.load_ciciot2023_raw_data()
        mapped = {name: self.map_ciciot2023(df) for name, df in raw_splits.items()}
        cleaned = {}
        cleaning_report = {}
        for split_name, split_df in mapped.items():
            cleaned_df, split_report = self.clean_ciciot2023_data(split_df)
            cleaned[split_name] = cleaned_df
            cleaning_report[split_name] = split_report

        train_df = cleaned["train"].copy()
        val_df = cleaned["val"].copy()
        test_df = cleaned["test"].copy()

        engineer = FeatureEngineer()
        for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
            split_df = engineer.add_derived_features(split_df)
            if split_name == "train":
                train_df = split_df
            elif split_name == "val":
                val_df = split_df
            else:
                test_df = split_df

        feature_cols = [
            c for c in train_df.columns
            if c not in (Config.TARGET_COLUMN, "source_dataset", "year")
        ]

        for col in Config.UNIFIED_CATEGORICAL_COLUMNS:
            if col not in train_df.columns:
                continue
            encoder = LabelEncoder()
            encoder.fit(train_df[col].astype(str))
            self.label_encoders[col] = encoder
            for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
                known_values = set(encoder.classes_)
                split_df[col] = split_df[col].astype(str).apply(
                    lambda value: value if value in known_values else encoder.classes_[0]
                )
                split_df[col] = encoder.transform(split_df[col].astype(str))
                if split_name == "train":
                    train_df = split_df
                elif split_name == "val":
                    val_df = split_df
                else:
                    test_df = split_df

        self.target_encoder = LabelEncoder()
        self.target_encoder.fit(train_df[Config.TARGET_COLUMN].astype(str))
        for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
            split_df[Config.TARGET_COLUMN] = self.target_encoder.transform(split_df[Config.TARGET_COLUMN].astype(str))
            if split_name == "train":
                train_df = split_df
            elif split_name == "val":
                val_df = split_df
            else:
                test_df = split_df

        numeric_features = [
            c for c in feature_cols
            if c in train_df.columns and pd.api.types.is_numeric_dtype(train_df[c])
        ]
        self.scaler = StandardScaler()
        train_df[numeric_features] = self.scaler.fit_transform(train_df[numeric_features])
        val_df[numeric_features] = self.scaler.transform(val_df[numeric_features])
        test_df[numeric_features] = self.scaler.transform(test_df[numeric_features])

        X_train = train_df[feature_cols]
        y_train = train_df[Config.TARGET_COLUMN]
        X_val = val_df[feature_cols]
        y_val = val_df[Config.TARGET_COLUMN]
        X_test = test_df[feature_cols]
        y_test = test_df[Config.TARGET_COLUMN]

        X_train_selected = engineer.select_features(X_train, y_train, fit=True)
        X_val_selected = engineer.select_features(X_val, y_val, fit=False)
        X_test_selected = engineer.select_features(X_test, y_test, fit=False)

        train_out = X_train_selected.copy(); train_out[Config.TARGET_COLUMN] = y_train.values
        val_out = X_val_selected.copy(); val_out[Config.TARGET_COLUMN] = y_val.values
        test_out = X_test_selected.copy(); test_out[Config.TARGET_COLUMN] = y_test.values

        train_out.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        val_out.to_csv(os.path.join(output_dir, "val.csv"), index=False)
        test_out.to_csv(os.path.join(output_dir, "test.csv"), index=False)

        self.cleaning_report = cleaning_report
        self.save_artifacts(artifact_dir)
        engineer.save(artifact_dir=artifact_dir)

        summary = {
            "dataset_name": "CICIoT2023",
            "source_directory": os.path.join(Config.RAW_DATASET_DIR, "CICIOT23"),
            "output_directory": output_dir,
            "artifact_directory": artifact_dir,
            "class_distribution": {
                label: int(count)
                for label, count in (train_out[Config.TARGET_COLUMN].value_counts().add(
                    val_out[Config.TARGET_COLUMN].value_counts(), fill_value=0
                ).add(test_out[Config.TARGET_COLUMN].value_counts(), fill_value=0).to_dict().items())
            },
            "train_rows": int(len(train_out)),
            "val_rows": int(len(val_out)),
            "test_rows": int(len(test_out)),
            "selected_feature_count": int(X_train_selected.shape[1]),
            "selected_features": engineer.selected_features_,
            "cleaning_report": cleaning_report,
        }
        with open(os.path.join(output_dir, "preprocessing_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(
            "CICIoT2023 preprocessing complete: train=%d val=%d test=%d features=%d",
            len(train_out), len(val_out), len(test_out), X_train_selected.shape[1],
        )
        return {
            "train": train_out,
            "val": val_out,
            "test": test_out,
            "selected_features": engineer.selected_features_,
            "summary": summary,
        }

    def run_ciciot2024_pipeline(self, output_dir: str | None = None, artifact_dir: str | None = None):
        """Processes the CICIoT2024 dataset into a dedicated train/val/test split."""
        output_dir = output_dir or Config.PROCESSED_2024_DIR
        artifact_dir = artifact_dir or Config.PROCESSED_2024_ARTIFACTS_DIR
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(artifact_dir, exist_ok=True)

        logger.info("Starting CICIoT2024 processing pipeline. Output dir: %s", output_dir)
        raw_df = self.load_ciciot2024_raw_data()
        mapped = self.map_ciciot2024(raw_df)
        cleaned, cleaning_report = self.clean_ciciot2024_data(mapped)

        train_df, temp_df = train_test_split(
            cleaned,
            test_size=0.2,
            random_state=Config.RANDOM_STATE,
            stratify=cleaned["attack_category"],
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=Config.RANDOM_STATE,
            stratify=temp_df["attack_category"],
        )

        engineer = FeatureEngineer()

        for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
            split_df = split_df.copy()
            split_df = engineer.add_derived_features(split_df)
            if split_name == "train":
                train_df = split_df
            elif split_name == "val":
                val_df = split_df
            else:
                test_df = split_df

        feature_cols = [
            c for c in train_df.columns
            if c not in (Config.TARGET_COLUMN, "source_dataset", "year")
        ]

        for col in Config.UNIFIED_CATEGORICAL_COLUMNS:
            if col not in train_df.columns:
                continue
            encoder = LabelEncoder()
            train_values = train_df[col].astype(str)
            encoder.fit(train_values)
            self.label_encoders[col] = encoder

            for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
                known_values = set(encoder.classes_)
                split_df[col] = split_df[col].astype(str).apply(
                    lambda value: value if value in known_values else encoder.classes_[0]
                )
                split_df[col] = encoder.transform(split_df[col].astype(str))
                if split_name == "train":
                    train_df = split_df
                elif split_name == "val":
                    val_df = split_df
                else:
                    test_df = split_df

        self.target_encoder = LabelEncoder()
        self.target_encoder.fit(train_df[Config.TARGET_COLUMN].astype(str))
        for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
            split_df[Config.TARGET_COLUMN] = self.target_encoder.transform(split_df[Config.TARGET_COLUMN].astype(str))
            if split_name == "train":
                train_df = split_df
            elif split_name == "val":
                val_df = split_df
            else:
                test_df = split_df

        numeric_features = [
            c for c in feature_cols
            if c in train_df.columns and pd.api.types.is_numeric_dtype(train_df[c])
        ]
        self.scaler = StandardScaler()
        train_df[numeric_features] = self.scaler.fit_transform(train_df[numeric_features])
        val_df[numeric_features] = self.scaler.transform(val_df[numeric_features])
        test_df[numeric_features] = self.scaler.transform(test_df[numeric_features])

        X_train = train_df[feature_cols]
        y_train = train_df[Config.TARGET_COLUMN]
        X_val = val_df[feature_cols]
        y_val = val_df[Config.TARGET_COLUMN]
        X_test = test_df[feature_cols]
        y_test = test_df[Config.TARGET_COLUMN]

        X_train_selected = engineer.select_features(X_train, y_train, fit=True)
        X_val_selected = engineer.select_features(X_val, y_val, fit=False)
        X_test_selected = engineer.select_features(X_test, y_test, fit=False)

        train_out = X_train_selected.copy(); train_out[Config.TARGET_COLUMN] = y_train.values
        val_out = X_val_selected.copy(); val_out[Config.TARGET_COLUMN] = y_val.values
        test_out = X_test_selected.copy(); test_out[Config.TARGET_COLUMN] = y_test.values

        train_out.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        val_out.to_csv(os.path.join(output_dir, "val.csv"), index=False)
        test_out.to_csv(os.path.join(output_dir, "test.csv"), index=False)

        self.cleaning_report = cleaning_report
        self.save_artifacts(artifact_dir)
        engineer.save(artifact_dir=artifact_dir)

        summary = {
            "dataset_name": "CICIoT2024",
            "source_directory": os.path.join(Config.RAW_DATASET_DIR, "2024"),
            "output_directory": output_dir,
            "artifact_directory": artifact_dir,
            "class_distribution": {
                label: int(count)
                for label, count in (train_out[Config.TARGET_COLUMN].value_counts().add(
                    val_out[Config.TARGET_COLUMN].value_counts(), fill_value=0
                ).add(test_out[Config.TARGET_COLUMN].value_counts(), fill_value=0).to_dict().items())
            },
            "train_rows": int(len(train_out)),
            "val_rows": int(len(val_out)),
            "test_rows": int(len(test_out)),
            "selected_feature_count": int(X_train_selected.shape[1]),
            "selected_features": engineer.selected_features_,
            "cleaning_report": cleaning_report,
        }
        with open(os.path.join(output_dir, "preprocessing_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(
            "CICIoT2024 preprocessing complete: train=%d val=%d test=%d features=%d",
            len(train_out), len(val_out), len(test_out), X_train_selected.shape[1],
        )
        return {
            "train": train_out,
            "val": val_out,
            "test": test_out,
            "selected_features": engineer.selected_features_,
            "summary": summary,
        }

    def run_ciciot2022_pipeline(self, output_dir: str | None = None, artifact_dir: str | None = None):
        """Processes the CICIoT2022 dataset into a dedicated binary train/val/test split."""
        output_dir = output_dir or Config.PROCESSED_2022_DIR
        artifact_dir = artifact_dir or Config.PROCESSED_2022_ARTIFACTS_DIR
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(artifact_dir, exist_ok=True)

        logger.info("Starting CICIoT2022 processing pipeline. Output dir: %s", output_dir)
        raw_df = self.load_ciciot2022_raw_data()
        mapped = self.map_ciciot2022(raw_df)
        cleaned, cleaning_report = self.clean_ciciot2022_data(mapped)

        # Keep the split reproducible and leakage-free: fit only on the train split.
        train_df, temp_df = train_test_split(
            cleaned,
            test_size=0.2,
            random_state=Config.RANDOM_STATE,
            stratify=cleaned["attack_category"],
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=Config.RANDOM_STATE,
            stratify=temp_df["attack_category"],
        )

        engineer = FeatureEngineer()

        for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
            split_df = split_df.copy()
            split_df = engineer.add_derived_features(split_df)
            if split_name == "train":
                train_df = split_df
            elif split_name == "val":
                val_df = split_df
            else:
                test_df = split_df

        feature_cols = [
            c for c in train_df.columns
            if c not in (Config.TARGET_COLUMN, "source_dataset", "year")
        ]

        # Fit category encoders + target encoder on train only.
        for col in Config.UNIFIED_CATEGORICAL_COLUMNS:
            if col not in train_df.columns:
                continue
            encoder = LabelEncoder()
            train_values = train_df[col].astype(str)
            encoder.fit(train_values)
            self.label_encoders[col] = encoder

            for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
                known_values = set(encoder.classes_)
                split_df[col] = split_df[col].astype(str).apply(
                    lambda value: value if value in known_values else encoder.classes_[0]
                )
                split_df[col] = encoder.transform(split_df[col].astype(str))
                if split_name == "train":
                    train_df = split_df
                elif split_name == "val":
                    val_df = split_df
                else:
                    test_df = split_df

        self.target_encoder = LabelEncoder()
        self.target_encoder.fit(train_df[Config.TARGET_COLUMN].astype(str))
        for split_name, split_df in {"train": train_df, "val": val_df, "test": test_df}.items():
            split_df[Config.TARGET_COLUMN] = self.target_encoder.transform(split_df[Config.TARGET_COLUMN].astype(str))
            if split_name == "train":
                train_df = split_df
            elif split_name == "val":
                val_df = split_df
            else:
                test_df = split_df

        numeric_features = [
            c for c in feature_cols
            if c in train_df.columns and pd.api.types.is_numeric_dtype(train_df[c])
        ]
        self.scaler = StandardScaler()
        train_df[numeric_features] = self.scaler.fit_transform(train_df[numeric_features])
        val_df[numeric_features] = self.scaler.transform(val_df[numeric_features])
        test_df[numeric_features] = self.scaler.transform(test_df[numeric_features])

        X_train = train_df[feature_cols]
        y_train = train_df[Config.TARGET_COLUMN]
        X_val = val_df[feature_cols]
        y_val = val_df[Config.TARGET_COLUMN]
        X_test = test_df[feature_cols]
        y_test = test_df[Config.TARGET_COLUMN]

        engineer = FeatureEngineer()
        X_train_selected = engineer.select_features(X_train, y_train, fit=True)
        X_val_selected = engineer.select_features(X_val, y_val, fit=False)
        X_test_selected = engineer.select_features(X_test, y_test, fit=False)

        train_out = X_train_selected.copy()
        train_out[Config.TARGET_COLUMN] = y_train.values
        val_out = X_val_selected.copy()
        val_out[Config.TARGET_COLUMN] = y_val.values
        test_out = X_test_selected.copy()
        test_out[Config.TARGET_COLUMN] = y_test.values

        train_out.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        val_out.to_csv(os.path.join(output_dir, "val.csv"), index=False)
        test_out.to_csv(os.path.join(output_dir, "test.csv"), index=False)

        self.cleaning_report = cleaning_report
        self.save_artifacts(artifact_dir)
        engineer.save(artifact_dir=artifact_dir)

        summary = {
            "dataset_name": "CICIoT2022",
            "source_directory": os.path.join(Config.RAW_DATASET_DIR, "CIC_IoT_2022"),
            "output_directory": output_dir,
            "artifact_directory": artifact_dir,
            "class_distribution": {
                "Benign": int((train_out[Config.TARGET_COLUMN].eq(0).sum() + val_out[Config.TARGET_COLUMN].eq(0).sum() + test_out[Config.TARGET_COLUMN].eq(0).sum())),
                "DoS TCP Flood": int((train_out[Config.TARGET_COLUMN].eq(1).sum() + val_out[Config.TARGET_COLUMN].eq(1).sum() + test_out[Config.TARGET_COLUMN].eq(1).sum())),
            },
            "train_rows": int(len(train_out)),
            "val_rows": int(len(val_out)),
            "test_rows": int(len(test_out)),
            "selected_feature_count": int(X_train_selected.shape[1]),
            "selected_features": engineer.selected_features_,
            "cleaning_report": cleaning_report,
        }
        with open(os.path.join(output_dir, "preprocessing_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(
            "CICIoT2022 preprocessing complete: train=%d val=%d test=%d features=%d",
            len(train_out), len(val_out), len(test_out), X_train_selected.shape[1],
        )
        return {
            "train": train_out,
            "val": val_out,
            "test": test_out,
            "selected_features": engineer.selected_features_,
            "summary": summary,
        }

    def run_full_pipeline(self):
        """
        Executes the complete Phase 2 pipeline end-to-end:
        load -> map -> merge -> clean -> engineer -> select
        -> encode -> scale -> split -> persist.

        Returns a dict with the split datasets, feature list, and
        summary statistics (also written to
        dataset/processed/preprocessing_summary.json).
        """
        started_at = datetime.now(timezone.utc)

        raw_datasets = self.load_raw_datasets()
        merged = self.merge_datasets(raw_datasets)
        cleaned = self.clean_data(merged)

        # -------- FAST MODE (optimized sampling) --------
        MAX_SAMPLES = 50000
        if len(cleaned) > MAX_SAMPLES:
            parts = []
            for _, grp in cleaned.groupby("attack_category", sort=False):
                n = max(1, int(len(grp) * MAX_SAMPLES / len(cleaned)))
                if len(grp) > n:
                    grp = grp.sample(n=n, random_state=Config.RANDOM_STATE)
                parts.append(grp)
            cleaned = pd.concat(parts, ignore_index=True)
            cleaned = cleaned.sample(frac=1, random_state=Config.RANDOM_STATE).reset_index(drop=True)
            logger.info("FAST MODE enabled: using %d sampled rows", len(cleaned))

        # Encode categorical + target BEFORE feature engineering's
        # selection step, since SelectKBest requires numeric input.
        # Derived features are computed first (on cleaned raw scale)
        # then everything is encoded/scaled together.
        engineer = FeatureEngineer()
        engineered_df = engineer.add_derived_features(cleaned)

        # Final numeric safety cleanup before sklearn processing.
        # Derived ratios/rates can produce inf/-inf on flow-based datasets.
        import numpy as np
        numeric_cols = engineered_df.select_dtypes(include=[np.number]).columns
        engineered_df[numeric_cols] = (
            engineered_df[numeric_cols]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )
        encoded_df = self.encode_categorical(engineered_df, fit=True)

        target_col = Config.TARGET_COLUMN
        # "source_dataset" and "year" are merge metadata, not genuine
        # traffic characteristics -- excluding them from the feature
        # set (consistently at both train and inference time) avoids
        # the model learning a spurious "which synthetic source did
        # this come from" shortcut instead of real attack signal.
        feature_cols = [
            c for c in encoded_df.columns
            if c not in (target_col, "source_dataset", "year")
        ]
        numeric_like_cols = encoded_df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

        scaled_df = self.scale_numeric(encoded_df, feature_cols=numeric_like_cols, fit=True)

        X_all = scaled_df[feature_cols]
        y_all = scaled_df[target_col]

        # Note: engineer.run() would re-derive features internally;
        # since derivation + encoding + scaling already happened
        # above, we call the selector directly on the final numeric
        # matrix instead of going through that convenience wrapper.
        X_selected = engineer.select_features(X_all, y_all, fit=True)
        selected_feature_cols = engineer.selected_features_

        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X_selected, y_all)

        # Persist processed splits
        os.makedirs(Config.PROCESSED_DATASET_DIR, exist_ok=True)
        for name, X_split, y_split in [
            ("train", X_train, y_train),
            ("val", X_val, y_val),
            ("test", X_test, y_test),
        ]:
            out = X_split.copy()
            out[target_col] = y_split.values
            out.to_csv(os.path.join(Config.PROCESSED_DATASET_DIR, f"{name}.csv"), index=False)

        # Persist fitted transforms
        self.save_artifacts()
        engineer.save()

        summary = {
            "started_at": started_at.isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "source_datasets": list(raw_datasets.keys()),
            "rows_merged": int(len(merged)),
            "rows_after_cleaning": int(len(cleaned)),
            "cleaning_report": self.cleaning_report,
            "total_engineered_columns": int(engineered_df.shape[1]),
            "selected_feature_count": len(selected_feature_cols),
            "selected_features": selected_feature_cols,
            "class_distribution": y_all.value_counts().to_dict() if hasattr(y_all, "value_counts") else None,
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
        }
        with open(os.path.join(Config.PROCESSED_DATASET_DIR, "preprocessing_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info("Full preprocessing pipeline complete. Summary: %s",
                    json.dumps({k: v for k, v in summary.items() if k != "cleaning_report"}, default=str))

        return {
            "X_train": X_train, "X_val": X_val, "X_test": X_test,
            "y_train": y_train, "y_val": y_val, "y_test": y_test,
            "selected_features": selected_feature_cols,
            "summary": summary,
        }


def main():
    preprocessor = DataPreprocessor()
    result = preprocessor.run_full_pipeline()
    print("\n[OK] Preprocessing pipeline complete.")
    print(f"  Train rows      : {len(result['X_train'])}")
    print(f"  Validation rows : {len(result['X_val'])}")
    print(f"  Test rows       : {len(result['X_test'])}")
    print(f"  Selected features ({len(result['selected_features'])}): {result['selected_features']}")
    print(f"  Processed files written to: {Config.PROCESSED_DATASET_DIR}")


if __name__ == "__main__":
    main()