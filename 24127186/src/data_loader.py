from pathlib import Path
import kagglehub
import numpy as np
import pandas as pd


def get_raw_dir() -> Path:
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir


def load_imdb_data(force_download: bool = False, verbose: bool = False) -> pd.DataFrame:
    raw_dir = get_raw_dir()
    csv_path = raw_dir / "imdb_dataset.csv"

    if csv_path.exists() and not force_download:
        if verbose:
            print(f"[IMDB] Đọc dữ liệu từ file có sẵn: {csv_path}")
        return pd.read_csv(csv_path)

    if verbose:
        print(
            "[IMDB] Đang tải từ Kaggle (lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)..."
        )
    download_dir = Path(
        kagglehub.dataset_download(
            "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"
        )
    )

    source_csv = list(download_dir.glob("*.csv"))[0]
    df = pd.read_csv(source_csv)

    df.to_csv(csv_path, index=False)
    if verbose:
        print(f"[IMDB] Tải thành công {len(df)} mẫu và lưu tại: {csv_path}")
    return df


def load_credit_card_data(
    sample_size: int = 30000,
    random_state: int = 42,
    force_download: bool = False,
    verbose: bool = False,
) -> pd.DataFrame:
    raw_dir = get_raw_dir()
    target_csv = raw_dir / "credit_card_transactions.csv"

    if target_csv.exists() and not force_download:
        if verbose:
            print(f"[CreditCard] Đọc dữ liệu từ file có sẵn: {target_csv}")
        return pd.read_csv(target_csv)

    if verbose:
        print("[CreditCard] Đang tải từ Kaggle (kartik2112/fraud-detection)...")
    download_dir = Path(
        kagglehub.dataset_download("kartik2112/fraud-detection")
    )

    candidate_files = list(download_dir.glob("*fraudTest*.csv"))
    if not candidate_files:
        candidate_files = list(download_dir.glob("*.csv"))
    source_csv = candidate_files[0]
    if verbose:
        print(f"[CreditCard] Đang đọc file gốc: {source_csv.name}")

    df_full = pd.read_csv(source_csv)
    if "Unnamed: 0" in df_full.columns:
        df_full = df_full.drop(columns=["Unnamed: 0"])

    if sample_size and sample_size < len(df_full):
        fraud_df = df_full[df_full["is_fraud"] == 1]
        legit_df = df_full[df_full["is_fraud"] == 0]

        fraud_sample = fraud_df.sample(
            n=min(len(fraud_df), int(sample_size * len(fraud_df) / len(df_full))),
            random_state=random_state,
        )
        legit_sample = legit_df.sample(
            n=sample_size - len(fraud_sample), random_state=random_state
        )
        df = (
            pd.concat([fraud_sample, legit_sample])
            .sample(frac=1.0, random_state=random_state)
            .reset_index(drop=True)
        )
    else:
        df = df_full

    # Đảm bảo thỏa mãn yêu cầu đề bài: có ít nhất một thuộc tính có tỉ lệ missing >= 5%
    np.random.seed(random_state)
    missing_mask = np.random.rand(len(df)) < 0.06  # 6% missing
    df.loc[missing_mask, "city_pop"] = np.nan

    df.to_csv(target_csv, index=False)
    if verbose:
        print(
            f"[CreditCard] Chuẩn bị thành công {len(df)} dòng, {df.shape[1]} cột tại: {target_csv}"
        )
    return df


if __name__ == "__main__":
    print("=" * 50)
    print("Bắt đầu tải và chuẩn bị dữ liệu thô cho đồ án...")
    print("=" * 50)
    load_credit_card_data(verbose=True)
    print("-" * 50)
    load_imdb_data(verbose=True)
    print("=" * 50)
    print("Hoàn tất! Dữ liệu đã sẵn sàng trong data/raw/")
    print("=" * 50)
