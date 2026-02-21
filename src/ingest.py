"""
Data ingestion module for Medicaid Provider Fraud Detection.
Handles loading and joining of spending, LEIE, and NPPES data.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
import requests
from tqdm import tqdm
import zipfile
import io


DATA_DIR = os.environ.get("DATA_DIR", "./data")
SPENDING_FILE = os.path.join(DATA_DIR, "medicaid-provider-spending.parquet")
LEIE_FILE = os.path.join(DATA_DIR, "UPDATED.csv")
NPPES_FILE = os.path.join(DATA_DIR, "npidata_pfile_20050523-20260208.csv")


def download_file(url: str, dest_path: str, chunk_size: int = 8192) -> None:
    """Download a file with progress bar."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(dest_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=os.path.basename(dest_path)) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                f.write(chunk)
                pbar.update(len(chunk))


def download_all_data() -> None:
    """Download all required datasets."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    if not os.path.exists(SPENDING_FILE):
        print("Downloading Medicaid spending data...")
        download_file(
            "https://stopendataprod.blob.core.windows.net/datasets/medicaid-provider-spending/2026-02-09/medicaid-provider-spending.parquet",
            SPENDING_FILE
        )
    
    if not os.path.exists(LEIE_FILE):
        print("Downloading LEIE exclusion list...")
        download_file(
            "https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv",
            LEIE_FILE
        )
    
    if not os.path.exists(NPPES_FILE):
        print("Downloading NPPES registry...")
        zip_path = os.path.join(DATA_DIR, "nppes.zip")
        download_file(
            "https://download.cms.gov/nppes/NPPES_Data_Dissemination_February_2026_V2.zip",
            zip_path
        )
        with zipfile.ZipFile(zip_path, 'r') as z:
            for name in z.namelist():
                if name.endswith('.csv') and 'npidata' in name.lower():
                    with z.open(name) as zf:
                        with open(NPPES_FILE, 'wb') as f:
                            f.write(zf.read())
                    break


def load_spending_data(use_gpu: bool = False) -> pd.DataFrame:
    """Load Medicaid spending parquet data."""
    if use_gpu:
        try:
            import cudf
            df = cudf.read_parquet(SPENDING_FILE)
            return df.to_pandas()
        except ImportError:
            pass
    
    df = pd.read_parquet(SPENDING_FILE)
    
    df['CLAIM_FROM_MONTH'] = pd.to_datetime(df['CLAIM_FROM_MONTH'])
    df['BILLING_PROVIDER_NPI_NUM'] = df['BILLING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    df['SERVICING_PROVIDER_NPI_NUM'] = df['SERVICING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    
    return df


def load_leie_data() -> pd.DataFrame:
    """Load LEIE exclusion list."""
    df = pd.read_csv(LEIE_FILE, dtype=str, low_memory=False)
    
    df['NPI'] = df['NPI'].astype(str).str.zfill(10)
    df['EXCLDATE'] = pd.to_datetime(df['EXCLDATE'], format='%Y%m%d', errors='coerce')
    df['REINDATE'] = pd.to_datetime(df['REINDATE'], format='%Y%m%d', errors='coerce')
    
    return df


def load_nppes_data() -> pd.DataFrame:
    """Load NPPES NPI registry with required columns."""
    required_cols = [
        'NPI',
        'Entity Type Code',
        'Provider Organization Name (Legal Business Name)',
        'Provider Last Name (Legal Name)',
        'Provider First Name',
        'Provider Business Practice Location Address State Name',
        'Provider Business Practice Location Address Postal Code',
        'Healthcare Provider Taxonomy Code_1',
        'Provider Enumeration Date',
        'Authorized Official Last Name',
        'Authorized Official First Name'
    ]
    
    df = pd.read_csv(NPPES_FILE, usecols=required_cols, dtype=str, low_memory=False)
    
    df['NPI'] = df['NPI'].astype(str).str.zfill(10)
    df['Provider Enumeration Date'] = pd.to_datetime(df['Provider Enumeration Date'], errors='coerce')
    
    return df


def get_all_npi_from_spending(spending_df: pd.DataFrame) -> set:
    """Extract all unique NPIs from spending data."""
    billing_npis = set(spending_df['BILLING_PROVIDER_NPI_NUM'].dropna().unique())
    servicing_npis = set(spending_df['SERVICING_PROVIDER_NPI_NUM'].dropna().unique())
    return billing_npis | servicing_npis


def join_spending_with_nppes(spending_df: pd.DataFrame, nppes_df: pd.DataFrame) -> pd.DataFrame:
    """Join spending data with NPPES provider info."""
    nppes_subset = nppes_df[['NPI', 'Entity Type Code', 
                              'Provider Organization Name (Legal Business Name)',
                              'Provider Last Name (Legal Name)', 'Provider First Name',
                              'Provider Business Practice Location Address State Name',
                              'Healthcare Provider Taxonomy Code_1',
                              'Provider Enumeration Date']].copy()
    
    nppes_subset.columns = ['NPI', 'entity_type', 'provider_org_name', 
                            'provider_last_name', 'provider_first_name',
                            'state', 'taxonomy_code', 'enumeration_date']
    
    billing_agg = spending_df.groupby('BILLING_PROVIDER_NPI_NUM').agg({
        'TOTAL_PAID': 'sum',
        'TOTAL_CLAIMS': 'sum',
        'TOTAL_UNIQUE_BENEFICIARIES': 'sum'
    }).reset_index()
    
    billing_agg.columns = ['NPI', 'total_paid', 'total_claims', 'total_beneficiaries']
    
    return billing_agg.merge(nppes_subset, on='NPI', how='left')


class DataLoader:
    """Main data loader class."""
    
    def __init__(self, data_dir: str = DATA_DIR, use_gpu: bool = False):
        self.data_dir = data_dir
        self.use_gpu = use_gpu
        self._spending: Optional[pd.DataFrame] = None
        self._leie: Optional[pd.DataFrame] = None
        self._nppes: Optional[pd.DataFrame] = None
    
    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Load all datasets."""
        return {
            'spending': self.spending,
            'leie': self.leie,
            'nppes': self.nppes
        }
    
    @property
    def spending(self) -> pd.DataFrame:
        if self._spending is None:
            self._spending = load_spending_data(self.use_gpu)
        return self._spending
    
    @property
    def leie(self) -> pd.DataFrame:
        if self._leie is None:
            self._leie = load_leie_data()
        return self._leie
    
    @property
    def nppes(self) -> pd.DataFrame:
        if self._nppes is None:
            self._nppes = load_nppes_data()
        return self._nppes
