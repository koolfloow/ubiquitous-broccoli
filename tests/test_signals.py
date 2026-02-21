"""
Unit tests for Medicaid Provider Fraud Detection Engine.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from signals import (
    signal_1_leie_exclusion,
    signal_2_high_billing_percentile,
    signal_3_rapid_billing_growth,
    signal_4_unusual_service_patterns,
    signal_5_unauthorized_official,
    signal_6_home_health_overbilling,
    run_all_signals
)


@pytest.fixture
def sample_spending_df():
    """Create sample spending data for testing."""
    np.random.seed(42)
    n = 1000
    
    dates = pd.date_range('2024-01-01', '2025-01-01', freq='M')
    
    data = []
    for i in range(n):
        for date in dates:
            data.append({
                'CLAIM_FROM_MONTH': date,
                'BILLING_PROVIDER_NPI_NUM': f'{1000000000 + i % 100:010d}',
                'SERVICING_PROVIDER_NPI_NUM': f'{2000000000 + i % 50:010d}',
                'TOTAL_PAID': np.random.uniform(100, 10000),
                'TOTAL_CLAIMS': np.random.randint(10, 200),
                'TOTAL_UNIQUE_BENEFICIARIES': np.random.randint(5, 50),
                'PROCEDURE_CODE': f'PROC{np.random.randint(1, 20):03d}',
                'TAXONOMY_CODE': np.random.choice(['251E00000X', '1234567890', '0000000000'])
            })
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_leie_df():
    """Create sample LEIE data for testing."""
    return pd.DataFrame({
        'NPI': ['1000000001', '1000000002', '1000000003', '9999999999'],
        'EXCLDATE': [20200101, 20230101, 20240101, 20200101],
        'REINDATE': [None, None, None, 20230101],
        'EXCLTYPE': ['1128a1', '1128b4', '1128a2', '1128a1'],
        'EXCLNAME': ['EXCL1', 'EXCL2', 'EXCL3', 'EXCL4']
    })


@pytest.fixture
def sample_nppes_df():
    """Create sample NPPES data for testing."""
    return pd.DataFrame({
        'NPI': ['1000000001', '1000000002', '1000000010', '1000000020'],
        'Entity Type Code': ['1', '1', '2', '2'],
        'Provider Organization Name (Legal Business Name)': [None, None, 'ORG1', 'ORG2'],
        'Provider Last Name (Legal Name)': ['Smith', 'Jones', None, None],
        'Provider First Name': ['John', 'Jane', None, None],
        'Provider Business Practice Location Address State Name': ['CA', 'NY', 'TX', 'FL'],
        'Provider Business Practice Location Address Postal Code': ['90210', '10001', '75001', '33101'],
        'Healthcare Provider Taxonomy Code_1': ['1234567890', '0987654321', '251E00000X', '251E00000X'],
        'Provider Enumeration Date': ['2020-01-01', '2021-01-01', '2022-01-01', '2023-01-01'],
        'Authorized Official Last Name': [None, None, 'Admin', None],
        'Authorized Official First Name': [None, None, 'Bob', None]
    })


class TestSignal1LEIEExclusion:
    """Tests for Signal 1: LEIE Exclusion."""
    
    def test_detects_excluded_providers(self, sample_spending_df, sample_leie_df):
        """Should detect providers on the LEIE exclusion list."""
        results = signal_1_leie_exclusion(sample_spending_df, sample_leie_df)
        
        assert not results.empty
        assert 'signal_type' in results.columns
        assert 'NPI' in results.columns
    
    def test_handles_empty_data(self):
        """Should handle empty input gracefully."""
        empty_spending = pd.DataFrame(columns=['BILLING_PROVIDER_NPI_NUM', 'SERVICING_PROVIDER_NPI_NUM'])
        empty_leie = pd.DataFrame(columns=['NPI', 'EXCLDATE', 'REINDATE'])
        
        results = signal_1_leie_exclusion(empty_spending, empty_leie)
        assert results.empty


class TestSignal2HighBillingPercentile:
    """Tests for Signal 2: High Billing Percentile."""
    
    def test_identifies_top_billers(self, sample_spending_df):
        """Should identify providers in top billing percentile."""
        results = signal_2_high_billing_percentile(sample_spending_df, percentile_threshold=99)
        
        assert not results.empty
        assert 'signal_type' in results.columns
        assert 'TOTAL_PAID' in results.columns
    
    def test_respects_min_claims_threshold(self):
        """Should filter out providers with too few claims."""
        low_claims_df = pd.DataFrame({
            'BILLING_PROVIDER_NPI_NUM': ['1234567890'] * 50,
            'TOTAL_PAID': [100000] * 50,
            'TOTAL_CLAIMS': [5] * 50,
            'TOTAL_UNIQUE_BENEFICIARIES': [2] * 50
        })
        
        results = signal_2_high_billing_percentile(low_claims_df, min_claims=100)
        assert results.empty


class TestSignal3RapidBillingGrowth:
    """Tests for Signal 3: Rapid Billing Growth."""
    
    def test_detects_growth_anomalies(self, sample_spending_df):
        """Should detect providers with rapid billing growth."""
        results = signal_3_rapid_billing_growth(sample_spending_df)
        
        assert 'signal_type' in results.columns
        assert 'growth_rate' in results.columns
    
    def test_handles_single_month_data(self):
        """Should handle data with only one month."""
        single_month = pd.DataFrame({
            'BILLING_PROVIDER_NPI_NUM': ['1234567890'] * 10,
            'CLAIM_FROM_MONTH': [datetime(2024, 1, 1)] * 10,
            'TOTAL_PAID': [1000] * 10,
            'TOTAL_CLAIMS': [100] * 10
        })
        
        results = signal_3_rapid_billing_growth(single_month)
        assert results.empty


class TestSignal4UnusualServicePatterns:
    """Tests for Signal 4: Unusual Service Patterns."""
    
    def test_detects_anomalous_patterns(self, sample_spending_df):
        """Should detect unusual service patterns."""
        results = signal_4_unusual_service_patterns(sample_spending_df)
        
        assert 'signal_type' in results.columns
        assert 'anomaly_type' in results.columns
    
    def test_handles_missing_procedure_codes(self):
        """Should handle missing procedure code column."""
        no_proc_df = pd.DataFrame({
            'BILLING_PROVIDER_NPI_NUM': ['1234567890'],
            'TOTAL_PAID': [1000],
            'TOTAL_CLAIMS': [100]
        })
        
        results = signal_4_unusual_service_patterns(no_proc_df)
        assert results.empty


class TestSignal5UnauthorizedOfficial:
    """Tests for Signal 5: Unauthorized Official."""
    
    def test_detects_missing_authorized_official(self, sample_spending_df, sample_nppes_df):
        """Should detect organizations without authorized officials."""
        results = signal_5_unauthorized_official(sample_spending_df, sample_nppes_df)
        
        assert 'signal_type' in results.columns


class TestSignal6HomeHealthOverbilling:
    """Tests for Signal 6: Home Health Overbilling."""
    
    def test_detects_home_health_anomalies(self, sample_spending_df):
        """Should detect home health overbilling patterns."""
        results = signal_6_home_health_overbilling(sample_spending_df)
        
        assert 'signal_type' in results.columns
    
    def test_handles_no_home_health_data(self):
        """Should handle data with no home health providers."""
        no_hh_df = pd.DataFrame({
            'BILLING_PROVIDER_NPI_NUM': ['1234567890'],
            'TAXONOMY_CODE': ['0000000000'],
            'TOTAL_PAID': [1000],
            'TOTAL_CLAIMS': [100],
            'TOTAL_UNIQUE_BENEFICIARIES': [10]
        })
        
        results = signal_6_home_health_overbilling(no_hh_df)
        assert results.empty


class TestRunAllSignals:
    """Tests for the main signal runner."""
    
    def test_runs_all_signals(self, sample_spending_df, sample_leie_df, sample_nppes_df):
        """Should run all signals and return combined results."""
        results = run_all_signals(sample_spending_df, sample_leie_df, sample_nppes_df)
        
        assert isinstance(results, pd.DataFrame)
        assert 'NPI' in results.columns
        assert 'signal_type' in results.columns
    
    def test_handles_empty_data(self):
        """Should handle empty input data gracefully."""
        empty_spending = pd.DataFrame()
        empty_leie = pd.DataFrame()
        empty_nppes = pd.DataFrame()
        
        results = run_all_signals(empty_spending, empty_leie, empty_nppes)
        assert isinstance(results, pd.DataFrame)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
