"""
Fraud signal detection module for Medicaid Provider Fraud Detection.
Implements 6 signals for detecting potential fraud per competition requirements.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta


HOME_HEALTH_HCPCS_CODES = [
    'G0151', 'G0152', 'G0153', 'G0154', 'G0155', 'G0156', 'G0157', 'G0158', 'G0159', 'G0160', 'G0161', 'G0162',
    'G0299', 'G0300',
    'S9122', 'S9123', 'S9124',
    'T1019', 'T1020', 'T1021', 'T1022'
]

STATUTE_REFERENCES = {
    'excluded_provider': '31 U.S.C. section 3729(a)(1)(A)',
    'billing_outlier': '31 U.S.C. section 3729(a)(1)(A)',
    'rapid_escalation': '31 U.S.C. section 3729(a)(1)(A)',
    'workforce_impossibility': '31 U.S.C. section 3729(a)(1)(B)',
    'shared_official': '31 U.S.C. section 3729(a)(1)(C)',
    'geographic_implausibility': '31 U.S.C. section 3729(a)(1)(G)'
}

SEVERITY_RULES = {
    'excluded_provider': 'critical',
    'billing_outlier': lambda r: 'high' if r.get('ratio', 0) > 5 else 'medium',
    'rapid_escalation': lambda r: 'high' if r.get('peak_growth', 0) > 5 else 'medium',
    'workforce_impossibility': 'high',
    'shared_official': lambda r: 'high' if r.get('combined_total', 0) > 5000000 else 'medium',
    'geographic_implausibility': 'medium'
}


def signal_1_excluded_provider(spending_df: pd.DataFrame, leie_df: pd.DataFrame) -> List[Dict]:
    """
    Signal 1: Excluded Provider Still Billing
    
    A BILLING_PROVIDER_NPI_NUM or SERVICING_PROVIDER_NPI_NUM in the spending data 
    matches an NPI in the LEIE where EXCLDATE is before the CLAIM_FROM_MONTH 
    and REINDATE is empty or after CLAIM_FROM_MONTH.
    """
    results = []
    
    leie_df['EXCLDATE'] = pd.to_datetime(leie_df['EXCLDATE'], format='%Y%m%d', errors='coerce')
    leie_df['REINDATE'] = pd.to_datetime(leie_df['REINDATE'], format='%Y%m%d', errors='coerce')
    leie_df['NPI'] = leie_df['NPI'].astype(str).str.zfill(10)
    
    spending_df['CLAIM_FROM_MONTH'] = pd.to_datetime(spending_df['CLAIM_FROM_MONTH'])
    spending_df['BILLING_PROVIDER_NPI_NUM'] = spending_df['BILLING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    spending_df['SERVICING_PROVIDER_NPI_NUM'] = spending_df['SERVICING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    
    for _, leie_row in leie_df.iterrows():
        if pd.isna(leie_row['NPI']) or leie_row['NPI'] == '0000000000':
            continue
        if pd.isna(leie_row['EXCLDATE']):
            continue
            
        excl_date = leie_row['EXCLDATE']
        rein_date = leie_row['REINDATE']
        npi = leie_row['NPI']
        
        billing_matches = spending_df[
            (spending_df['BILLING_PROVIDER_NPI_NUM'] == npi) &
            (spending_df['CLAIM_FROM_MONTH'] >= excl_date) &
            ((pd.isna(rein_date)) | (spending_df['CLAIM_FROM_MONTH'] <= rein_date))
        ]
        
        if not billing_matches.empty:
            total_paid_after = billing_matches['TOTAL_PAID'].sum()
            results.append({
                'npi': npi,
                'signal_type': 'excluded_provider',
                'severity': 'critical',
                'evidence': {
                    'exclusion_date': excl_date.strftime('%Y-%m-%d') if pd.notna(excl_date) else None,
                    'exclusion_type': leie_row.get('EXCLTYPE', ''),
                    'exclusion_name': leie_row.get('EXCLNAME', ''),
                    'total_paid_after_exclusion': float(total_paid_after),
                    'claim_months': billing_matches['CLAIM_FROM_MONTH'].dt.strftime('%Y-%m').unique().tolist()
                },
                'estimated_overpayment_usd': float(total_paid_after)
            })
    
    return results


def signal_2_billing_outlier(spending_df: pd.DataFrame, nppes_df: pd.DataFrame) -> List[Dict]:
    """
    Signal 2: Billing Volume Outlier
    
    For each BILLING_PROVIDER_NPI_NUM, compute total TOTAL_PAID across all months.
    Join to NPPES to get Healthcare Provider Taxonomy Code_1.
    Group all providers by taxonomy code and state.
    Flag any provider whose total paid is above the 99th percentile of their taxonomy+state peer group.
    """
    results = []
    
    spending_df['BILLING_PROVIDER_NPI_NUM'] = spending_df['BILLING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    nppes_df['NPI'] = nppes_df['NPI'].astype(str).str.zfill(10)
    
    provider_totals = spending_df.groupby('BILLING_PROVIDER_NPI_NUM').agg({
        'TOTAL_PAID': 'sum',
        'TOTAL_CLAIMS': 'sum',
        'TOTAL_UNIQUE_BENEFICIARIES': 'sum'
    }).reset_index()
    
    nppes_subset = nppes_df[['NPI', 'Healthcare Provider Taxonomy Code_1', 
                              'Provider Business Practice Location Address State Name']].copy()
    
    provider_totals = provider_totals.merge(nppes_subset, 
                                             left_on='BILLING_PROVIDER_NPI_NUM', 
                                             right_on='NPI', 
                                             how='left')
    
    peer_groups = provider_totals.groupby([
        'Healthcare Provider Taxonomy Code_1',
        'Provider Business Practice Location Address State Name'
    ])
    
    for name, group in peer_groups:
        if len(group) < 10:
            continue
            
        p99 = np.percentile(group['TOTAL_PAID'], 99)
        median = group['TOTAL_PAID'].median()
        
        outliers = group[group['TOTAL_PAID'] > p99]
        
        for _, row in outliers.iterrows():
            ratio = row['TOTAL_PAID'] / median if median > 0 else 0
            severity = 'high' if ratio > 5 else 'medium'
            
            results.append({
                'npi': row['BILLING_PROVIDER_NPI_NUM'],
                'signal_type': 'billing_outlier',
                'severity': severity,
                'evidence': {
                    'total_paid': float(row['TOTAL_PAID']),
                    'peer_median': float(median),
                    'peer_99th_percentile': float(p99),
                    'ratio_to_median': float(ratio),
                    'taxonomy_code': row.get('Healthcare Provider Taxonomy Code_1', ''),
                    'state': row.get('Provider Business Practice Location Address State Name', '')
                },
                'estimated_overpayment_usd': max(0, float(row['TOTAL_PAID'] - p99))
            })
    
    return results


def signal_3_rapid_escalation(spending_df: pd.DataFrame, nppes_df: pd.DataFrame) -> List[Dict]:
    """
    Signal 3: Rapid Billing Escalation (New Entity)
    
    For providers enumerated within 24 months before their first CLAIM_FROM_MONTH:
    compute month-over-month TOTAL_PAID growth rate for their first 12 months of billing.
    Flag if any rolling 3-month average growth rate exceeds 200%.
    """
    results = []
    
    spending_df['CLAIM_FROM_MONTH'] = pd.to_datetime(spending_df['CLAIM_FROM_MONTH'])
    spending_df['BILLING_PROVIDER_NPI_NUM'] = spending_df['BILLING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    nppes_df['NPI'] = nppes_df['NPI'].astype(str).str.zfill(10)
    nppes_df['Provider Enumeration Date'] = pd.to_datetime(nppes_df['Provider Enumeration Date'], errors='coerce')
    
    nppes_subset = nppes_df[['NPI', 'Provider Enumeration Date']].copy()
    
    monthly_billing = spending_df.groupby([
        'BILLING_PROVIDER_NPI_NUM',
        spending_df['CLAIM_FROM_MONTH'].dt.to_period('M')
    ]).agg({'TOTAL_PAID': 'sum'}).reset_index()
    
    monthly_billing.columns = ['NPI', 'month', 'total_paid']
    monthly_billing['month'] = monthly_billing['month'].astype(str)
    monthly_billing = monthly_billing.sort_values(['NPI', 'month'])
    
    first_billing = monthly_billing.groupby('NPI')['month'].min().reset_index()
    first_billing.columns = ['NPI', 'first_billing_month']
    first_billing['first_billing_month'] = pd.to_datetime(first_billing['first_billing_month'])
    
    first_billing = first_billing.merge(nppes_subset, on='NPI', how='left')
    
    new_providers = first_billing[
        (first_billing['Provider Enumeration Date'].notna()) &
        (first_billing['Provider Enumeration Date'] >= 
         first_billing['first_billing_month'] - pd.DateOffset(months=24))
    ]['NPI'].unique()
    
    for npi in new_providers:
        provider_data = monthly_billing[monthly_billing['NPI'] == npi].head(12)
        
        if len(provider_data) < 3:
            continue
            
        provider_data['growth_rate'] = provider_data['total_paid'].pct_change() + 1
        provider_data['rolling_3m_growth'] = provider_data['growth_rate'].rolling(3).mean()
        
        rapid_growth = provider_data[provider_data['rolling_3m_growth'] > 3.0]
        
        if not rapid_growth.empty:
            peak_growth = rapid_growth['rolling_3m_growth'].max()
            severity = 'high' if peak_growth > 5 else 'medium'
            
            total_paid_growth_months = rapid_growth['total_paid'].sum()
            
            results.append({
                'npi': npi,
                'signal_type': 'rapid_escalation',
                'severity': severity,
                'evidence': {
                    'enumeration_date': str(first_billing[first_billing['NPI'] == npi]['Provider Enumeration Date'].values[0])[:10],
                    'first_billing_month': str(first_billing[first_billing['NPI'] == npi]['first_billing_month'].values[0])[:10],
                    'monthly_paid_first_12': provider_data['total_paid'].tolist(),
                    'peak_3month_growth_rate': float(peak_growth)
                },
                'estimated_overpayment_usd': float(total_paid_growth_months)
            })
    
    return results


def signal_4_workforce_impossibility(spending_df: pd.DataFrame, nppes_df: pd.DataFrame) -> List[Dict]:
    """
    Signal 4: Workforce Impossibility
    
    For each BILLING_PROVIDER_NPI_NUM where NPPES Entity Type Code = 2 (organization):
    compute max TOTAL_CLAIMS in any single month.
    Divide by 22 (working days) then by 8 (hours).
    If the implied claims-per-hour exceeds 6, flag the provider.
    """
    results = []
    
    spending_df['BILLING_PROVIDER_NPI_NUM'] = spending_df['BILLING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    nppes_df['NPI'] = nppes_df['NPI'].astype(str).str.zfill(10)
    
    org_npis = nppes_df[nppes_df['Entity Type Code'] == '2']['NPI'].unique()
    
    monthly_claims = spending_df[
        spending_df['BILLING_PROVIDER_NPI_NUM'].isin(org_npis)
    ].groupby(['BILLING_PROVIDER_NPI_NUM', 'CLAIM_FROM_MONTH']).agg({
        'TOTAL_CLAIMS': 'sum',
        'TOTAL_PAID': 'sum'
    }).reset_index()
    
    for npi in org_npis:
        provider_data = monthly_claims[monthly_claims['BILLING_PROVIDER_NPI_NUM'] == npi]
        
        if provider_data.empty:
            continue
            
        peak_row = provider_data.loc[provider_data['TOTAL_CLAIMS'].idxmax()]
        peak_claims = peak_row['TOTAL_CLAIMS']
        peak_month = peak_row['CLAIM_FROM_MONTH']
        peak_paid = peak_row['TOTAL_PAID']
        
        claims_per_hour = peak_claims / 22 / 8
        
        if claims_per_hour > 6:
            max_reasonable_claims = 6 * 8 * 22
            avg_claim_value = peak_paid / peak_claims if peak_claims > 0 else 0
            overpayment = max(0, (peak_claims - max_reasonable_claims) * avg_claim_value)
            
            results.append({
                'npi': npi,
                'signal_type': 'workforce_impossibility',
                'severity': 'high',
                'evidence': {
                    'peak_month': str(peak_month)[:10] if pd.notna(peak_month) else None,
                    'peak_claims': int(peak_claims),
                    'implied_claims_per_hour': float(claims_per_hour),
                    'threshold': 6.0,
                    'total_paid_peak_month': float(peak_paid)
                },
                'estimated_overpayment_usd': float(overpayment)
            })
    
    return results


def signal_5_shared_official(spending_df: pd.DataFrame, nppes_df: pd.DataFrame) -> List[Dict]:
    """
    Signal 5: Shared Authorized Official Across Multiple NPIs
    
    From NPPES, group all NPIs by (Authorized Official Last Name + Authorized Official First Name).
    For any authorized official controlling 5 or more NPIs:
    sum TOTAL_PAID across all those NPIs from the spending data.
    Flag if the combined total exceeds $1,000,000.
    """
    results = []
    
    spending_df['BILLING_PROVIDER_NPI_NUM'] = spending_df['BILLING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    nppes_df['NPI'] = nppes_df['NPI'].astype(str).str.zfill(10)
    
    org_npis = nppes_df[
        (nppes_df['Entity Type Code'] == '2') &
        (nppes_df['Authorized Official Last Name'].notna()) &
        (nppes_df['Authorized Official First Name'].notna())
    ][['NPI', 'Authorized Official Last Name', 'Authorized Official First Name']].copy()
    
    org_npis['official_key'] = (
        org_npis['Authorized Official Last Name'].str.upper().str.strip() + '|' +
        org_npis['Authorized Official First Name'].str.upper().str.strip()
    )
    
    official_groups = org_npis.groupby('official_key')['NPI'].apply(list).reset_index()
    official_groups.columns = ['official_key', 'npis']
    
    for _, row in official_groups.iterrows():
        npis = row['npis']
        
        if len(npis) < 5:
            continue
            
        combined_billing = spending_df[
            spending_df['BILLING_PROVIDER_NPI_NUM'].isin(npis)
        ]['TOTAL_PAID'].sum()
        
        if combined_billing > 1000000:
            official_name = row['official_key'].replace('|', ', ')
            severity = 'high' if combined_billing > 5000000 else 'medium'
            
            npi_totals = spending_df[
                spending_df['BILLING_PROVIDER_NPI_NUM'].isin(npis)
            ].groupby('BILLING_PROVIDER_NPI_NUM')['TOTAL_PAID'].sum().to_dict()
            
            results.append({
                'npi': npis[0],
                'signal_type': 'shared_official',
                'severity': severity,
                'evidence': {
                    'authorized_official_name': official_name,
                    'controlled_npis': npis,
                    'total_paid_per_npi': {k: float(v) for k, v in npi_totals.items()},
                    'combined_total_paid': float(combined_billing)
                },
                'estimated_overpayment_usd': 0.0
            })
    
    return results


def signal_6_geographic_implausibility(spending_df: pd.DataFrame, nppes_df: pd.DataFrame) -> List[Dict]:
    """
    Signal 6: Geographic Implausibility
    
    For each BILLING_PROVIDER_NPI_NUM, get their state from NPPES.
    Check if they have TOTAL_CLAIMS > 100 in any single month for HCPCS codes 
    in the home health range (G0151-G0162, G0299-G0300, S9122-S9124, T1019-T1022).
    If so, compute their TOTAL_UNIQUE_BENEFICIARIES / TOTAL_CLAIMS ratio for those codes.
    Flag if ratio is below 0.1 (fewer than 1 unique patient per 10 claims).
    """
    results = []
    
    spending_df['BILLING_PROVIDER_NPI_NUM'] = spending_df['BILLING_PROVIDER_NPI_NUM'].astype(str).str.zfill(10)
    nppes_df['NPI'] = nppes_df['NPI'].astype(str).str.zfill(10)
    
    home_health = spending_df[
        spending_df['HCPCS_CODE'].isin(HOME_HEALTH_HCPCS_CODES)
    ].copy()
    
    if home_health.empty:
        return results
    
    nppes_subset = nppes_df[['NPI', 'Provider Business Practice Location Address State Name']].copy()
    
    monthly_hh = home_health.groupby([
        'BILLING_PROVIDER_NPI_NUM',
        'CLAIM_FROM_MONTH'
    ]).agg({
        'TOTAL_CLAIMS': 'sum',
        'TOTAL_UNIQUE_BENEFICIARIES': 'sum',
        'HCPCS_CODE': lambda x: list(x.unique())
    }).reset_index()
    
    monthly_hh = monthly_hh.merge(nppes_subset, 
                                   left_on='BILLING_PROVIDER_NPI_NUM', 
                                   right_on='NPI', 
                                   how='left')
    
    flagged = monthly_hh[
        (monthly_hh['TOTAL_CLAIMS'] > 100) &
        (monthly_hh['TOTAL_UNIQUE_BENEFICIARIES'] / monthly_hh['TOTAL_CLAIMS'] < 0.1)
    ]
    
    for _, row in flagged.iterrows():
        ratio = row['TOTAL_UNIQUE_BENEFICIARIES'] / row['TOTAL_CLAIMS']
        
        results.append({
            'npi': row['BILLING_PROVIDER_NPI_NUM'],
            'signal_type': 'geographic_implausibility',
            'severity': 'medium',
            'evidence': {
                'state': row.get('Provider Business Practice Location Address State Name', ''),
                'flagged_hcpcs_codes': row['HCPCS_CODE'],
                'month': str(row['CLAIM_FROM_MONTH'])[:10] if pd.notna(row['CLAIM_FROM_MONTH']) else None,
                'claims_count': int(row['TOTAL_CLAIMS']),
                'unique_beneficiaries': int(row['TOTAL_UNIQUE_BENEFICIARIES']),
                'ratio': float(ratio)
            },
            'estimated_overpayment_usd': 0.0
        })
    
    return results


def run_all_signals(spending_df: pd.DataFrame, 
                    leie_df: pd.DataFrame, 
                    nppes_df: pd.DataFrame) -> List[Dict]:
    """
    Run all fraud detection signals and combine results.
    """
    all_results = []
    
    print("Running Signal 1: Excluded Provider...")
    s1 = signal_1_excluded_provider(spending_df, leie_df)
    all_results.extend(s1)
    print(f"  Found {len(s1)} flags")
    
    print("Running Signal 2: Billing Outlier...")
    s2 = signal_2_billing_outlier(spending_df, nppes_df)
    all_results.extend(s2)
    print(f"  Found {len(s2)} flags")
    
    print("Running Signal 3: Rapid Escalation...")
    s3 = signal_3_rapid_escalation(spending_df, nppes_df)
    all_results.extend(s3)
    print(f"  Found {len(s3)} flags")
    
    print("Running Signal 4: Workforce Impossibility...")
    s4 = signal_4_workforce_impossibility(spending_df, nppes_df)
    all_results.extend(s4)
    print(f"  Found {len(s4)} flags")
    
    print("Running Signal 5: Shared Official...")
    s5 = signal_5_shared_official(spending_df, nppes_df)
    all_results.extend(s5)
    print(f"  Found {len(s5)} flags")
    
    print("Running Signal 6: Geographic Implausibility...")
    s6 = signal_6_geographic_implausibility(spending_df, nppes_df)
    all_results.extend(s6)
    print(f"  Found {len(s6)} flags")
    
    return all_results
