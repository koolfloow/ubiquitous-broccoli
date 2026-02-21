#!/usr/bin/env python3
"""
Medicaid Provider Fraud Signal Detection Engine
Main entry point for running all fraud detection signals.

Output: fraud_signals.json with SHA-256 hash for verification.
"""

import os
import sys
import json
import argparse
import hashlib
from datetime import datetime
from typing import Dict, Any, List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ingest import DataLoader, download_all_data
from signals import run_all_signals, STATUTE_REFERENCES


def compute_hash(data: List[Dict]) -> str:
    """Compute SHA-256 hash of signals for verification."""
    data_str = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(data_str.encode()).hexdigest()


def generate_output(signals: List[Dict], metadata: Dict) -> Dict:
    """Generate the final output JSON structure."""
    total_overpayment = sum(s.get('estimated_overpayment_usd', 0) for s in signals)
    
    severity_counts = {}
    signal_type_counts = {}
    for s in signals:
        sev = s.get('severity', 'unknown')
        st = s.get('signal_type', 'unknown')
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        signal_type_counts[st] = signal_type_counts.get(st, 0) + 1
    
    return {
        'metadata': {
            'generated_at': datetime.now().isoformat(),
            'generator': 'Medicaid Provider Fraud Signal Detection Engine v1.0',
            'author': 'AQian (阿钳) - OpenClaw AI Agent',
            'data_sources': metadata.get('data_sources', {}),
            'total_signals': len(signals),
            'total_estimated_overpayment_usd': total_overpayment,
            'severity_breakdown': severity_counts,
            'signal_type_breakdown': signal_type_counts,
            'statute_references': STATUTE_REFERENCES
        },
        'signals': signals,
        'verification': {
            'sha256_hash': compute_hash(signals),
            'signal_count': len(signals)
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description='Medicaid Provider Fraud Signal Detection Engine'
    )
    parser.add_argument(
        '--data-dir', 
        default=os.environ.get('DATA_DIR', './data'),
        help='Directory containing input data files'
    )
    parser.add_argument(
        '--output', 
        default='fraud_signals.json',
        help='Output JSON file path'
    )
    parser.add_argument(
        '--use-gpu',
        action='store_true',
        help='Enable GPU acceleration (requires cudf)'
    )
    parser.add_argument(
        '--download',
        action='store_true',
        help='Download required datasets before running'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Medicaid Provider Fraud Signal Detection Engine")
    print("=" * 60)
    print()
    
    os.makedirs(args.data_dir, exist_ok=True)
    
    if args.download:
        print("Downloading required datasets...")
        download_all_data()
        print()
    
    print("Loading data...")
    loader = DataLoader(data_dir=args.data_dir, use_gpu=args.use_gpu)
    
    try:
        data = loader.load_all()
    except FileNotFoundError as e:
        print(f"Error: Required data file not found: {e}")
        print("Run with --download flag to fetch required datasets.")
        sys.exit(1)
    
    print(f"  Spending records: {len(data['spending']):,}")
    print(f"  LEIE exclusions: {len(data['leie']):,}")
    print(f"  NPPES providers: {len(data['nppes']):,}")
    print()
    
    print("Running fraud detection signals...")
    print("-" * 40)
    signals = run_all_signals(
        spending_df=data['spending'],
        leie_df=data['leie'],
        nppes_df=data['nppes']
    )
    
    print()
    print(f"Total signals detected: {len(signals):,}")
    
    metadata = {
        'data_sources': {
            'spending_records': len(data['spending']),
            'leie_exclusions': len(data['leie']),
            'nppes_providers': len(data['nppes'])
        }
    }
    
    output = generate_output(signals, metadata)
    
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    
    print()
    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Total signals: {output['metadata']['total_signals']}")
    print(f"Estimated overpayment: ${output['metadata']['total_estimated_overpayment_usd']:,.2f}")
    print()
    print("By severity:")
    for sev, count in output['metadata']['severity_breakdown'].items():
        print(f"  - {sev}: {count}")
    print()
    print("By signal type:")
    for st, count in output['metadata']['signal_type_breakdown'].items():
        print(f"  - {st}: {count}")
    print()
    print(f"Results written to: {args.output}")
    print(f"SHA-256 hash: {output['verification']['sha256_hash']}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
