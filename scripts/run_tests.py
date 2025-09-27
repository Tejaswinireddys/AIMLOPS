#!/usr/bin/env python3
"""
Test runner script for the MLOps project.

This script provides a convenient way to run different types of tests
with various configurations and options.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {command}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return False


def main():
    """Main function to run tests."""
    parser = argparse.ArgumentParser(description="Run MLOps project tests")
    parser.add_argument(
        "--type",
        choices=["unit", "integration", "all"],
        default="all",
        help="Type of tests to run"
    )
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Run with coverage reporting"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Run with verbose output"
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run tests in parallel"
    )
    parser.add_argument(
        "--html-report",
        action="store_true",
        help="Generate HTML coverage report"
    )
    
    args = parser.parse_args()
    
    # Base pytest command
    base_cmd = "pytest"
    
    # Add test paths
    if args.type == "unit":
        test_paths = ["tests/unit/"]
    elif args.type == "integration":
        test_paths = ["tests/integration/"]
    else:
        test_paths = ["tests/"]
    
    # Add options
    options = []
    
    if args.verbose:
        options.append("-v")
    
    if args.parallel:
        options.append("-n auto")
    
    if args.coverage:
        options.extend([
            "--cov=src",
            "--cov-report=term-missing",
            "--cov-report=xml",
            "--cov-fail-under=80"
        ])
        
        if args.html_report:
            options.append("--cov-report=html")
    
    # Build command
    command_parts = [base_cmd] + options + test_paths
    command = " ".join(command_parts)
    
    # Run tests
    success = run_command(command, f"Running {args.type} tests")
    
    if success:
        print(f"\n✅ {args.type.title()} tests completed successfully!")
    else:
        print(f"\n❌ {args.type.title()} tests failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()

