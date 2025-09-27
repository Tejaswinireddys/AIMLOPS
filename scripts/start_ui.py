#!/usr/bin/env python3
"""
UI Launcher for the MLOps project.

This script provides a convenient way to start different UI components:
- Dashboard: Main monitoring dashboard
- Model Explorer: Model analysis and comparison
- Data Explorer: Data exploration and analysis
"""

import argparse
import subprocess
import sys
from pathlib import Path


def start_dashboard():
    """Start the main dashboard."""
    print("🚀 Starting MLOps Dashboard...")
    print("📊 Dashboard will be available at: http://localhost:8501")
    print("🔌 Make sure the API is running at: http://localhost:8000")
    print("📈 Make sure MLflow is running at: http://localhost:5000")
    print("📊 Make sure Grafana is running at: http://localhost:3000")
    print("\n" + "="*60)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(Path(__file__).parent.parent / "src/ui/dashboard.py"),
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ], check=True)
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting dashboard: {e}")


def start_model_explorer():
    """Start the model explorer."""
    print("🔍 Starting Model Explorer...")
    print("📊 Model Explorer will be available at: http://localhost:8502")
    print("🔌 Make sure the API is running at: http://localhost:8000")
    print("📈 Make sure MLflow is running at: http://localhost:5000")
    print("\n" + "="*60)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(Path(__file__).parent.parent / "src/ui/model_explorer.py"),
            "--server.port", "8502",
            "--server.address", "0.0.0.0"
        ], check=True)
    except KeyboardInterrupt:
        print("\n🛑 Model Explorer stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting model explorer: {e}")


def start_data_explorer():
    """Start the data explorer."""
    print("📊 Starting Data Explorer...")
    print("📊 Data Explorer will be available at: http://localhost:8503")
    print("🔌 Make sure the API is running at: http://localhost:8000")
    print("\n" + "="*60)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(Path(__file__).parent.parent / "src/ui/data_explorer.py"),
            "--server.port", "8503",
            "--server.address", "0.0.0.0"
        ], check=True)
    except KeyboardInterrupt:
        print("\n🛑 Data Explorer stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting data explorer: {e}")


def start_all():
    """Start all UI components."""
    print("🚀 Starting All UI Components...")
    print("📊 Dashboard: http://localhost:8501")
    print("🔍 Model Explorer: http://localhost:8502")
    print("📊 Data Explorer: http://localhost:8503")
    print("🔌 API: http://localhost:8000")
    print("📈 MLflow: http://localhost:5000")
    print("📊 Grafana: http://localhost:3000")
    print("\n" + "="*60)
    
    import multiprocessing
    import time
    
    # Start all components in parallel
    processes = []
    
    try:
        # Start dashboard
        p1 = multiprocessing.Process(target=start_dashboard)
        p1.start()
        processes.append(p1)
        
        # Wait a bit before starting next component
        time.sleep(2)
        
        # Start model explorer
        p2 = multiprocessing.Process(target=start_model_explorer)
        p2.start()
        processes.append(p2)
        
        # Wait a bit before starting next component
        time.sleep(2)
        
        # Start data explorer
        p3 = multiprocessing.Process(target=start_data_explorer)
        p3.start()
        processes.append(p3)
        
        # Wait for all processes
        for p in processes:
            p.join()
            
    except KeyboardInterrupt:
        print("\n🛑 Stopping all UI components...")
        for p in processes:
            p.terminate()
        print("✅ All UI components stopped")


def main():
    """Main function to run the UI launcher."""
    parser = argparse.ArgumentParser(description="MLOps UI Launcher")
    parser.add_argument(
        "component",
        choices=["dashboard", "model-explorer", "data-explorer", "all"],
        help="UI component to start"
    )
    
    args = parser.parse_args()
    
    if args.component == "dashboard":
        start_dashboard()
    elif args.component == "model-explorer":
        start_model_explorer()
    elif args.component == "data-explorer":
        start_data_explorer()
    elif args.component == "all":
        start_all()


if __name__ == "__main__":
    main()

