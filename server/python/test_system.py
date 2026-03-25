#!/usr/bin/env python
"""
Test script to verify SatyaAI system is working properly
"""
import requests
import json
import sys

def test_endpoints():
    base_url = "http://localhost:8000"
    
    print("=" * 60)
    print("SATYAAI SYSTEM TEST")
    print("=" * 60)
    
    # Test 1: Basic health
    print("\n1. Testing basic health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Server is alive: {data.get('status')}")
            print(f"   ✅ Python version: {data.get('python_version')}")
            print(f"   ✅ PyTorch version: {data.get('pytorch_version')}")
        else:
            print(f"   ❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"   ❌ Cannot connect to server: {e}")
        return False
    
    # Test 2: ML system status
    print("\n2. Testing ML system status...")
    try:
        response = requests.get(f"{base_url}/api/v2/analysis/unified/status")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Unified detector status: {data.get('status', 'Unknown')}")
        else:
            print(f"   ❌ Unified status check failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Unified status error: {e}")
    
    # Test 3: Readiness check
    print("\n3. Testing system readiness...")
    try:
        response = requests.get(f"{base_url}/ready")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ System ready: {data.get('ready', False)}")
            if 'ml_models' in data:
                for model, status in data['ml_models'].items():
                    icon = "✅" if status.get('loaded') else "❌"
                    print(f"   {icon} {model}: {status.get('status', 'Unknown')}")
        else:
            print(f"   ❌ Readiness check failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Readiness check error: {e}")
    
    # Test 4: Database status
    print("\n4. Testing database connection...")
    try:
        response = requests.get(f"{base_url}/api/v2/database/status")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Database status: {data.get('status', 'Unknown')}")
            print(f"   ✅ Supabase: {'Connected' if data.get('supabase_connected') else 'Disconnected'}")
        else:
            print(f"   ❌ Database status check failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Database status error: {e}")
    
    # Test 5: Warmup endpoint
    print("\n5. Testing ML warmup...")
    try:
        response = requests.get(f"{base_url}/warmup")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Warmup status: {data.get('status', 'Unknown')}")
            print(f"   ✅ Models warmed: {len(data.get('warmed_models', []))}")
        else:
            print(f"   ❌ Warmup failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Warmup error: {e}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = test_endpoints()
    sys.exit(0 if success else 1)
