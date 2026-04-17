"""
Quick test script for the inference API.
"""

import requests
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import io

# API Configuration
API_URL = "http://localhost:8000"

def test_health():
    """Test health check endpoint."""
    print("\n" + "="*60)
    print("Testing Health Check")
    print("="*60)
    
    try:
        response = requests.get(f"{API_URL}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_info():
    """Test info endpoint."""
    print("\n" + "="*60)
    print("Testing Info Endpoint")
    print("="*60)
    
    try:
        response = requests.get(f"{API_URL}/info")
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def create_dummy_image(size: int = 512) -> np.ndarray:
    """Create a dummy test image."""
    # Create a simple image with some structure
    image = np.zeros((size, size, 3), dtype=np.uint8)
    
    # Add some circles/blobs
    from scipy import ndimage
    y, x = np.ogrid[:size, :size]
    
    circles = [
        (100, 100, 30),
        (200, 150, 40),
        (350, 280, 25),
        (450, 400, 35),
    ]
    
    for cx, cy, radius in circles:
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        image[mask] = [100, 150, 200]
    
    return image


def test_single_prediction():
    """Test single image prediction."""
    print("\n" + "="*60)
    print("Testing Single Image Prediction")
    print("="*60)
    
    try:
        # Create dummy image
        image = create_dummy_image(512)
        img_pil = Image.fromarray(image)
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        img_pil.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        # Send request
        files = {'file': ('test.png', img_bytes, 'image/png')}
        params = {
            'threshold': 0.5,
            'min_area': 10,
        }
        
        start_time = time.time()
        response = requests.post(f"{API_URL}/predict", files=files, params=params)
        elapsed = time.time() - start_time
        
        print(f"Status: {response.status_code}")
        print(f"Time: {elapsed:.3f}s")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Num instances: {result['num_instances']}")
            print(f"Mask shape: {result['mask_shape']}")
            return True
        else:
            print(f"Error: {response.text}")
            return False
    
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_batch_prediction():
    """Test batch image prediction."""
    print("\n" + "="*60)
    print("Testing Batch Image Prediction")
    print("="*60)
    
    try:
        # Create dummy images
        images = [create_dummy_image(512) for _ in range(3)]
        
        # Convert to files
        files = []
        for i, image in enumerate(images):
            img_pil = Image.fromarray(image)
            img_bytes = io.BytesIO()
            img_pil.save(img_bytes, format='PNG')
            img_bytes.seek(0)
            files.append(('files', (f'test_{i}.png', img_bytes, 'image/png')))
        
        # Send request
        start_time = time.time()
        response = requests.post(f"{API_URL}/predict_batch", files=files)
        elapsed = time.time() - start_time
        
        print(f"Status: {response.status_code}")
        print(f"Time: {elapsed:.3f}s")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Results: {len(result['results'])} images processed")
            for res in result['results']:
                print(f"  - {res['filename']}: {res['num_instances']} instances")
            return True
        else:
            print(f"Error: {response.text}")
            return False
    
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_performance():
    """Test inference performance."""
    print("\n" + "="*60)
    print("Testing Performance")
    print("="*60)
    
    try:
        num_runs = 5
        times = []
        
        for i in range(num_runs):
            image = create_dummy_image(512)
            img_pil = Image.fromarray(image)
            
            img_bytes = io.BytesIO()
            img_pil.save(img_bytes, format='PNG')
            img_bytes.seek(0)
            
            files = {'file': ('test.png', img_bytes, 'image/png')}
            
            start_time = time.time()
            response = requests.post(f"{API_URL}/predict", files=files)
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                times.append(elapsed)
                print(f"Run {i + 1}: {elapsed:.3f}s")
        
        if times:
            print(f"\nAverage: {np.mean(times):.3f}s")
            print(f"Min: {np.min(times):.3f}s")
            print(f"Max: {np.max(times):.3f}s")
            print(f"Std: {np.std(times):.3f}s")
            return True
        return False
    
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("Cell & Nucleus Segmentation API - Test Suite")
    print("="*70)
    
    tests = [
        ("Health Check", test_health),
        ("Info Endpoint", test_info),
        ("Single Prediction", test_single_prediction),
        ("Batch Prediction", test_batch_prediction),
        ("Performance", test_performance),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"✗ {test_name} failed: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*70)
    print("Test Summary")
    print("="*70)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    total = len(results)
    passed = sum(results.values())
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed!")
        return 0
    else:
        print("✗ Some tests failed")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
