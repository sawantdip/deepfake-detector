import os
import urllib.request
import zipfile

def download_faceforensics_model():
    """Download the FaceForensics++ pre-trained model"""
    model_dir = "model"
    os.makedirs(model_dir, exist_ok=True)
    
    # Download URL from FaceForensics repository
    model_url = "https://github.com/ondyari/FaceForensics/raw/master/classification/pretrained_models.zip"
    zip_path = os.path.join(model_dir, "pretrained_models.zip")
    
    print("Downloading FaceForensics models...")
    urllib.request.urlretrieve(model_url, zip_path)
    
    # Extract the zip file
    print("Extracting models...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(model_dir)
    
    # Remove the zip file
    os.remove(zip_path)
    print("Models downloaded and extracted successfully!")
    
    # List available models
    model_files = [f for f in os.listdir(model_dir) if f.endswith('.p') or f.endswith('.pth')]
    print(f"Available models: {model_files}")

if __name__ == "__main__":
    download_faceforensics_model()