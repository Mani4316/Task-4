import os
import urllib.request

def download_dataset():
    url = "https://raw.githubusercontent.com/Apaulgithub/oibsip_taskno5/main/Advertising.csv"
    destination = "Advertising.csv"
    
    print(f"Attempting to download dataset from {url}...")
    try:
        # User-Agent header to avoid potential bot blocks
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req) as response:
            with open(destination, 'wb') as out_file:
                out_file.write(response.read())
        print(f"Success! Dataset downloaded and saved to: {os.path.abspath(destination)}")
        
        # Verify file size and header
        if os.path.exists(destination):
            print(f"File size: {os.path.getsize(destination)} bytes")
            with open(destination, 'r') as f:
                header = f.readline().strip()
                print(f"Header: {header}")
                first_line = f.readline().strip()
                print(f"First row example: {first_line}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        # Fallback raw dataset URL
        fallback_url = "https://raw.githubusercontent.com/dsrscientist/DSData/master/Advertising.csv"
        print(f"Retrying with fallback URL: {fallback_url}...")
        try:
            req = urllib.request.Request(
                fallback_url, 
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            with urllib.request.urlopen(req) as response:
                with open(destination, 'wb') as out_file:
                    out_file.write(response.read())
            print(f"Success! Fallback dataset downloaded and saved to: {os.path.abspath(destination)}")
        except Exception as e_fallback:
            print(f"Fallback download also failed: {e_fallback}")

if __name__ == "__main__":
    download_dataset()
