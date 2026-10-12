"""Downloads sample face images from public domain sources for instant testing."""
import urllib.request
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

# Wikimedia public domain faces of well-known figures for testing
SAMPLES = [
    {
        "filename": "person1_a.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d3/Albert_Einstein_Head.jpg/480px-Albert_Einstein_Head.jpg",
        "person": "Einstein",
    },
    {
        "filename": "person1_b.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3e/Einstein_1921_by_F_Schmutzer_-_restoration.jpg/480px-Einstein_1921_by_F_Schmutzer_-_restoration.jpg",
        "person": "Einstein",
    },
    {
        "filename": "person2_a.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/14/Marie_Curie_c1920.png/480px-Marie_Curie_c1920.png",
        "person": "Curie",
    },
]


def download_samples():
    print(f"Downloading sample images to {SAMPLE_DIR}...")
    headers = {"User-Agent": "Mozilla/5.0 (FaceSimilarityProject/1.0)"}
    for item in SAMPLES:
        dest = SAMPLE_DIR / item["filename"]
        if dest.exists():
            print(f"[*] Already exists: {dest.name}")
            continue
        try:
            req = urllib.request.Request(item["url"], headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp, open(dest, "wb") as f:
                f.write(resp.read())
            print(f"[+] Downloaded {dest.name} ({item['person']})")
        except Exception as e:
            print(f"[!] Failed to download {dest.name}: {e}")


if __name__ == "__main__":
    download_samples()
