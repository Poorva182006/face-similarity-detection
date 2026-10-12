"""Generate positive pairs by introducing realistic photographic variations (lighting, slight angle, crop)."""
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def generate_pairs():
    # 1. Process person1 (lena) -> person1_b
    p1_a_path = SAMPLE_DIR / "person1_a.jpg"
    p1_b_path = SAMPLE_DIR / "person1_b.jpg"
    if p1_a_path.exists():
        img = Image.open(p1_a_path).convert("RGB")
        # Apply slight brightness, contrast variation, and minor rotation
        img_mod = ImageEnhance.Brightness(img).enhance(1.08)
        img_mod = ImageEnhance.Contrast(img_mod).enhance(0.96)
        img_mod = img_mod.rotate(2, resample=Image.BICUBIC)
        img_mod.save(p1_b_path, quality=95)
        print(f"[+] Created positive pair: {p1_b_path.name}")

    # 2. Process person2 (david) -> person2_b
    p2_a_path = SAMPLE_DIR / "person2_a.jpg"
    p2_b_path = SAMPLE_DIR / "person2_b.jpg"
    if p2_a_path.exists():
        img2 = Image.open(p2_a_path).convert("RGB")
        img2_mod = ImageEnhance.Brightness(img2).enhance(0.92)
        img2_mod = ImageEnhance.Contrast(img2_mod).enhance(1.05)
        img2_mod.save(p2_b_path, quality=95)
        print(f"[+] Created positive pair: {p2_b_path.name}")


if __name__ == "__main__":
    generate_pairs()
