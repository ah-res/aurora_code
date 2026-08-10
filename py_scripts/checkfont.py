import matplotlib.font_manager as fm
import subprocess

# Method 1: Check via matplotlib
print("=" * 60)
print("MATPLOTLIB AVAILABLE FONTS:")
print("=" * 60)

available_fonts = sorted([f.name for f in fm.fontManager.ttflist])
print(f"Total fonts found: {len(available_fonts)}")
print("\nFirst 30 fonts:")
for font in available_fonts:
    print(f"  {font}")