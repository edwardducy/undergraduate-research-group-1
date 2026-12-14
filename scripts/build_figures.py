import subprocess
from pathlib import Path

FIGURES_DIR = Path("figures")

for source in sorted(FIGURES_DIR.glob("*.typ")):
    if source.name.startswith("_"):
        continue
    output = source.with_suffix(".pdf")
    subprocess.run(["quarto", "typst", "compile", str(source), str(output)], check=True)
    print(f"Built {output}")
