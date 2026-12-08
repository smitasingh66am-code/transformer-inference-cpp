"""Verify the executable against logits exported by the NumPy trainer."""
import argparse
from pathlib import Path
import re
import subprocess


def verify(binary):
    root = Path(__file__).parent
    reference = list(map(float, (root / "model/reference.txt").read_text().split()))

    def run(*args, check=True):
        return subprocess.run([str(binary.resolve()), "--model", str(root / "model/weather.model"), *args],
                              capture_output=True, text=True, check=check)

    sizes = []
    for mode, tolerance in [("fp32", 0.0001), ("fp16", 0.05), ("int8", 0.8)]:
        result = run("--precision", mode, "--prompt", "the ", "--logits")
        scores = list(map(float, result.stdout.split()))
        assert len(scores) == len(reference)
        deviation = max(abs(a - b) for a, b in zip(scores, reference))
        assert deviation < tolerance, (mode, deviation)
        assert scores.index(max(scores)) == reference.index(max(reference))
        sizes.append(int(re.search(r"(\d+) bytes", result.stderr).group(1)))
        print(f"{mode}: max logit error {deviation:.6f}, weights {sizes[-1]} bytes")
    assert sizes[0] > sizes[1] > sizes[2]
    prompts = ["--prompt", "the ", "--prompt", "fog ", "--prompt", "rain "]
    serial = run(*prompts, "--threads", "1").stdout
    assert serial == run(*prompts, "--threads", "3").stdout
    assert len(serial.splitlines()) == 3
    assert run("--prompt", "fog", "--tokens", "0").stdout.strip() == "fog"
    assert run("--prompt", "?", check=False).returncode != 0
    assert run("--tokens", "100", check=False).returncode != 0
    print("Ordered batch decoding, tokenization and context bounds passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    verify(parser.parse_args().binary)
