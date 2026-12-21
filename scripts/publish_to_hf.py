"""Upload the model to its Hugging Face repository.

    hf auth login                         # once
    python scripts/publish_to_hf.py [--repo OWNER/NAME] [--private] [--card-only]

Uploads what a user of the model needs and nothing else:

    config.json, NOTICE
    asr/  llm/  tts/          the networks and the voices
    README.md                 the model card: this repository's README under a header

The code stays on GitHub. `--card-only` skips the weights.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Read rather than imported, so this runs with only huggingface_hub installed.
HF_REPO = re.search(r'^HF_REPO = "(.+)"$', (ROOT / "chopstick_large" / "config.py").read_text(), re.M).group(1)

WEIGHTS = ["asr/**", "llm/**", "tts/**"]
SMALL = ["config.json", "NOTICE"]
HEADER = """---
language: en
pipeline_tag: audio-to-audio
license: other
license_name: mixed-see-notice
license_link: https://huggingface.co/{repo}/blob/main/NOTICE
tags:
  - speech-to-speech
  - voice-assistant
  - on-device
  - streaming
  - quantized
  - audio-language-model
  - lfm3
  - phonon
  - moonshine
base_model:
  - LiquidAI/LFM3-Audio-2B
  - gradium/phonon-31m-en
---

"""


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=HF_REPO)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--card-only", action="store_true")
    args = parser.parse_args()

    if not args.card_only:
        missing = [
            name
            for name in ("asr/encoder.ort", "llm/LICENSE", "tts/model.q8.gguf", "tts/voices")
            if not (ROOT / name).exists()
        ]
        if missing:
            sys.exit(f"missing {missing}: run scripts/build_model.py")

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        folder_path=ROOT,
        allow_patterns=SMALL if args.card_only else SMALL + WEIGHTS,
        ignore_patterns=["**/.cache/**", "**/.DS_Store"],
        commit_message="Update model card files" if args.card_only else "Upload Chopstick v1 Large",
    )
    # Links to files of the code repository have to point there from the model page.
    readme = (ROOT / "README.md").read_text()
    readme = readme.replace("](LICENSE)", "](https://github.com/GiddyNaya/chopstick-large/blob/main/LICENSE)")
    api.upload_file(
        repo_id=args.repo,
        path_or_fileobj=(HEADER.format(repo=args.repo) + readme).encode(),
        path_in_repo="README.md",
        commit_message="Update model card",
    )
    print(f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
