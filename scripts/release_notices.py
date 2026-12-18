"""Check the signed/staged bundle before archiving it. Never update it in place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_TERMS = """Model terms

You must comply with Section 2 of the Langswap Dialogs OpenRAIL license
when using these models or their outputs. If you distribute a covered
derivative, include the full license and require all recipients to comply
with Section 2. General and commercial release rights remain unconfirmed.

Open Settings (gear) > Licenses & credits for the notices.
Keep THIRD_PARTY_NOTICES.md and the complete Licenses folder with the build.
See Licenses/TrainingData/TrainingData.txt and LangswapOpenRAIL.md.
"""


def verify_notices(resources: Path) -> None:
    """Check all repository notices and the two runtime notices added by CMake."""
    for original in [ROOT / "THIRD_PARTY_NOTICES.md", *(ROOT / "Licenses").rglob("*")]:
        if not original.is_file():
            continue
        copy = resources / original.relative_to(ROOT)
        if not copy.is_file() or copy.read_bytes() != original.read_bytes():
            raise ValueError(f"Missing or outdated notice in the build. Rebuild before packaging. File {copy}")
    for filename in ("TrainingData/LangswapOpenRAIL.md", "TrainingData/TrainingData.txt",
                     "Copyright-Contact.txt", "ONNXRuntime-MIT.txt", "ONNXRuntime-ThirdPartyNotices.txt"):
        notice = resources / "Licenses" / filename
        if not notice.is_file() or not notice.stat().st_size:
            raise ValueError(f"Missing required notice in the build. File {notice}")
