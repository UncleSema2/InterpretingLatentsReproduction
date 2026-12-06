import re
import subprocess
import sys

PRIVATE = tuple(
    "".join(part).encode()
    for part in (
        ("gi", "ga"),
        ("ml", "space"),
        ("cloud", ".ru"),
        ("sb", "er"),
        ("ssko", "robko"),
        ("wm", "-train"),
        ("vision", "-prime"),
    )
)
PRIVATE_PATH = re.compile(rb"/(?:workspace-sr\d+\.nfs\d*|home/jovyan|mnt/nfs)(?:/|\b)", re.I)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def restricted(content: bytes) -> bool:
    return any(word in content.lower() for word in PRIVATE) or bool(PRIVATE_PATH.search(content))


def main() -> int:
    paths = git("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z")
    failed = []
    for raw_path in paths.rstrip(b"\0").split(b"\0"):
        if not raw_path:
            continue
        path = raw_path.decode(errors="surrogateescape")
        if restricted(raw_path) or restricted(git("show", ":" + path)):
            failed.append(path)
    for path in failed:
        print(f"Private content in staged file {path!r}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
