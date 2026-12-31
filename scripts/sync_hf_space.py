"""
Copy the backend from this repository into the Hugging Face Space clone.

The live backend is built from a separate git repository (hf-space/, remote
huggingface.co/spaces/Adu2115/chessvision-api) whose layout is flatter than
this one. This script is the only supported way to update it, so the two
copies cannot drift:

    backend/app/**            ->  hf-space/app/**
    src/**                    ->  hf-space/src/**
    backend/requirements.txt  ->  hf-space/requirements.txt

Only files COMMITTED at the given ref are copied (default HEAD), read with
`git archive`, so untracked training scripts, caches and local edits never
reach the Space. Files under hf-space/app and hf-space/src that the Space
tracks but this repository no longer has are removed. Everything else in
hf-space (Dockerfile, README.md, .gitattributes, tests/) is left alone.

It never commits and never pushes. Review `git -C hf-space status`, commit
there yourself, and push only when you mean to redeploy the live backend.

    python scripts/sync_hf_space.py            # copy from HEAD
    python scripts/sync_hf_space.py --check    # report differences, change nothing
    python scripts/sync_hf_space.py --ref main
"""
import argparse
import io
import os
import subprocess
import sys
import tarfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPPING = (('backend/app/', 'app/'), ('src/', 'src/'), ('backend/requirements.txt', 'requirements.txt'))
SOURCES = ('backend/app', 'src', 'backend/requirements.txt')
MIRRORED_DIRS = ('app/', 'src/')


def _git(args, cwd):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True)


def target_path(source_path: str):
    """Path inside the Space for a path in this repository, or None if it is not copied."""
    for src, dst in MAPPING:
        if source_path == src.rstrip('/') and not src.endswith('/'):
            return dst
        if src.endswith('/') and source_path.startswith(src):
            return dst + source_path[len(src):]
    return None


def read_source(ref: str) -> dict:
    """{space_path: bytes} for every committed file that belongs in the Space."""
    archive = _git(['archive', '--format=tar', ref, *SOURCES], REPO).stdout
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            dst = target_path(member.name)
            if dst is not None:
                files[dst] = tar.extractfile(member).read()
    return files


def plan(files: dict, space: str):
    """(to_write, to_delete) relative to the Space clone."""
    to_write = []
    for rel, data in sorted(files.items()):
        path = os.path.join(space, rel)
        if not os.path.exists(path) or open(path, 'rb').read() != data:
            to_write.append(rel)
    tracked = _git(['ls-files', *MIRRORED_DIRS], space).stdout.decode().split()
    to_delete = sorted(p for p in tracked if p not in files)
    return to_write, to_delete


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref', default='HEAD', help='commit, branch or tag of this repository to copy from')
    ap.add_argument('--space', default=os.path.join(REPO, 'hf-space'))
    ap.add_argument('--check', action='store_true', help='only report what would change')
    a = ap.parse_args()

    if not os.path.isdir(os.path.join(a.space, '.git')):
        sys.exit(f'{a.space} is not a git clone of the Space')
    dirty = _git(['status', '--porcelain', '--untracked-files=no', '--', *MIRRORED_DIRS, 'requirements.txt'],
                 a.space).stdout.decode().strip()
    if dirty and not a.check:
        sys.exit('hf-space has uncommitted changes in app/, src/ or requirements.txt; commit or discard them first:\n' + dirty)

    commit = _git(['rev-parse', '--short', a.ref], REPO).stdout.decode().strip()
    files = read_source(a.ref)
    to_write, to_delete = plan(files, a.space)

    print(f'source: {a.ref} ({commit}), {len(files)} files; Space clone: {a.space}')
    for rel in to_write:
        print(f'  write   {rel}')
    for rel in to_delete:
        print(f'  delete  {rel}')
    if not to_write and not to_delete:
        print('  already in sync')
        return
    if a.check:
        sys.exit(1)

    for rel in to_write:
        path = os.path.join(a.space, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(files[rel])
    for rel in to_delete:
        os.remove(os.path.join(a.space, rel))
    print(f'done: {len(to_write)} written, {len(to_delete)} deleted. Nothing committed, nothing pushed.')


if __name__ == '__main__':
    main()
