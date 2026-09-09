"""Build NicePool in the sibling workspace and bundle its browser assets."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    """Build the sibling NicePool package and replace bundled NiceWidgets assets."""
    nicewidgets_root = Path(__file__).resolve().parents[2]
    default_components_root = nicewidgets_root.parent / 'mapmanager-web-components'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--components-root',
        type=Path,
        default=default_components_root,
        help='mapmanager-web-components checkout (default: sibling of nicewidgets)',
    )
    args = parser.parse_args()

    components_root = args.components_root.resolve()
    package_root = components_root / 'packages/nicepool'
    source = package_root / 'dist-element'
    destination = nicewidgets_root / 'src/nicewidgets/nicepool_web_view/web'
    if not (components_root / 'package-lock.json').is_file() or not (package_root / 'package.json').is_file():
        raise SystemExit(f'NicePool workspace not found at {components_root}')

    subprocess.run(['npm', 'ci'], cwd=components_root, check=True)
    subprocess.run(
        ['npm', 'run', 'build:element', '--workspace', '@mapmanager/nicepool'],
        cwd=components_root,
        check=True,
    )
    expected_entry = source / 'nicepool-element.js'
    if not expected_entry.is_file():
        raise SystemExit(f'NicePool build did not produce {expected_entry}')

    destination.mkdir(parents=True, exist_ok=True)
    for old_asset in (*destination.glob('*.js'), *destination.glob('*.css')):
        old_asset.unlink()
    for source_asset in (*source.glob('*.js'), *source.glob('*.css')):
        shutil.copy2(source_asset, destination / source_asset.name)
    print(f'Synchronized NicePool browser assets into {destination}')


if __name__ == '__main__':
    main()
