"""
Read a run of run_daocp_benchmark.py from its archive (run_<stamp>.tar.gz,
written at the end of every run) as well as from its loose files.

    with open_run(path, wanted) as root:   # path: archive, directory or file
        ...                                # root: directory with the files

An archive is extracted (only the members `wanted(name)` selects) into a
temporary directory that is removed afterwards; a directory or file is used
as it is. Only the standard library, so the post-processing scripts can use it
without CasADi.
"""

import contextlib
import re
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path

ARCHIVE_PATTERN = 'run_*.tar.gz'


def is_archive(path):
    path = Path(path)
    return path.is_file() and (path.name.endswith(('.tar.gz', '.tgz', '.tar')) or tarfile.is_tarfile(path))


def run_tag(archive):
    """run_<stamp>.tar.gz -> <stamp> (else the name without the extensions)."""
    name = Path(archive).name
    for ext in ('.tar.gz', '.tgz', '.tar'):
        name = name.removesuffix(ext)
    return name.removeprefix('run_')


_STAMP = re.compile(r'(\d{4})_(\d{2})_(\d{2})_(\d{6})')


def run_time(path):
    """Start time of the run a file belongs to, from the <YYYY_MM_DD_HHMMSS>
    in its name (survives copying, unlike the modification time, which is
    the fallback)."""
    m = _STAMP.search(Path(path).name)
    if m:
        return datetime.strptime(''.join(m.groups()), '%Y%m%d%H%M%S').timestamp()
    return Path(path).stat().st_mtime


def latest_run(loose, *directories):
    """The newest run among the loose candidates (log files or trajectory
    directories) and the run archives in directories, by run_time. A loose
    candidate wins over the archive of the same run (nothing to extract).
    None if there are no candidates."""
    archives = [p for d in directories if Path(d).is_dir() for p in Path(d).glob(ARCHIVE_PATTERN)]
    candidates = [Path(p) for p in loose] + archives
    if not candidates:
        return None
    newest = max(run_time(p) for p in candidates)
    tied = [p for p in candidates if run_time(p) == newest]
    return min(tied, key=lambda p: (is_archive(p), p.name))


@contextlib.contextmanager
def open_run(path, wanted=lambda name: True):
    """Directory holding the run's files: the extracted archive (members
    selected by wanted(member name)) or path itself (its parent for a file)."""
    path = Path(path)
    if not is_archive(path):
        yield path if path.is_dir() else path.parent
        return
    with tempfile.TemporaryDirectory(prefix='daocp_run_') as tmp, tarfile.open(path) as tar:
        members = [m for m in tar.getmembers() if (m.isfile() or m.isdir()) and wanted(m.name)]
        for m in members:  # no absolute paths or '..' (also without the 'data' filter)
            if Path(m.name).is_absolute() or '..' in Path(m.name).parts:
                raise ValueError(f"{path}: unsafe member {m.name}")
        if hasattr(tarfile, 'data_filter'):
            tar.extractall(tmp, members=members, filter='data')
        else:
            tar.extractall(tmp, members=members)
        yield Path(tmp)


def find_logs(root):
    """The timed-run CSVs in root (recursively): the combined log if there is
    one, else the per-scenario logs (no _accuracy / _summary files)."""
    csvs = [p for p in Path(root).rglob('*.csv') if not p.stem.endswith(('_summary', '_accuracy'))]
    combined = [p for p in csvs if p.name.startswith('combined_')]
    return sorted(combined or csvs)


def find_trajectory_dir(root):
    """The trajectories_<stamp> directory in root (recursively; the newest
    name if there are several), or None."""
    dirs = sorted(p for p in Path(root).rglob('trajectories_*') if p.is_dir())
    return dirs[-1] if dirs else None
