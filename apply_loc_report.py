#!/usr/bin/env python3
"""Integrate Nguyen Duc Loc's Package A report into the existing group LaTeX report.

Run from any directory: python path/to/apply_loc_report.py /path/to/math-of-computing
Updates only Loc-owned subsections, makes .bak backups on first run, copies figures,
refuses to change a file if the expected source markers are absent.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import shutil
import sys

SOURCE = Path(__file__).resolve().parent


def single_replace(text: str, pattern: str, replacement: str, label: str) -> str:
    out, n = re.subn(pattern, lambda _: replacement.rstrip() + '\n', text,
                     count=1, flags=re.DOTALL)
    if n != 1:
        raise RuntimeError(f"Missing or ambiguous subsection: {label}. File not changed.")
    return out


def extract_foundations():
    content = (SOURCE / 'loc_foundations.tex').read_text(encoding='utf-8')
    segments = []
    for marker in ('% GRADIENT DESCENT', '% HEAVY-BALL', '% NESTEROV', '% QUADRATIC LANDSCAPE'):
        if marker not in content:
            raise RuntimeError(f'Missing source marker {marker}')
    for piece in re.split(r'(?=^% (?:GRADIENT DESCENT|HEAVY-BALL|NESTEROV|QUADRATIC LANDSCAPE)\s*$)',
                          content, flags=re.MULTILINE)[1:]:
        segments.append(piece.split('\n', 1)[1].strip())
    if len(segments) != 4:
        raise RuntimeError('Expected 4 foundation parts')
    return segments


def apply(root: Path):
    report = root / 'report'
    sections = report / 'sections'
    if not (root / 'pyproject.toml').is_file() or not sections.is_dir():
        raise RuntimeError('Target is not the math-of-computing repository root')
    a, b, c, d = extract_foundations()
    changes: dict[Path, str] = {}
    foundations = sections / '02-foundations.tex'
    current = foundations.read_text(encoding='utf-8')
    for title, label, next_title, body in [
        (r'Gradient descent \(GD\)', 'gd', r'Stochastic gradient descent \(SGD\)', a),
        (r'Momentum \(heavy-ball\)', 'heavy-ball', r'Nesterov acceleration', b),
        (r'Nesterov acceleration', 'nesterov', r'AdaGrad', c),
        (r'Quadratic', 'quadratic', r'Rosenbrock', d),
    ]:
        pat = (r'\\subsubsection\{' + title + r'\}\\label\{foundations:' + label + r'\}'
               + r'.*?(?=\\subsubsection\{' + next_title + r'\})')
        # Retain the exact shared subsection heading, replace only the owner text.
        heading = {'gd': r'\subsubsection{Gradient descent (GD)}\label{foundations:gd}',
                   'heavy-ball': r'\subsubsection{Momentum (heavy-ball)}\label{foundations:heavy-ball}',
                   'nesterov': r'\subsubsection{Nesterov acceleration}\label{foundations:nesterov}',
                   'quadratic': r'\subsubsection{Quadratic}\label{foundations:quadratic}'}[label]
        current = single_replace(current, pat, heading+'\n'+body+'\n\n', 'foundations:'+label)
    changes[foundations] = current

    for filename, source_name, first, last, label in [
        ('03-design.tex','loc_design.tex', 'Optimal gradient descent','SGD stationary covariance', 'design'),
        ('04-results.tex','loc_results.tex','Optimal gradient descent','SGD stationary covariance','results'),
        ('05-discovery.tex','loc_discovery.tex',None,None,'discovery')
    ]:
        target=sections / filename
        original=target.read_text(encoding='utf-8')
        new_block=(SOURCE/source_name).read_text(encoding='utf-8').strip()+'\n\n'
        if label=='discovery':
            pattern=r'\\subsection\{\\memberLoc\}\\label\{discovery:loc\}.*?(?=\\subsection\{\\memberTruc\})'
        else:
            pattern=(r'\\subsection\{'+first+r'\}\\label\{(?:design|result):p01\}'
                     r'.*?(?=\\subsection\{'+last+r'\})')
        changes[target]=single_replace(original,pattern,new_block,label)

    # Validate all changes before writing any file.
    for p, v in changes.items():
        if not p.is_file() or not v:
            raise RuntimeError(f'Unexpected source content in {p}')
        if p.name in ('03-design.tex', '04-results.tex') and r'\draftprompt' in v[v.find(r'\subsection{Optimal gradient descent}'):v.find(r'\subsection{SGD stationary covariance}')]:
            raise RuntimeError(f'Unexpected source content in {p}')
    for p,v in changes.items():
        original=p.read_text(encoding='utf-8')
        if v == original:
            print('Unchanged:', p.relative_to(root)); continue
        backup=SOURCE/'backups'/p.name
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            shutil.copy2(p,backup)
        p.write_text(v,encoding='utf-8')
        print('Updated:', p.relative_to(root))
    assets=report/'assets'
    assets.mkdir(exist_ok=True)
    for name in ('loc-p01-loss.png','loc-p02-loss.png'):
        shutil.copy2(SOURCE/name, assets/name)
        print('Copied: report/assets/'+name)
    print('SUCCESS: Package A report subsections integrated. Review GitHub Desktop diffs before committing.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository',type=Path,help='Local clone of math-of-computing')
    args=parser.parse_args()
    try:
        apply(args.repository.expanduser().resolve())
    except Exception as e:
        print('ERROR:',e,file=sys.stderr)
        raise SystemExit(1)
