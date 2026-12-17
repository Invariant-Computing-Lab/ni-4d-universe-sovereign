#!/usr/bin/env python3
"""Render the same receipt-generated manuscript to GitHub Markdown and LaTeX."""
import re,subprocess,sys
from pathlib import Path
from generate_paper import generate,TITLE
P=Path(__file__).resolve().parent
source,_=generate()
assert (P/'manuscript_source.md').read_text()==source
abstract=source.split('abstract: |\n  ',1)[1].split('\nbibliography:',1)[0]
def pandoc(*args):return subprocess.check_output(['pandoc','manuscript_source.md','--from=markdown','--citeproc','--wrap=none',*args],cwd=P,text=True)
md=f'# {TITLE}\n\n**Emirhan Yıldırım** — Invariant Computing Lab  \nDecember 2026\n\n## Abstract\n\n{abstract}\n\n'+pandoc('--to=gfm+tex_math_dollars')
tex=pandoc('--to=latex','--standalone')
# Permit URLs and long immutable identifiers to wrap without altering text.
tex=re.sub(r'\\texttt\{([0-9a-f]{64})\}',r'\\nolinkurl{\1}',tex)
tex=tex.replace(r'\texttt{experiments/SOURCE\_LOCKS.json}',r'\nolinkurl{experiments/SOURCE_LOCKS.json}')
tex=tex.replace(r'\texttt{original/Natura\_M2\_Weil\_45dps\_Reconstruction.py}',r'\nolinkurl{original/Natura_M2_Weil_45dps_Reconstruction.py}')
tex=tex.replace(r'\texttt{universe\_4d\_pure\_core.py}',r'\nolinkurl{universe_4d_pure_core.py}')
tex=tex.replace(r'\texttt{step2\_v31\_audit.py}',r'\nolinkurl{step2_v31_audit.py}')
# Keep table caption and first rows together.
tex=tex.replace(r'\usepackage{longtable,booktabs,array}',r'\usepackage{longtable,booktabs,array}'+ '\n'+r'\usepackage{needspace}')
tex=re.sub(r'(?=\\textbf\{Table [1234])',lambda _:r'\Needspace{6\baselineskip}'+'\n',tex)
tex=tex.replace(r'\Needspace{6\baselineskip}'+'\n'+r'\textbf{Table 3a.',r'\clearpage'+'\n'+r'\textbf{Table 3a.')
# Paper has numbered sections; retain PDF navigation.
tex=tex.replace(r'\setcounter{secnumdepth}{-\maxdimen}',r'\setcounter{secnumdepth}{2}')
for name,content in [('PREPRINT_FULL.md',md),('main.tex',tex)]:
 p=P/name
 if '--check' in sys.argv:assert p.read_text()==content,name
 else:p.write_text(content)
print('PASS: Markdown and LaTeX derived from one manuscript source')
