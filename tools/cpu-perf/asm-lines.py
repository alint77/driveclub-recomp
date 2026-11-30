"""Machine instructions per source line in an `llvm-objdump -d -l` listing.
  python asm-lines.py <listing.txt> <first line> <last line> [file name, default vk_rasterizer.cpp]"""
import collections
import re
import sys

cur = None
per = collections.Counter()
line_re = re.compile(r'; (.*?):(\d+)')
insn_re = re.compile(r'\s*1400[0-9a-f]+:')
for line in open(sys.argv[1], encoding='utf-8', errors='replace'):
    m = line_re.match(line)
    if m:
        cur = (re.split(r'[\\/]', m.group(1))[-1], int(m.group(2)))
        continue
    if cur and insn_re.match(line):
        per[cur] += 1
lo, hi = int(sys.argv[2]), int(sys.argv[3])
name = sys.argv[4] if len(sys.argv) > 4 else 'vk_rasterizer.cpp'
total = sum(v for (f, l), v in per.items() if f == name and lo <= l <= hi)
print(f'instructions attributed to {name} lines {lo}-{hi}: {total} of {sum(per.values())} in the listing')
for (f, l), v in sorted(per.items(), key=lambda kv: -kv[1]):
    if f == name and lo <= l <= hi and v >= 20:
        print(f'  line {l}: {v}')
files = collections.Counter()
for (f, _), v in per.items():
    files[f] += v
print('by file:', files.most_common(14))
